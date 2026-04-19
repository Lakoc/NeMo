# !/usr/bin/python
# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
ParakeetSpikyCTC
----------------
Frozen pretrained Parakeet encoder → N trainable LSTM layers → SpikyCTCLoss.

Architecture::

    audio
      └─► [frozen pretrained encoder]
                    │  (optionally detached)
                    ▼
           [N LSTM layers]  ──► Linear projection ──► log_softmax
                                                            │
                                                            ▼
                                                     SpikyCTC loss

Config (under ``model.spiky_ctc``)::

    spiky_ctc:
      n_lstm_layers: 2
      detach_encoder: true
      freeze_encoder: true
      freeze_encoder_first_n_layers: 0   # 0 = freeze all when freeze_encoder=true
      reduction: mean_batch
      zero_infinity: true
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from nemo.collections.asr.data.audio_to_text_dali import DALIOutputs
from nemo.collections.asr.losses.spiky_ctc import SpikyCTCLoss
from nemo.collections.asr.models.ctc_bpe_models import EncDecCTCModelBPE
from nemo.core.classes.mixins import AccessMixin
from nemo.utils import logging

__all__ = ["ParakeetSpikyCTC"]


class ParakeetSpikyCTC(EncDecCTCModelBPE):

    def __init__(self, cfg: DictConfig, trainer=None):
        super().__init__(cfg=cfg, trainer=trainer)

        self.wer.log_prediction = self.cfg.get("log_prediction", False)

        spiky_cfg = self.cfg.get("spiky_ctc", None) or OmegaConf.create({})

        self.detach_encoder = bool(spiky_cfg.get("detach_encoder", True))
        self.freeze_encoder = bool(spiky_cfg.get("freeze_encoder", True))
        self.freeze_encoder_first_n_layers = int(spiky_cfg.get("freeze_encoder_first_n_layers", 0))

        if self.freeze_encoder_first_n_layers < 0:
            raise ValueError("spiky_ctc.freeze_encoder_first_n_layers must be >= 0")

        self._build_additional_layers(spiky_cfg)
        self._build_spiky_decoder()
        self._build_spiky_loss(spiky_cfg)
        self._apply_freezing()

    # ------------------------------------------------------------------
    # Init helpers
    # ------------------------------------------------------------------
    def _build_additional_layers(self, spiky_cfg):
        d_model = self.encoder.d_model
        n_lstm_layers = int(spiky_cfg.get("n_lstm_layers", 1))
        is_bidi = bool(spiky_cfg.get("bidirectional", True))

        # 1. The Sequence Analyzer
        self.spiky_lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_lstm_layers,
            batch_first=True,
            bidirectional=is_bidi
        )

        lstm_out_dim = d_model * 2 if is_bidi else d_model

        # 2. The Blank Residual Generator
        # Projects the sequence context into the exact additive shift vector (\Delta)
        self.blank_residual_proj = nn.Sequential(
            nn.Linear(lstm_out_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )

        # CRITICAL: Zero-initialize the final layer.
        # This ensures the model starts with \Delta = 0 everywhere.
        nn.init.zeros_(self.blank_residual_proj[-1].weight)
        nn.init.zeros_(self.blank_residual_proj[-1].bias)

        logging.info("ParakeetSpikyCTC: built Residual Blank Generator.")

    def _build_spiky_decoder(self):
        d_model = self.encoder.d_model
        vocab_size = self.decoder._num_classes  # includes blank
        self.spiky_proj = nn.Linear(d_model, vocab_size)
        nn.init.xavier_uniform_(self.spiky_proj.weight)
        nn.init.zeros_(self.spiky_proj.bias)
        logging.info("ParakeetSpikyCTC: built spiky_proj Linear(%d → %d).", d_model, vocab_size)

    def _build_spiky_loss(self, spiky_cfg):
        # blank is the last class index, matching NeMo BPE convention
        blank_id = self.decoder._num_classes - 1
        self.spiky_loss = SpikyCTCLoss(
            num_classes=blank_id,          # SpikyCTCLoss sets _blank = num_classes
            zero_infinity=bool(spiky_cfg.get("zero_infinity", True)),
            reduction=spiky_cfg.get("reduction", "mean_batch"),
        )
        logging.info("ParakeetSpikyCTC: SpikyCTCLoss blank_id=%d.", blank_id)

    def _apply_freezing(self):
        if self.freeze_encoder:
            n = self.freeze_encoder_first_n_layers
            encoder_layers = getattr(self.encoder, "layers", None)

            if encoder_layers is None:
                # Freeze entire encoder if layers attribute not found
                for p in self.encoder.parameters():
                    p.requires_grad = False
                logging.info("ParakeetSpikyCTC: froze entire encoder (no .layers found).")
                return

            if n == 0:
                # Freeze all layers
                for p in self.encoder.parameters():
                    p.requires_grad = False
                logging.info("ParakeetSpikyCTC: froze all %d encoder layers.", len(encoder_layers))
            else:
                n_to_freeze = min(n, len(encoder_layers))
                if n_to_freeze < n:
                    logging.warning(
                        "Requested freeze_encoder_first_n_layers=%d but encoder has only %d layers; "
                        "freezing %d.", n, len(encoder_layers), n_to_freeze,
                    )
                for layer in encoder_layers[:n_to_freeze]:
                    for p in layer.parameters():
                        p.requires_grad = False
                logging.info("ParakeetSpikyCTC: froze first %d encoder layers.", n_to_freeze)
        for p in self.decoder.parameters():
            p.requires_grad = False
        for p in self.loss.parameters():
            p.requires_grad = False

    # ------------------------------------------------------------------
    # Encoder forward
    # ------------------------------------------------------------------

    def _forward_encoder(
        self,
        input_signal=None,
        input_signal_length=None,
        processed_signal=None,
        processed_signal_length=None,
    ):
        """Run preprocessor + spec-aug + encoder.

        Returns:
            enc_hidden: [B, T, D]
            encoded_len: [B]
        """
        if processed_signal is None:
            processed_signal, processed_signal_length = self.preprocessor(
                input_signal=input_signal, length=input_signal_length,
            )

        if self.spec_augmentation is not None and self.training:
            processed_signal = self.spec_augmentation(
                input_spec=processed_signal, length=processed_signal_length,
            )

        encoded, encoded_len = self.encoder(
            audio_signal=processed_signal, length=processed_signal_length
        )[:2]
        return encoded.transpose(1, 2), encoded_len  # [B, T, D], [B]

    # ------------------------------------------------------------------
    # Spiky branch forward
    # ------------------------------------------------------------------

    def _spiky_branch_forward(
            self, enc_hidden: torch.Tensor, encoded_len: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            enc_hidden:  [B, T, D]
            encoded_len: [B]
        Returns:
            log_probs:   [B, T, V]
        """
        # 1. Analyze the sequence context
        lstm_out, _ = self.spiky_lstm(enc_hidden)  # [B, T, lstm_out_dim]

        # 2. Generate the targeted suppression vector (\Delta_blank)
        delta_blank = self.blank_residual_proj(lstm_out)  # [B, T, d_model]

        # 3. Residual Merge: Add the blank shift to the pristine encoder features
        x = enc_hidden + delta_blank

        # 4. Project using the shared/frozen main decoder weights
        logits = self.spiky_proj(x)

        return F.log_softmax(logits, dim=-1)

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_nb):
        if AccessMixin.is_access_enabled(self.model_guid):
            AccessMixin.reset_registry(self)
        if self.is_interctc_enabled():
            AccessMixin.set_access_enabled(access_enabled=True, guid=self.model_guid)

        signal, signal_len, transcript, transcript_len = batch[:4]

        enc_hidden, encoded_len = self._forward_encoder(
            input_signal=signal, input_signal_length=signal_len,
        )

        spiky_input = enc_hidden.detach() if self.detach_encoder else enc_hidden
        log_probs = self._spiky_branch_forward(spiky_input, encoded_len)

        loss_value = self.spiky_loss(
            log_probs=log_probs,
            targets=transcript,
            input_lengths=encoded_len,
            target_lengths=transcript_len,
        )

        loss_value, tensorboard_logs = self.add_interctc_losses(
            loss_value, transcript, transcript_len,
            compute_wer=(batch_nb + 1) % getattr(getattr(self, "_trainer", None), "log_every_n_steps", 1) == 0,
        )

        if AccessMixin.is_access_enabled(self.model_guid):
            AccessMixin.reset_registry(self)

        tensorboard_logs.update({
            "train_loss": loss_value,
            "learning_rate": self._optimizer.param_groups[0]["lr"],
            "global_step": torch.tensor(self.trainer.global_step, dtype=torch.float32),
        })

        log_every_n = getattr(getattr(self, "_trainer", None), "log_every_n_steps", 1)
        if (batch_nb + 1) % log_every_n == 0:
            self.wer.update(
                predictions=log_probs,
                targets=transcript,
                targets_lengths=transcript_len,
                predictions_lengths=encoded_len,
            )
            wer, _, _ = self.wer.compute()
            self.wer.reset()
            tensorboard_logs["training_batch_wer"] = wer

        self.log_dict(tensorboard_logs, on_step=True, on_epoch=False, prog_bar=False, logger=True)
        return {"loss": loss_value}

    # ------------------------------------------------------------------
    # Validation pass
    # ------------------------------------------------------------------

    def validation_pass(self, batch, batch_idx, dataloader_idx=0):
        if self.is_interctc_enabled():
            AccessMixin.set_access_enabled(access_enabled=True, guid=self.model_guid)

        signal, signal_len, transcript, transcript_len = batch[:4]

        is_dali = isinstance(batch, DALIOutputs) and batch.has_processed_signal
        fwd_kwargs = (
            dict(processed_signal=signal, processed_signal_length=signal_len)
            if is_dali else
            dict(input_signal=signal, input_signal_length=signal_len)
        )

        enc_hidden, encoded_len = self._forward_encoder(**fwd_kwargs)

        log_probs = self._spiky_branch_forward(enc_hidden, encoded_len)

        loss_value = self.spiky_loss(
            log_probs=log_probs,
            targets=transcript,
            input_lengths=encoded_len,
            target_lengths=transcript_len,
        )

        loss_value, metrics = self.add_interctc_losses(
            loss_value, transcript, transcript_len,
            compute_wer=True, log_wer_num_denom=True, log_prefix="val_",
        )

        self.wer.update(
            predictions=log_probs,
            targets=transcript,
            targets_lengths=transcript_len,
            predictions_lengths=encoded_len,
        )
        wer, wer_num, wer_denom = self.wer.compute()
        self.wer.reset()

        metrics.update({
            "val_loss": loss_value,
            "val_wer_num": wer_num,
            "val_wer_denom": wer_denom,
            "val_wer": wer,
        })

        self.log(
            "global_step",
            torch.tensor(self.trainer.global_step, dtype=torch.float32, device=log_probs.device),
        )

        if AccessMixin.is_access_enabled(self.model_guid):
            AccessMixin.reset_registry(self)

        return metrics

    # ------------------------------------------------------------------
    # Epoch-end aggregation
    # ------------------------------------------------------------------

    def multi_validation_epoch_end(self, outputs, dataloader_idx: int = 0):
        return super().multi_validation_epoch_end(outputs, dataloader_idx)

    def multi_test_epoch_end(self, outputs, dataloader_idx: int = 0):
        return super().multi_test_epoch_end(outputs, dataloader_idx)