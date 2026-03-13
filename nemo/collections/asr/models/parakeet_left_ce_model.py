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
ParakeetCTCWithLeftCE
---------------------
Adds N new trainable ConformerLayers on top of the frozen pretrained encoder,
feeds their output into a dedicated CE decoder head, and computes a left-aligned
cross-entropy loss alongside (or instead of) the standard CTC loss.

Architecture::

    audio
      └─► [frozen pretrained encoder]  ──► CTC decoder  ──► CTC loss
                    │
                    ▼  (optionally detached)
           [N new ConformerLayers]  ──► ce_decoder (Linear + log_softmax)
                                               │
                                               ▼
                                      left-aligned CE loss

Config (embedded under ``model.left_ce`` by the training script)::

    left_ce:
      ctc_weight: 0.7
      ce_weight: 0.3
      n_ce_layers: 2        # number of new ConformerLayers on top of encoder
      detach_encoder: true  # stop gradients into the pretrained encoder
      blank_id: null        # inferred from tokenizer/loss if null
      use_gt_targets: true  # use ground-truth tokens as CE targets
      ignore_index: -100
"""

import editdistance
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from nemo.collections.asr.data.audio_to_text_dali import DALIOutputs
from nemo.collections.asr.losses.left_aligned_ce import LeftAlignedCELoss
from nemo.collections.asr.models.ctc_bpe_models import EncDecCTCModelBPE
from nemo.collections.asr.parts.submodules.conformer_modules import ConformerLayer
from nemo.core.classes.mixins import AccessMixin
from nemo.utils import logging

__all__ = ["ParakeetCTCWithLeftCE"]


class ParakeetCTCWithLeftCE(EncDecCTCModelBPE):

    def __init__(self, cfg: DictConfig, trainer=None):
        super().__init__(cfg=cfg, trainer=trainer)

        self.wer.log_prediction = self.cfg.get("log_prediction", False)

        left_ce_cfg = self.cfg.get("left_ce", None)
        if left_ce_cfg is None:
            left_ce_cfg = OmegaConf.create({})

        self.ctc_weight = float(left_ce_cfg.get("ctc_weight", 0.7))
        self.ctc_no_repeat_weight = float(left_ce_cfg.get("ctc_no_repeat_weight", 0.0))
        self.ce_weight = float(left_ce_cfg.get("ce_weight", 0.3))
        self.detach_encoder = bool(left_ce_cfg.get("detach_encoder", True))
        n_ce_layers = int(left_ce_cfg.get("n_ce_layers", 2))

        # ── blank_id ───────────────────────────────────────────────────────
        blank_id = left_ce_cfg.get("blank_id", None)
        if blank_id is None:
            if hasattr(self.loss, "blank_id"):
                blank_id = self.loss.blank_id
            elif hasattr(self.loss, "_blank"):
                blank_id = self.loss._blank
            else:
                blank_id = len(self.tokenizer.tokenizer.get_vocab()) - 1

        # ── New ConformerLayers ────────────────────────────────────────────
        enc_cfg = self.cfg.encoder
        d_model = self.encoder.d_model
        d_ff = d_model * int(enc_cfg.get("ff_expansion_factor", 4))
        last_layer = self.encoder.layers[-1]

        self.ce_encoder_layers = nn.ModuleList([
            ConformerLayer(
                d_model=d_model,
                d_ff=d_ff,
                self_attention_model=enc_cfg.get("self_attention_model", "rel_pos"),
                n_heads=enc_cfg.get("n_heads", 8),
                conv_kernel_size=enc_cfg.get("conv_kernel_size", 9),
                conv_norm_type=enc_cfg.get("conv_norm_type", "batch_norm"),
                conv_context_size=None,
                dropout=enc_cfg.get("dropout", 0.1),
                dropout_att=enc_cfg.get("dropout_att", 0.1),
                pos_bias_u=getattr(last_layer.self_attn, "pos_bias_u", None),
                pos_bias_v=getattr(last_layer.self_attn, "pos_bias_v", None),
                att_context_size=list(enc_cfg.get("att_context_size", [-1, -1])),
            )
            for _ in range(n_ce_layers)
        ])

        # ── CE decoder head ────────────────────────────────────────────────
        vocab_size = self.decoder._num_classes  # vocab + blank
        self.ce_decoder = nn.Linear(d_model, vocab_size)
        nn.init.xavier_uniform_(self.ce_decoder.weight)
        nn.init.zeros_(self.ce_decoder.bias)

        if bool(left_ce_cfg.get("tie_weights", False)):
            ctc_conv_weight = self.decoder.decoder_layers[0].weight  # [V, D, 1]
            self.ce_decoder.weight = nn.Parameter(ctc_conv_weight.squeeze(-1))
            logging.info("ParakeetCTCWithLeftCE: ce_decoder weight tied to CTC decoder Conv1d weight.")

        # ── CE loss ────────────────────────────────────────────────────────
        self.left_ce_loss = LeftAlignedCELoss(
            blank_id=int(blank_id),
            ignore_index=int(left_ce_cfg.get("ignore_index", -100)),
            use_gt_targets=bool(left_ce_cfg.get("use_gt_targets", True)),
            reduction="mean",
        )

    # ------------------------------------------------------------------
    # Forward: run encoder once, expose enc_hidden for the CE branch
    # ------------------------------------------------------------------

    def _forward_encoder(self, input_signal=None, input_signal_length=None,
                         processed_signal=None, processed_signal_length=None):
        """Run preprocessor + spec-aug + encoder once.

        Returns:
            enc_hidden: [B, T, D]  encoder output (before CTC decoder)
            encoded_len: [B]
        """
        has_input = input_signal is not None and input_signal_length is not None
        has_processed = processed_signal is not None and processed_signal_length is not None

        if not has_processed:
            processed_signal, processed_signal_length = self.preprocessor(
                input_signal=input_signal, length=input_signal_length,
            )

        if self.spec_augmentation is not None and self.training:
            processed_signal = self.spec_augmentation(
                input_spec=processed_signal, length=processed_signal_length
            )

        encoder_output = self.encoder(
            audio_signal=processed_signal, length=processed_signal_length
        )
        encoded = encoder_output[0]  # [B, D, T]
        encoded_len = encoder_output[1]
        enc_hidden = encoded.transpose(1, 2)  # [B, T, D]
        return enc_hidden, encoded_len

    # ------------------------------------------------------------------
    # CE branch: new layers + head
    # ------------------------------------------------------------------

    def _ce_branch_forward(self, enc_hidden: torch.Tensor, encoded_len: torch.Tensor) -> torch.Tensor:
        """
        Args:
            enc_hidden: [B, T, D]
            encoded_len: [B]
        Returns:
            log_probs_ce: [B, T, V]
        """
        x = enc_hidden

        # Positional encoding (reuse pretrained encoder's pos_enc)
        _, pos_emb = self.encoder.pos_enc(x=x, cache_len=0)

        B, T, _ = x.shape
        pad_mask = torch.arange(T, device=x.device).unsqueeze(0) < encoded_len.unsqueeze(1)

        for layer in self.ce_encoder_layers:
            x = layer(x=x, att_mask=None, pos_emb=pos_emb, pad_mask=pad_mask)

        return F.log_softmax(self.ce_decoder(x), dim=-1)  # [B, T, V]

    def _ctc_no_repeat_loss(
            self,
            log_probs: torch.Tensor,  # [B, T, V]  already log-softmaxed
            encoded_len: torch.Tensor,  # [B]
    ) -> torch.Tensor:
        """Penalise the CTC path for repeating the same non-blank token in
        consecutive frames.

        For every valid frame t >= 1, look at the hard argmax at t-1.
        If that token was non-blank, pull up the log-prob of NOT emitting it
        again at frame t — equivalently, push down the log-prob of emitting it.

        Loss per frame = -log(1 - prob[t, prev_token])
                       = -log_sum_exp over all tokens except prev_token
                         (approximated as log_probs_complement)

        Because log_probs is already in log-space we use the stable identity:
            log(1 - exp(lp_k)) = log_sum_exp over j≠k of log_probs[j]
        which equals log(1 - p_k).  We negate it to get a loss.

        Only frames where the previous argmax was non-blank contribute.
        Padding frames (t >= encoded_len) are excluded.
        """
        blank = self.left_ce_loss.blank_id
        B, T, V = log_probs.shape

        # Hard argmax at every frame: [B, T]
        prev_ids = log_probs.detach().argmax(dim=-1)  # [B, T]

        # Shift right: prev_ids[:, t] is the argmax at frame t-1
        # Frame 0 has no predecessor → we'll mask it out below
        prev_ids_shifted = prev_ids[:, :-1]  # [B, T-1]  (argmax at t-1)
        lp_current = log_probs[:, 1:, :]  # [B, T-1, V]  (log-probs at t)

        # Mask: only penalise when t-1 was non-blank AND t is within encoded_len
        is_nonblank_prev = prev_ids_shifted != blank  # [B, T-1]
        positions = torch.arange(1, T, device=log_probs.device).unsqueeze(0)  # [1, T-1]
        in_range = positions < encoded_len.unsqueeze(1)  # [B, T-1]
        active = is_nonblank_prev & in_range  # [B, T-1]

        if not active.any():
            return log_probs.sum() * 0.0  # zero, but keeps the graph alive

        # For each active (b, t), gather log_prob of the forbidden token at frame t
        # lp_forbidden[b, t] = log_probs[b, t+1, prev_ids[b, t]]
        lp_forbidden = lp_current.gather(
            dim=2,
            index=prev_ids_shifted.unsqueeze(-1)
        ).squeeze(-1)  # [B, T-1]

        # Penalty = -log(1 - p_forbidden) = -log(1 - exp(lp_forbidden))
        # torch.log1p(-exp(x)) is numerically stable for x < 0
        penalty = -torch.log1p(-lp_forbidden.exp().clamp(max=1 - 1e-6))  # [B, T-1]

        # Average over active frames only
        return penalty[active].mean()

    # ------------------------------------------------------------------
    # CE decoding: argmax + first-blank cutoff (no CTC collapse)
    # ------------------------------------------------------------------

    def _decode_ce_to_strings(
            self,
            log_probs_ce: torch.Tensor,  # [B, T, V]
            encoded_len: torch.Tensor,  # [B]
    ) -> list[str]:
        """Decode CE branch log-probs into text strings.

        1. Argmax over log_probs_ce  →  frame-level token ids  [B, T]
        2. For each sample, truncate at the first blank (or encoded_len)
        3. Convert token ids to text via the tokenizer

        No CTC deduplication or blank removal is performed — only argmax
        followed by truncation at the first blank.
        """
        blank = self.left_ce_loss.blank_id
        B, T, _ = log_probs_ce.shape

        predictions = log_probs_ce.detach().argmax(dim=-1)  # [B, T]
        is_blank = predictions == blank

        first_blank = is_blank.long().argmax(dim=-1)  # [B]
        has_blank = is_blank.any(dim=-1)  # [B]
        first_blank = torch.where(has_blank, first_blank,
                                  torch.full_like(first_blank, T))

        cutoff = torch.minimum(first_blank, encoded_len)  # [B]

        texts = []
        for b in range(B):
            token_ids = predictions[b, : cutoff[b].item()].cpu().tolist()
            texts.append(self.decoding.decode_ids_to_str(token_ids))
        return texts

    # ------------------------------------------------------------------
    # Validation pass (CTC + CE branch)
    # ------------------------------------------------------------------

    def validation_pass(self, batch, batch_idx, dataloader_idx=0):
        """Extends the parent validation pass with CE-branch WER metrics."""
        if self.is_interctc_enabled():
            AccessMixin.set_access_enabled(access_enabled=True, guid=self.model_guid)

        signal, signal_len, transcript, transcript_len = batch
        is_dali = isinstance(batch, DALIOutputs) and batch.has_processed_signal

        fwd_kwargs = (
            dict(processed_signal=signal, processed_signal_length=signal_len)
            if is_dali else
            dict(input_signal=signal, input_signal_length=signal_len)
        )

        # ── Run encoder once ──────────────────────────────────────────────
        enc_hidden, encoded_len = self._forward_encoder(**fwd_kwargs)

        # ── CTC path ──────────────────────────────────────────────────────
        log_probs = self.decoder(encoder_output=enc_hidden.transpose(1, 2))  # [B, T, V]

        ctc_loss = self.loss(
            log_probs=log_probs,
            targets=transcript,
            input_lengths=encoded_len,
            target_lengths=transcript_len,
        )
        ctc_loss, metrics = self.add_interctc_losses(
            ctc_loss,
            transcript,
            transcript_len,
            compute_wer=True,
            log_wer_num_denom=True,
            log_prefix="val_",
        )

        self.wer.update(
            predictions=log_probs,
            targets=transcript,
            targets_lengths=transcript_len,
            predictions_lengths=encoded_len,
        )
        wer, wer_num, wer_denom = self.wer.compute()
        self.wer.reset()

        # ── CE branch ─────────────────────────────────────────────────────
        log_probs_ce = self._ce_branch_forward(enc_hidden, encoded_len)

        ce_loss = self.left_ce_loss(
            log_probs=log_probs_ce,
            encoded_len=encoded_len,
            transcript=transcript,
            transcript_len=transcript_len,
        )

        # Combine losses (same weights as training)
        loss_value = self.ctc_weight * ctc_loss + self.ce_weight * ce_loss

        # CE WER (argmax + first-blank cutoff)
        ce_hyp_texts = self._decode_ce_to_strings(log_probs_ce, encoded_len)
        ce_ref_texts = [
            self.decoding.decode_ids_to_str(
                transcript[b, : transcript_len[b]].cpu().tolist()
            )
            for b in range(transcript.shape[0])
        ]
        ce_wer_num = 0
        ce_wer_denom = 0
        for hyp_t, ref_t in zip(ce_hyp_texts, ce_ref_texts):
            ref_list = ref_t.split()
            hyp_list = hyp_t.split()
            ce_wer_denom += len(ref_list)
            ce_wer_num += editdistance.eval(hyp_list, ref_list)
        ce_wer = ce_wer_num / ce_wer_denom if ce_wer_denom > 0 else 0.0

        device = log_probs.device
        metrics.update({
            'val_loss': loss_value,
            'val_ctc_loss': ctc_loss,
            'val_ce_loss': ce_loss,
            'val_wer_num': wer_num,
            'val_wer_denom': wer_denom,
            'val_wer': wer,
            'val_ce_wer_num': torch.tensor(ce_wer_num, dtype=torch.float32, device=device),
            'val_ce_wer_denom': torch.tensor(ce_wer_denom, dtype=torch.float32, device=device),
            'val_ce_wer': torch.tensor(ce_wer, dtype=torch.float32, device=device),
        })

        self.log('global_step', torch.tensor(self.trainer.global_step, dtype=torch.float32, device=device))

        if AccessMixin.is_access_enabled(self.model_guid):
            AccessMixin.reset_registry(self)

        return metrics

    # ------------------------------------------------------------------
    # Epoch-end aggregation
    # ------------------------------------------------------------------

    def multi_validation_epoch_end(self, outputs, dataloader_idx: int = 0):
        # Let the parent chain aggregate val_loss and CTC val_wer
        result = super().multi_validation_epoch_end(outputs, dataloader_idx)

        tensorboard_logs = result.get('log', {})

        # Aggregate CE losses and CE WER across batches
        if outputs and 'val_ctc_loss' in outputs[0]:
            tensorboard_logs['val_ctc_loss'] = torch.stack(
                [x['val_ctc_loss'] for x in outputs]
            ).mean()

        if outputs and 'val_ce_loss' in outputs[0]:
            tensorboard_logs['val_ce_loss'] = torch.stack(
                [x['val_ce_loss'] for x in outputs]
            ).mean()

        if outputs and 'val_ce_wer_num' in outputs[0]:
            ce_wer_num = torch.stack([x['val_ce_wer_num'] for x in outputs]).sum()
            ce_wer_denom = torch.stack([x['val_ce_wer_denom'] for x in outputs]).sum()
            tensorboard_logs['val_ce_wer'] = ce_wer_num / ce_wer_denom.clamp(min=1)

        result['log'] = tensorboard_logs
        return result

    def multi_test_epoch_end(self, outputs, dataloader_idx: int = 0):
        # Let the parent chain aggregate test_loss and CTC test_wer
        result = super().multi_test_epoch_end(outputs, dataloader_idx)

        tensorboard_logs = result.get('log', {})

        if outputs and 'test_ctc_loss' in outputs[0]:
            tensorboard_logs['test_ctc_loss'] = torch.stack(
                [x['test_ctc_loss'] for x in outputs]
            ).mean()

        if outputs and 'test_ce_loss' in outputs[0]:
            tensorboard_logs['test_ce_loss'] = torch.stack(
                [x['test_ce_loss'] for x in outputs]
            ).mean()

        if outputs and 'test_ce_wer_num' in outputs[0]:
            ce_wer_num = torch.stack([x['test_ce_wer_num'] for x in outputs]).sum()
            ce_wer_denom = torch.stack([x['test_ce_wer_denom'] for x in outputs]).sum()
            tensorboard_logs['test_ce_wer'] = ce_wer_num / ce_wer_denom.clamp(min=1)

        result['log'] = tensorboard_logs
        return result

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_nb):
        if AccessMixin.is_access_enabled(self.model_guid):
            AccessMixin.reset_registry(self)
        if self.is_interctc_enabled():
            AccessMixin.set_access_enabled(access_enabled=True, guid=self.model_guid)

        signal, signal_len, transcript, transcript_len = batch

        # ── Run encoder once ──────────────────────────────────────────────
        fwd_kwargs = (
            dict(input_signal=signal, input_signal_length=signal_len)
        )
        enc_hidden, encoded_len = self._forward_encoder(**fwd_kwargs)

        # ── CTC path: enc_hidden → CTC decoder ───────────────────────────
        # encoder output is [B, T, D]; CTC decoder (Conv1d) expects [B, D, T]
        log_probs = self.decoder(encoder_output=enc_hidden.transpose(1, 2))  # [B, T, V]
        greedy_predictions = log_probs.argmax(dim=-1)

        if hasattr(self, "_trainer") and self._trainer is not None:
            log_every_n_steps = self._trainer.log_every_n_steps
        else:
            log_every_n_steps = 1

        ctc_loss = self.loss(
            log_probs=log_probs,
            targets=transcript,
            input_lengths=encoded_len,
            target_lengths=transcript_len,
        )

        # ── CE branch: new layers on top of encoder output ────────────────
        ce_input = enc_hidden.detach() if self.detach_encoder else enc_hidden
        log_probs_ce = self._ce_branch_forward(ce_input, encoded_len)

        ce_loss = self.left_ce_loss(
            log_probs=log_probs_ce,
            encoded_len=encoded_len,
            transcript=transcript,
            transcript_len=transcript_len,
        )

        # ── Combine ────────────────────────────────────────────────────────
        if self.ctc_no_repeat_weight > 0.0:
            no_repeat_loss = self._ctc_no_repeat_loss(log_probs, encoded_len)
        else:
            no_repeat_loss = torch.zeros(1, device=log_probs.device)
        loss_value = (self.ctc_weight * ctc_loss
                      + self.ce_weight * ce_loss
                      + self.ctc_no_repeat_weight * no_repeat_loss)
        loss_value = self.add_auxiliary_losses(loss_value)
        loss_value, tensorboard_logs = self.add_interctc_losses(
            loss_value, transcript, transcript_len,
            compute_wer=((batch_nb + 1) % log_every_n_steps == 0),
        )

        if AccessMixin.is_access_enabled(self.model_guid):
            AccessMixin.reset_registry(self)

        tensorboard_logs.update({
            "train_loss": loss_value,
            "train_ctc_loss": ctc_loss,
            "train_ce_loss": ce_loss,
            "train_ctc_no_repeat_loss": no_repeat_loss,
            "learning_rate": self._optimizer.param_groups[0]["lr"],
            "global_step": torch.tensor(self.trainer.global_step, dtype=torch.float32),
        })

        if (batch_nb + 1) % log_every_n_steps == 0:
            self.wer.update(
                predictions=log_probs,
                targets=transcript,
                targets_lengths=transcript_len,
                predictions_lengths=encoded_len,
            )
            wer, _, _ = self.wer.compute()
            self.wer.reset()
            tensorboard_logs.update({"training_batch_wer": wer})

            # ── CE-branch WER (argmax + first-blank cutoff, no CTC collapse) ──
            ce_hyp_texts = self._decode_ce_to_strings(log_probs_ce, encoded_len)
            ce_ref_texts = [
                self.decoding.decode_ids_to_str(
                    transcript[b, : transcript_len[b]].cpu().tolist()
                )
                for b in range(transcript.shape[0])
            ]
            ce_wer_scores = 0
            ce_wer_words = 0
            for hyp_t, ref_t in zip(ce_hyp_texts, ce_ref_texts):
                ref_list = ref_t.split()
                hyp_list = hyp_t.split()
                ce_wer_words += len(ref_list)
                ce_wer_scores += editdistance.eval(hyp_list, ref_list)
            if ce_wer_words > 0:
                ce_wer = ce_wer_scores / ce_wer_words
            else:
                ce_wer = 0.0

            if ce_hyp_texts and self.wer.log_prediction:
                logging.info(f"CE_WER reference:{ce_ref_texts[0]}")
                logging.info(f"CE_WER predicted:{ce_hyp_texts[0]}")
            tensorboard_logs.update({"training_batch_ce_wer": ce_wer})

        self.log_dict(tensorboard_logs, on_step=True, on_epoch=False, prog_bar=False, logger=True)
        return {"loss": loss_value}
