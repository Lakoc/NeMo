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
Fine-tune a pretrained Parakeet CTC model on LibriSpeech using a mixed
CTC + left-aligned cross-entropy objective.

Quick start
-----------
1.  Prepare LibriSpeech manifests:

    python scripts/dataset_processing/get_librispeech_data.py \\
        --data_root /data/librispeech \\
        --data_sets train_clean_100,dev_clean

    This produces JSON manifests at /data/librispeech/train_clean_100.json, etc.

2.  Run fine-tuning:

    python examples/asr/asr_ctc/finetune_parakeet_left_ce.py \\
        pretrained_model=nvidia/parakeet-ctc-1.1b \\
        model.train_ds.manifest_filepath=/data/librispeech/train_clean_100.json \\
        model.validation_ds.manifest_filepath=/data/librispeech/dev_clean.json \\
        left_ce.ctc_weight=0.7 \\
        left_ce.ce_weight=0.3 \\
        trainer.devices=1 \\
        trainer.accelerator=gpu \\
        trainer.max_epochs=20

    To use pure CE (no CTC):
        left_ce.ctc_weight=0.0  left_ce.ce_weight=1.0

    To freeze the encoder and only tune the linear head:
        freeze_encoder=true

Strategy notes
--------------
* The pretrained Parakeet model is loaded via ``EncDecCTCModelBPE.from_pretrained()``,
  which downloads the .nemo file, restores the full model (encoder + decoder +
  tokenizer), and sets it in eval mode.  We then re-wrap it as
  ``ParakeetCTCWithLeftCE`` by transferring the weights.
* Alternatively, ``init_from_pretrained_model`` / ``init_from_nemo_model`` keys
  in the config are also honoured via ``maybe_init_from_pretrained_checkpoint``.
* The tokenizer is extracted from the pretrained .nemo archive so you do not
  need to train a new tokenizer.
* Left-aligned CE builds dense frame-level targets by packing the N ground-truth
  tokens flush to the left of the T-frame encoder output window.  Positions
  beyond N are masked with ignore_index=-100, contributing zero gradient.
"""

import os

import torch
import lightning.pytorch as pl
from omegaconf import OmegaConf, open_dict

from nemo.collections.asr.models.ctc_bpe_models import EncDecCTCModelBPE
from nemo.collections.asr.models.parakeet_spiky_ctc_model import ParakeetSpikyCTC
from nemo.core.config import hydra_runner
from nemo.utils import logging
from nemo.utils.exp_manager import exp_manager
from nemo.utils.trainer_utils import resolve_trainer_cfg


def _resolve(node):
    """Bake all OmegaConf interpolations into literal values."""
    return OmegaConf.create(OmegaConf.to_container(node, resolve=True))


def _build_override_config(base_cfg: OmegaConf, finetune_cfg: OmegaConf) -> OmegaConf:
    """
    Merge the pretrained model's internal config with fine-tuning overrides.

    We start from the pretrained model's own config (correct architecture,
    tokenizer paths with ``nemo:`` artifact references intact) and then patch
    in the dataset / optimizer / augmentation settings from the fine-tuning
    YAML.  All interpolations in the fine-tuning YAML are resolved eagerly so
    they survive being moved into a different config tree.
    """
    with open_dict(base_cfg):
        base_cfg.train_ds = _resolve(finetune_cfg.model.train_ds)
        base_cfg.validation_ds = _resolve(finetune_cfg.model.validation_ds)
        if finetune_cfg.model.get("test_ds"):
            base_cfg.test_ds = _resolve(finetune_cfg.model.test_ds)
        base_cfg.optim = _resolve(finetune_cfg.model.optim)
        base_cfg.log_prediction = finetune_cfg.model.get("log_prediction", False)
        if finetune_cfg.model.get("spec_augment"):
            base_cfg.spec_augment = _resolve(finetune_cfg.model.spec_augment)
        # restore_from → from_config_dict → __init__ without any class-variable stash.
        spiky_cfg = finetune_cfg.get("spiky_ctc", None)
        if spiky_cfg is not None:
            base_cfg.spiky_ctc = _resolve(spiky_cfg)
    return base_cfg



class StdoutLogger(pl.Callback):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        metrics = trainer.callback_metrics
        loss = metrics.get("train_loss") or metrics.get("loss")
        if loss is not None and trainer.global_step % 10 == 0:
            print("Train metrics available:", dict(trainer.callback_metrics), flush=True)

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.global_step == 0:
            return  # skip sanity check val
        print("Val metrics available:", dict(trainer.callback_metrics), flush=True)

@hydra_runner(config_path="../conf/parakeet/", config_name="parakeet_spiky_ctc_finetune_librispeech")
def main(cfg):
    torch.set_float32_matmul_precision('medium')
    logging.info(f'Hydra config:\n{OmegaConf.to_yaml(cfg)}')

    # ── 1. Resolve the .nemo file path ────────────────────────────────────
    # We need the path so we can call restore_from() on *our* subclass.
    # from_pretrained(..., return_model_file=True) downloads the file (or
    # returns the cached copy) without instantiating the model.
    pretrained_model_name = cfg.get("pretrained_model", None)
    if pretrained_model_name is None:
        raise ValueError(
            "Please set `pretrained_model` in the config to a HuggingFace model "
            "name (e.g. 'nvidia/parakeet-ctc-1.1b') or a local .nemo file path."
        )

    if os.path.isfile(pretrained_model_name) and pretrained_model_name.endswith(".nemo"):
        nemo_path = pretrained_model_name
    else:
        logging.info(f"Resolving pretrained model file for: {pretrained_model_name}")
        nemo_path = EncDecCTCModelBPE.from_pretrained(pretrained_model_name, return_model_file=True)
    logging.info(f"Using .nemo file: {nemo_path}")

    # ── 2. Build the merged override config ───────────────────────────────
    # Load the config that is baked into the .nemo archive (return_config=True
    # unpacks only the YAML, no weights are loaded yet).
    base_model_cfg = EncDecCTCModelBPE.restore_from(nemo_path, return_config=True)
    override_cfg = _build_override_config(base_model_cfg, cfg)

    # ── 3. Construct trainer ───────────────────────────────────────────────
    trainer = pl.Trainer(**resolve_trainer_cfg(cfg.trainer), callbacks=[StdoutLogger()])
    # Resolve exp_manager config so interpolations like ${name} in
    # wandb_logger_kwargs.name are baked in before exp_manager reads them.
    exp_manager_cfg = _resolve(cfg.exp_manager) if cfg.get("exp_manager") else None
    exp_manager(trainer, exp_manager_cfg)

    # ── 4. Restore the model as ParakeetCTCWithLeftCE ─────────────────────
    # This is the correct NeMo pattern: restore_from sets app_state correctly
    # before __init__ runs, so nemo_file_folder is never None during tokenizer
    # setup.  The merged override_cfg replaces the internal model_config.yaml.
    logging.info("Restoring ParakeetCTCWithLeftCE from pretrained weights ...")
    asr_model = ParakeetSpikyCTC.restore_from(
        restore_path=nemo_path,
        override_config_path=override_cfg,
        trainer=trainer,
        strict=False
    )


    # ── 6. Set up dataloaders and optimizer ───────────────────────────────
    # restore_from() skips dataloader and optimizer setup (the model is in
    # "being restored" state during __init__).  They must be called explicitly
    # after restoration — this is standard NeMo fine-tuning practice.
    asr_model.setup_training_data(override_cfg.train_ds)
    asr_model.setup_multiple_validation_data(override_cfg.validation_ds)

    # ── 8. Optional encoder freeze ────────────────────────────────────────
    if cfg.get("freeze_encoder", False):
        logging.info("Freezing encoder weights (only decoder head will be trained).")
        asr_model.encoder.freeze()
        n_frozen = sum(p.numel() for p in asr_model.encoder.parameters() if not p.requires_grad)
        n_total = sum(p.numel() for p in asr_model.parameters())
        logging.info(f"  Frozen params: {n_frozen:,} / {n_total:,} total")



    asr_model.setup_optimization(override_cfg.optim)
    # ── 9. Train ───────────────────────────────────────────────────────────
    trainer.fit(asr_model)

    # ── 10. Optional test ──────────────────────────────────────────────────
    if hasattr(cfg.model, 'test_ds') and cfg.model.test_ds.manifest_filepath is not None:
        if asr_model.prepare_test(trainer):
            trainer.test(asr_model)


if __name__ == '__main__':
    import sys
    # When using PyTorch Lightning DDP with Hydra, Lightning spawns subprocesses that may be
    # fed internal hydra overrides as a single or multiple unrecognized arguments.
    # We strip these out to prevent argparse from crashing in child processes.
    # cleaned_args = []
    # for arg in sys.argv:
    #     if any(arg.startswith(prefix) for prefix in ["hydra.run.dir=", "hydra.job.name=", "hydra.output_subdir="]):
    #         continue
    #     # Sometimes multiple hydra arguments are concatenated into a single string by Lightning
    #     if "hydra.run.dir=" in arg and "hydra.job.name=" in arg:
    #         continue
    #     cleaned_args.append(arg)
    # sys.argv = cleaned_args

    main()
