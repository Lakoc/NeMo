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
Left-aligned Cross-Entropy loss for CTC-trained ASR models.

Motivation
----------
CTC produces a frame-level probability distribution over (vocabulary + blank)
of shape [B, T, V].  Standard CE requires a dense frame-level target of shape
[B, T].  "Left-aligned CE" builds this dense target by packing the N ground-
truth (or greedy-decoded) tokens flush to the LEFT of the T-frame window and
filling the remaining T-N positions with ``ignore_index`` so they contribute
zero gradient:

    frame:   0   1   2  ...  N-1  N  ...  T-1
    target:  t0  t1  t2 ...  tN-1  <ign> <ign>

This is equivalent to asking the model to emit exactly one token per frame
for the first N frames and then remain silent — a natural, causally ordered
supervision signal.

Two target-construction modes are supported:
  * ``use_gt_targets=True``  (recommended for fine-tuning): use the ground-
    truth transcript tokens directly, left-padded into [B, T].
  * ``use_gt_targets=False``: collapse repeats + blanks from the model's own
    greedy argmax predictions and left-pack those.  This is a "self-distillation"
    variant that can be useful for curriculum-style training but produces noisy
    targets when the model is still far from converged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["LeftAlignedCELoss"]


class LeftAlignedCELoss(nn.Module):
    """Cross-entropy loss with left-aligned dense targets built from CTC output.

    Args:
        blank_id (int): Index of the CTC blank token in the vocabulary.
        ignore_index (int): Label value to ignore when computing CE.
            Defaults to -100 (PyTorch's default for ``F.cross_entropy``).
        use_gt_targets (bool): If ``True`` (default), build the dense target
            from the ground-truth ``transcript`` tensor.  If ``False``, build
            it from greedy argmax predictions (``log_probs.argmax(-1)``).
        reduction (str): ``'mean'`` (default) or ``'sum'``.
    """

    def __init__(
        self,
        blank_id: int,
        ignore_index: int = -100,
        use_gt_targets: bool = True,
        reduction: str = "mean",
    ):
        super().__init__()
        self.blank_id = blank_id
        self.ignore_index = ignore_index
        self.use_gt_targets = use_gt_targets
        self.reduction = reduction

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _collapse_ctc_sequence(self, ids: torch.Tensor) -> torch.Tensor:
        """Remove blanks and consecutive repeats from a 1-D integer tensor.

        Args:
            ids: 1-D LongTensor of length T (greedy frame predictions).

        Returns:
            1-D LongTensor of collapsed tokens (length <= T).
        """
        # Remove blanks
        mask = ids != self.blank_id
        ids = ids[mask]
        if ids.numel() == 0:
            return ids
        # Remove consecutive duplicates
        keep = torch.cat([torch.tensor([True], device=ids.device), ids[1:] != ids[:-1]])
        return ids[keep]

    def _build_left_aligned_targets(
        self,
        log_probs: torch.Tensor,          # [B, T, V]
        encoded_len: torch.Tensor,         # [B]
        transcript: torch.Tensor,          # [B, L]
        transcript_len: torch.Tensor,      # [B]
    ) -> torch.Tensor:
        """Construct the dense [B, T] integer target tensor.

        Positions beyond ``encoded_len[b]`` are always set to ``ignore_index``.
        The first ``N_b`` positions (where ``N_b`` is the number of tokens for
        sample *b*) are filled with the token ids; positions ``N_b .. T-1``
        inside the valid encoder range are also set to ``ignore_index``.
        """
        B, T, _V = log_probs.shape
        targets = log_probs.new_full((B, T), fill_value=self.blank_id, dtype=torch.long)

        for b in range(B):
            t_len = encoded_len[b].item()

            if self.use_gt_targets:
                n_tokens = transcript_len[b].item()
                tokens = transcript[b, :n_tokens]          # ground-truth ids
            else:
                # Greedy predictions for this sample's valid frames
                greedy = log_probs[b, :t_len].argmax(dim=-1)   # [t_len]
                tokens = self._collapse_ctc_sequence(greedy)
                n_tokens = tokens.shape[0]

            # Safety: if we have more tokens than frames, truncate.
            n_place = min(int(n_tokens), int(t_len))
            if n_place > 0:
                targets[b, :n_place] = tokens[:n_place]

        return targets

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        log_probs: torch.Tensor,           # [B, T, V]  (log-softmax outputs)
        encoded_len: torch.Tensor,          # [B]
        transcript: torch.Tensor,           # [B, L]
        transcript_len: torch.Tensor,       # [B]
    ) -> torch.Tensor:
        """Compute the left-aligned cross-entropy loss.

        Args:
            log_probs: Log-probabilities from the CTC decoder, shape [B, T, V].
                These should be **log-probabilities** (output of ``log_softmax``).
                ``F.nll_loss`` (used internally) expects log-probabilities.
            encoded_len: Valid frame lengths per sample, shape [B].
            transcript: Ground-truth token ids, shape [B, L].
                Only used when ``use_gt_targets=True``.
            transcript_len: Number of valid tokens per sample, shape [B].
                Only used when ``use_gt_targets=True``.

        Returns:
            Scalar loss tensor.
        """
        targets = self._build_left_aligned_targets(log_probs, encoded_len, transcript, transcript_len)

        # F.nll_loss expects [N, C] input and [N] target.
        # Reshape to [B*T, V] / [B*T] and let ignore_index handle masking.
        B, T, V = log_probs.shape
        loss = F.nll_loss(
            log_probs.reshape(B * T, V),
            targets.reshape(B * T),
            ignore_index=self.ignore_index,
            reduction=self.reduction,
        )
        return loss

