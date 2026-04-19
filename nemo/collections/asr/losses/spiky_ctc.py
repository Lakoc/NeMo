# !/usr/bin/python
# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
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
import torch
from torch import nn
from nemo.core.classes import Serialization, Typing, typecheck
from nemo.core.neural_types import LabelsType, LengthsType, LogprobsType, LossType, NeuralType

__all__ = ['SpikyCTCLoss']

import torch
from torch.autograd import Function


class SafeLogAddExp(Function):
    """
    logaddexp(a, b) = log(exp(a) + exp(b)) with a NaN-safe backward.

    Gradient of logaddexp w.r.t. a: softmax([a, b])[0] = exp(a-result)
    When result == -inf (both inputs -inf): exp(-inf - (-inf)) = exp(nan).
    Fix: treat those positions as 0 gradient (the output is -inf and
    contributes nothing meaningful to the loss).
    """
    @staticmethod
    def forward(ctx, a, b):
        result = torch.logaddexp(a, b)
        ctx.save_for_backward(a, b, result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        a, b, result = ctx.saved_tensors
        # Gradient: exp(input - result), i.e. softmax over the two inputs
        grad_a = torch.exp(a - result)
        grad_b = torch.exp(b - result)
        # Where result is -inf, both grads are nan (exp(-inf - (-inf))).
        # These positions carry zero signal — zero them out.
        nan_mask = torch.isinf(result)
        grad_a = grad_a.masked_fill(nan_mask, 0.0)
        grad_b = grad_b.masked_fill(nan_mask, 0.0)
        return grad_output * grad_a, grad_output * grad_b


def safe_logaddexp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return SafeLogAddExp.apply(a, b)

class SpikyCTCLoss(nn.Module, Serialization, Typing):
    """
    CTC loss where real label positions are emitted in exactly one frame
    but blank positions can self-loop freely (no deduplication).

    Transition rules at label-sequence position s, time t:
      ① stay:  allowed only if label_seq[s] == blank
      ② s-1:   always allowed
      ③ s-2:   allowed if label_seq[s] != blank (no consecutive-repeat check)
    """

    @property
    def input_types(self):
        return {
            "log_probs": NeuralType(('B', 'T', 'D'), LogprobsType()),
            "targets": NeuralType(('B', 'T'), LabelsType()),
            "input_lengths": NeuralType(tuple('B'), LengthsType()),
            "target_lengths": NeuralType(tuple('B'), LengthsType()),
        }

    @property
    def output_types(self):
        return {"loss": NeuralType(elements_type=LossType())}

    def __init__(self, num_classes, zero_infinity=False, reduction='mean_batch'):
        self._blank = num_classes
        if reduction not in ['none', 'mean', 'sum', 'mean_batch', 'mean_volume']:
            raise ValueError('`reduction` must be one of [none, mean, sum, mean_batch, mean_volume]')
        self.config_reduction = reduction
        self._apply_reduction = reduction in ('mean_batch', 'mean_volume')
        self._zero_infinity = zero_infinity
        super().__init__()

    def reduce(self, losses, target_lengths):
        if self.config_reduction == 'mean_batch':
            return losses.mean()
        elif self.config_reduction == 'mean_volume':
            return losses.sum() / target_lengths.sum()
        elif self.config_reduction == 'mean':
            return losses.mean()
        elif self.config_reduction == 'sum':
            return losses.sum()
        return losses  # 'none'

    @typecheck()
    def forward(self, log_probs, targets, input_lengths, target_lengths):
        # NeMo convention: log_probs is (B, T, D) — transpose to (T, B, D)
        log_probs = log_probs.transpose(0, 1)
        input_lengths = input_lengths.long()
        target_lengths = target_lengths.long()
        targets = targets.long()

        losses = self._spiky_ctc(log_probs, targets, input_lengths, target_lengths)

        if self._zero_infinity:
            losses = torch.where(torch.isinf(losses), torch.zeros_like(losses), losses)

        if self._apply_reduction or self.config_reduction in ('mean', 'sum'):
            return self.reduce(losses, target_lengths)
        return losses

    def _spiky_ctc(self, log_probs, targets, input_lengths, target_lengths):
        T, N, C = log_probs.shape
        S = targets.shape[1]
        L = 2 * S + 1
        device = log_probs.device
        NEG_INF = float('-inf')

        label_seq = torch.full((N, L), self._blank, dtype=torch.long, device=device)
        label_seq[:, 1::2] = targets.clamp(min=0)
        is_blank = (label_seq == self._blank)

        lp = log_probs.gather(
            dim=2,
            index=label_seq[None].expand(T, N, L),
        )

        s_idx   = torch.arange(L, device=device)
        valid_L = (2 * target_lengths + 1).clamp(max=L)
        len_mask = s_idx[None, :] < valid_L[:, None]
        t_valid  = torch.arange(T, device=device)[:, None, None] \
                         < input_lengths[None, :, None]

        lp = lp.masked_fill(~len_mask[None], NEG_INF)
        lp = lp.masked_fill(~t_valid, NEG_INF)

        alpha = torch.full((T, N, L), NEG_INF, device=device)
        alpha[0, :, 0] = lp[0, :, 0]

        for t in range(1, T):
            a_prev = alpha[t - 1]

            stay = torch.where(is_blank, a_prev,
                               torch.full_like(a_prev, NEG_INF))

            adv = torch.full_like(a_prev, NEG_INF)
            adv[:, 1:] = a_prev[:, :-1]

            skip = torch.full_like(a_prev, NEG_INF)
            skip[:, 2:] = a_prev[:, :-2].masked_fill(is_blank[:, 2:], NEG_INF)

            # Use safe_logaddexp everywhere to prevent NaN gradients
            # at positions where all incoming paths are -inf
            alpha[t] = safe_logaddexp(
                           safe_logaddexp(stay, adv), skip
                       ) + lp[t]

        n_idx      = torch.arange(N, device=device)
        t_last     = (input_lengths - 1).clamp(min=0, max=T - 1)
        last_pos   = (valid_L - 1).clamp(min=0, max=L - 1)
        second_pos = (valid_L - 2).clamp(min=0, max=L - 1)

        end_last   = alpha[t_last, n_idx, last_pos]
        end_second = alpha[t_last, n_idx, second_pos]

        distinct = (last_pos != second_pos)
        log_p = torch.where(distinct,
                            safe_logaddexp(end_last, end_second),
                            end_last)

        return -log_p