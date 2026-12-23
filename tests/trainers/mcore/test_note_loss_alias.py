# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``TrainingFeatureManager.note_loss`` keeps its own copy of the microbatch loss.

the multi-process trainer divides the ``loss_func`` output IN PLACE by ``num_microbatches`` right after the call
(``schedules.forward_step_calc_loss``). An fp64 total reached ``note_loss`` as an alias of that tensor (``detach`` /
``to(float64)`` share storage), so the loss-spike arm saw the divided value at ``num_microbatches > 1``
(1.5 instead of 6.0). fp32 totals were copied by the dtype cast and never aliased.
"""

from __future__ import annotations

import pytest
import torch

from chi.trainers.mcore.training_features import TrainingFeatureManager


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_noted_loss_survives_megatrons_in_place_division(dtype):
    mgr = TrainingFeatureManager.__new__(TrainingFeatureManager)
    mgr._loss_sum, mgr._loss_count = None, 0
    x = torch.tensor(3.0, dtype=dtype, requires_grad=True)
    total = x * 2.0  # loss_func's sum(loss_dict.values())
    mgr.note_loss(total)
    total /= 4  # schedules.forward_step_calc_loss: output_tensor /= num_microbatches
    loss_sum, count = mgr.consume_step_loss()
    assert count == 1 and float(loss_sum) == 6.0
