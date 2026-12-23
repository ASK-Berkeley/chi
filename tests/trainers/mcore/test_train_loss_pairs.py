# SPDX-License-Identifier: Apache-2.0
"""The train losses reach Megatron as ``[value, 1]`` pairs, the form its ``train_step`` all-reduces over the data-parallel group.

A 1-element loss is averaged over one rank's microbatches only, so the logged train loss would be the logging rank's own value.
"""

import pytest
import torch


pytest.importorskip("megatron.core")


def test_train_losses_are_count_pairs():
    from chi.trainers.mcore.pretrain import _dp_mean_pairs

    reduced = {"pbe_energy": torch.tensor(0.25, dtype=torch.float64), "loss": torch.tensor([1.5])}
    out = _dp_mean_pairs(reduced)
    assert set(out) == set(reduced)
    for name, value in out.items():
        assert value.shape == (2,) and value.dtype == torch.float32
        assert float(value[1]) == 1.0
        assert float(value[0]) == pytest.approx(float(reduced[name].reshape(())))
    # the Megatron reduction of two microbatches on two ranks: sum the pairs, divide -> the mean of the four values
    pairs = [_dp_mean_pairs({"loss": torch.tensor(v)})["loss"] for v in (1.0, 2.0, 3.0, 6.0)]
    total = torch.vstack(pairs).sum(dim=0)
    assert float(total[0] / total[1]) == pytest.approx(3.0)
