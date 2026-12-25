# SPDX-License-Identifier: Apache-2.0
"""check_sampler_index_cache: a warning when the sampler index is not cached on the shared filesystem."""

from __future__ import annotations

from omegaconf import OmegaConf

from chi.config.runconfig import check_sampler_index_cache


def _cfg(cache, staging="/dev/shm/sampler_index"):
    return OmegaConf.create(
        {"cluster": {"sampler_index_root": staging}, "data": {"packing": {"index_cache_dir": cache}}}
    )


def test_unset_or_node_local_cache_warns_and_a_shared_one_does_not():
    assert "is null" in check_sampler_index_cache(_cfg(None))
    assert "node-local (/dev/shm)" in check_sampler_index_cache(_cfg("/dev/shm/idx"))
    assert "node-local (/tmp)" in check_sampler_index_cache(_cfg("/tmp/idx"))
    assert "node-local (/local/nvme)" in check_sampler_index_cache(_cfg("/local/nvme/idx", staging="/local/nvme"))
    assert check_sampler_index_cache(_cfg("/lustre/site/runs/sampler_index_cache")) is None
    assert check_sampler_index_cache(_cfg("/tmpfoo/idx")) is None
