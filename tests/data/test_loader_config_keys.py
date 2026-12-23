# SPDX-License-Identifier: Apache-2.0
"""The run-config keys that replaced tuning environment variables: ``data.loader.zarr_threads`` / ``zarr_max_open_files`` /
and ``stream_wait_log_interval``. (``cluster.sampler_index_root`` and ``data.packing.require_staged_index``
are tested with the sampler: ``test_sampler_index_fallback.py``.)"""

from __future__ import annotations

import logging

from omegaconf import OmegaConf

from chi.config.runconfig import run_output_dir
from chi.data.microbatch import MicrobatchStream
from chi.data.reader_factory import direct_read_options, make_reader
from chi.data.zarr_direct import DEFAULT_MAX_FDS, DEFAULT_THREADS

from .test_zarr_direct import _build_packed_store


def test_the_direct_reader_options_come_from_data_loader_and_default_when_absent():
    cfg = OmegaConf.create({"data": {"loader": {"zarr_threads": 2, "zarr_max_open_files": 16}}})
    assert direct_read_options(cfg) == {"direct_threads": 2, "direct_max_fds": 16}
    assert direct_read_options(OmegaConf.create({"data": {}})) == {"direct_threads": None, "direct_max_fds": None}
    assert (DEFAULT_THREADS, DEFAULT_MAX_FDS) == (4, 256)


def test_the_reader_options_travel_with_the_reader_into_its_direct_arrays(tmp_path):
    reader = make_reader(_build_packed_store(tmp_path / "s.zarr", sharded=True), direct_threads=2, direct_max_fds=16)
    assert reader._direct is not None
    assert all((d._threads, d._max_fds) == (2, 16) for d in reader._direct.values())
    default = make_reader(_build_packed_store(tmp_path / "d.zarr", sharded=True))
    assert all((d._threads, d._max_fds) == (DEFAULT_THREADS, DEFAULT_MAX_FDS) for d in default._direct.values())


def test_the_stream_wait_log_interval_logs_every_n_batches(caplog):
    stream = MicrobatchStream.__new__(MicrobatchStream)
    stream.rank, stream._wait_log_every = 0, 3
    with caplog.at_level(logging.INFO, logger="chi.data.microbatch"):
        for _ in range(3):
            stream._record_wait(0.5)
    assert [r.getMessage() for r in caplog.records if "stream wait over 3 batches" in r.getMessage()]


def test_the_run_output_dir_is_under_cluster_run_dir():
    base = {"job": {"run_name": "r", "timestamp_id": "t"}}
    assert run_output_dir(OmegaConf.create({**base, "cluster": {"run_dir": "/runs"}})) == "/runs/r/t"
    assert run_output_dir(OmegaConf.create(base)) == "./logs/r/t"
