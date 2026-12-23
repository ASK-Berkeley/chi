# SPDX-License-Identifier: Apache-2.0
"""``--chi-checkpoint``: a native Chi checkpoint for the GPU runs of the examples (the ``chi_checkpoint`` fixture skips without
CUDA or without the option)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch


def pytest_addoption(parser: pytest.Parser) -> None:
    try:
        parser.addoption(
            "--chi-checkpoint", default=None, help="native Chi checkpoint (model.safetensors) for the GPU tests"
        )
    except ValueError:  # already registered by the root conftest
        pass


@pytest.fixture(scope="session")
def chi_checkpoint(request: pytest.FixtureRequest) -> str:
    path = request.config.getoption("--chi-checkpoint")
    if not torch.cuda.is_available() or not path:
        pytest.skip("needs CUDA and --chi-checkpoint")
    if not Path(path).is_file():
        pytest.fail(f"--chi-checkpoint {path} does not exist")
    return str(path)
