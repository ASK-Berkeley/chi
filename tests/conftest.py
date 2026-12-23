# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Shared test fixtures and helpers: the options, the seeds and devices, the tiny Chi network and the synthetic packed batches."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest
import torch


def pytest_addoption(parser):
    parser.addoption(
        "--cuda-only",
        action="store_true",
        default=False,
        help="Skip tests that fall back to CPU (useful for catching CUDA-only regressions).",
    )
    parser.addoption(
        "--chi-checkpoint",
        default=None,
        help="Path of a native Chi checkpoint, for the tests that load a trained model (they need CUDA too).",
    )
    parser.addoption(
        "--chi-data-path",
        default=None,
        help="The Zarr dataset root (cluster.data_path_full), for the tests that train or validate on the real stores.",
    )
    parser.addoption(
        "--chi-val-workers", type=int, default=16, help="Worker count of the validation-store coverage test."
    )


@pytest.fixture(scope="session")
def chi_data_path(request) -> str:
    """The ``--chi-data-path`` directory; skips when it is not given."""
    path = request.config.getoption("--chi-data-path")
    if not path or not os.path.isdir(path):
        pytest.skip("needs --chi-data-path (the Zarr dataset root)")
    return path


@pytest.fixture(scope="session")
def chi_checkpoint(request) -> str:
    """The ``--chi-checkpoint`` path; skips when CUDA or the option is missing."""
    path = request.config.getoption("--chi-checkpoint")
    if not torch.cuda.is_available() or not path:
        pytest.skip("needs CUDA and --chi-checkpoint")
    return path


@pytest.fixture(autouse=True)
def _restore_trainer_state():
    """The active run config and the metric task caches are process-wide: every test restores what it found."""
    from chi.config import runconfig
    from chi.trainers.shared import features

    saved = (runconfig._ACTIVE_RUN_CONFIG, features._TASK_CACHE, features._EVAL_GROUP_CACHE)
    yield
    runconfig._ACTIVE_RUN_CONFIG, features._TASK_CACHE, features._EVAL_GROUP_CACHE = saved
    try:  # the fused image-list builder and head GEMM are process-wide hooks: back to the torch reference after every test
        from nvalchemi_models.models.chi.training import FusedHeadGemm, FusedImageLists
    except ImportError:
        return
    FusedImageLists.clear()
    FusedHeadGemm.clear()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@pytest.fixture
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def cpu_device():
    return "cpu"


def cuda_only(reason: str = "requires CUDA"):
    return pytest.mark.skipif(not torch.cuda.is_available(), reason=reason)


def _tiny_model_kwargs(**overrides):
    """Shared kwargs for building a small Chi network."""
    base = {
        # transformer shape
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "head_dim": 16,
        # soft is the project default of the recipe
        "attn_radial_gate_clamp_mode": "soft",
        # learnable envelope and the moment displacement embedding; CPU / fp64 run their torch references, no kernels
        "linear_bias_min_value": -23.0,
        "lattice_max_neighbors": 512,
        "envelope_cutoff_max": 6.0,
        "disp_rbf_count": 8,
        # chemistry
        "max_num_elements": 20,
        "learnable_cutoff_init": 5.0,
        "num_datasets_for_embedding": 1,
        # trainer-facing toggles
        "regress_forces": True,
        "regress_stress": False,
        "direct_forces": True,
        "dataset_list": ["test_ds"],
        "max_atoms_per_pack": 64,
        # runtime knobs
        "rms_norm_eps": 1e-6,
        "use_compile": False,
        "head_intermediate_scale": 2.0,
    }
    base.update(overrides)
    return base


def make_tiny_stacked_heads(
    *,
    energy_task: str = "energy",
    forces_task: str = "forces",
    dataset_keys: tuple[str, ...] = ("test_ds",),
):
    """A 1-slot stacked-EF head spec — the standard test fixture.

    Identity ``(mean=0, std=1)`` transforms per dataset, so it behaves like a
    plain direct-EF head numerically.
    """
    return {
        "ef_stack": {
            "kind": "stacked_direct_energy_force",
            "slots": [
                {
                    "energy_task": energy_task,
                    "forces_task": forces_task,
                    "energy_normalizer": {
                        "transform": "linear",
                        "default_dataset": dataset_keys[0],
                        "dataset_stats": {ds: {"mean": 0.0, "std": 1.0} for ds in dataset_keys},
                    },
                    "forces_normalizer": {
                        "transform": "linear",
                        "default_dataset": dataset_keys[0],
                        "dataset_stats": {ds: {"mean": 0.0, "std": 1.0} for ds in dataset_keys},
                    },
                }
            ],
        }
    }


def make_tiny_gradient_heads(
    *,
    with_stress: bool = False,
    energy_task: str = "energy",
    forces_task: str = "forces",
    stress_task: str = "stress",
    dataset_keys: tuple[str, ...] = ("test_ds",),
):
    """A 1-slot gradient-EFS head spec (autograd forces/stress).

    Energy keeps an identity normalizer (like ``make_tiny_stacked_heads``);
    forces/stress carry NO normalizer by design — the gradient head predicts
    them in physical units as derivatives of the denormalized energy.
    """
    slot: dict = {
        "energy_task": energy_task,
        "forces_task": forces_task,
        "energy_normalizer": {
            "transform": "linear",
            "default_dataset": dataset_keys[0],
            "dataset_stats": {ds: {"mean": 0.0, "std": 1.0} for ds in dataset_keys},
        },
    }
    kind = "stacked_gradient_energy_force"
    if with_stress:
        slot["stress_task"] = stress_task
        kind = "stacked_gradient_energy_force_stress"
    return {"grad_stack": {"kind": kind, "slots": [slot]}}


def make_tiny_train_model(heads: dict | None = None, **overrides):
    """:func:`make_tiny_atomistics` wrapped as the toolkit training model (``ChiTrainModel``: the network and its losses)."""
    from chi.trainers.toolkit.model import ChiTrainModel
    from chi.trainers.toolkit.model_build import split_model_config

    if heads is None:
        heads = make_tiny_stacked_heads()
    _, _, loss_specs = split_model_config(_tiny_model_kwargs(heads=heads, **overrides))
    return ChiTrainModel(make_tiny_atomistics(heads, **overrides), loss_specs)


def make_tiny_atomistics(heads: dict | None = None, **overrides):
    """A small randomly initialised Chi training network (``nvalchemi_models`` potential) with a given ``heads`` spec.

    Defaults to a 1-slot stacked-EF head over the synthetic ``test_ds``; pass an explicit ``heads`` dict for other kinds.
    """
    from nvalchemi_models.models.chi import ChiConfig
    from nvalchemi_models.models.chi.training import build_training_potential

    from chi.trainers.toolkit.model_build import runtime_options, split_model_config

    if heads is None:
        heads = make_tiny_stacked_heads()
    construction, rest, _ = split_model_config(_tiny_model_kwargs(heads=heads, **overrides))
    return build_training_potential(ChiConfig(**construction), runtime_options(rest), device=torch.device("cpu"))


def make_synthetic_atomicdata(
    natoms: int,
    *,
    seed: int = 0,
    pbc: bool = False,
    cell_size: float = 10.0,
    sid: str = "synthetic-0",
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
):
    """Build a single-sample toolkit ``AtomicData`` for tests.

    ``sid`` is kept for signature compatibility.
    """
    from nvalchemi.data import AtomicData

    del sid  # toolkit AtomicData has no sid field; kept for call compat
    g = torch.Generator(device="cpu").manual_seed(seed)
    pos = torch.rand((natoms, 3), generator=g, dtype=dtype) * cell_size
    atomic_numbers = torch.randint(1, 20, (natoms,), generator=g, dtype=torch.long)
    cell = torch.eye(3, dtype=dtype) * cell_size
    pbc_t = torch.tensor([pbc, pbc, pbc], dtype=torch.bool)

    data = AtomicData(
        positions=pos.to(device),
        atomic_numbers=atomic_numbers.to(device),
        cell=cell.unsqueeze(0).to(device),
        pbc=pbc_t.unsqueeze(0).to(device),
        charge=torch.zeros(1, 1, device=device),
        spin=torch.zeros(1, 1, device=device),
        energy=torch.zeros(1, 1, dtype=dtype, device=device),
        forces=torch.zeros((natoms, 3), dtype=dtype, device=device),
    )
    data.add_system_property("dataset_id", torch.zeros(1, 1, dtype=torch.long, device=device))
    return data


def pack_synthetic_samples(
    samples: list,
    *,
    max_atoms_per_pack: int = 16,
    fixed_num_packs: int | None = 2,
    max_num_samples: int | None = None,
    dataset_name: str = "test_ds",
):
    """Pack toolkit ``AtomicData`` samples into an ``ChiBatch`` via ``pack_batch``."""
    from nvalchemi.data import Batch

    from chi.data import pack_batch

    toolkit_batch = Batch.from_data_list(samples)
    return pack_batch(
        toolkit_batch,
        max_atoms_per_pack=max_atoms_per_pack,
        fixed_num_packs=fixed_num_packs,
        max_num_samples=max_num_samples,
        dataset_id_to_name={0: dataset_name},
    )


def make_synthetic_packed_batch(
    natoms_per_sample: tuple[int, ...] = (4, 6, 3),
    *,
    seed: int = 0,
    max_atoms_per_pack: int = 16,
    fixed_num_packs: int | None = 2,
    pbc: bool = False,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
):
    """Build a packed ``ChiBatch`` from synthetic toolkit samples."""
    samples = [
        make_synthetic_atomicdata(n, seed=seed + i, pbc=pbc, sid=f"synth-{i}", device=device, dtype=dtype)
        for i, n in enumerate(natoms_per_sample)
    ]
    return pack_synthetic_samples(
        samples,
        max_atoms_per_pack=max_atoms_per_pack,
        fixed_num_packs=fixed_num_packs,
    )
