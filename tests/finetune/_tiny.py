# SPDX-License-Identifier: Apache-2.0
"""Tiny Chi training networks and synthetic packed batches for the fine-tune / distillation unit tests (CPU, torch path)."""

from __future__ import annotations

import torch
from nvalchemi_models.models.chi import ChiConfig
from nvalchemi_models.models.chi.training import ChiBatch, ChiRuntimeOptions, build_training_potential

from chi.trainers.toolkit.model import ChiTrainModel


def slot(tag: str, ds: str, mean: float = 0.0, std: float = 1.0) -> dict:
    """One gradient energy / force slot of task prefix ``tag`` owning dataset ``ds``."""
    return {
        "energy_task": f"{tag}_energy",
        "forces_task": f"{tag}_forces",
        "datasets": [ds],
        "energy_normalizer": {"transform": "linear", "default_dataset": ds, "dataset_stats": {ds: {"mean": mean, "std": std}}},
    }  # fmt: skip


def gradient_heads(slots: list[dict]) -> dict:
    return {"grad_stack": {"kind": "stacked_gradient_energy_force", "slots": slots}}


def tiny_config(heads: dict, datasets: list[str], **overrides) -> ChiConfig:
    fields = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "head_dim": 16,
        "envelope_cutoff_max": 6.0,
        "disp_rbf_count": 8,
        "max_num_elements": 20,
        "learnable_cutoff_init": 5.0,
        "dataset_list": list(datasets),
        "heads": heads,
    }
    fields.update(overrides)
    return ChiConfig(**fields)


def tiny_runtime(**overrides) -> ChiRuntimeOptions:
    fields = {"direct_forces": False, "use_compile": False, "lattice_max_neighbors": 512, "max_atoms_per_pack": 64}
    fields.update(overrides)
    return ChiRuntimeOptions(**fields)


def tiny_network(config: ChiConfig, *, seed: int = 0, device: str = "cpu", **runtime):
    torch.manual_seed(seed)
    return build_training_potential(config, tiny_runtime(**runtime), device=device)


def tiny_train_model(config: ChiConfig, *, seed: int = 0, device: str = "cpu", **runtime) -> ChiTrainModel:
    return ChiTrainModel(tiny_network(config, seed=seed, device=device, **runtime)).to(device)


def synthetic_batch(
    dataset_id: int,
    dataset_name: str,
    *,
    sizes: tuple[int, ...] = (4, 5),
    seed: int = 1,
    device: str = "cpu",
    targets: dict | None = None,
) -> ChiBatch:
    """One pack of non-periodic samples of ``sizes`` atoms (elements 1..8, a 9 A box), all of one dataset."""
    g = torch.Generator().manual_seed(seed)
    n_pack = 16
    s = len(sizes)
    zs = torch.zeros(1, n_pack, dtype=torch.long)
    pos = torch.zeros(1, n_pack, 3)
    mask = torch.zeros(1, n_pack, dtype=torch.bool)
    sid = torch.full((1, n_pack), -1, dtype=torch.long)
    off = 0
    for i, n in enumerate(sizes):
        zs[0, off : off + n] = torch.randint(1, 9, (n,), generator=g)
        pos[0, off : off + n] = torch.rand(n, 3, generator=g) * 9.0
        mask[0, off : off + n] = True
        sid[0, off : off + n] = i
        off += n
    fields = {
        "atomic_numbers": zs,
        "pos": pos,
        "atom_mask": mask,
        "sample_id": sid,
        "fixed": torch.zeros(1, n_pack, dtype=torch.long),
        "batch": torch.zeros(1, n_pack, dtype=torch.long),
        "natoms": torch.tensor(sizes),
        "sample_mask": torch.ones(s, dtype=torch.bool),
        "cell": torch.eye(3).repeat(s, 1, 1),
        "pbc": torch.zeros(s, 3, dtype=torch.bool),
        "charge": torch.zeros(s),
        "spin": torch.ones(s),
        "dataset_id": torch.full((s,), dataset_id, dtype=torch.long),
    }
    fields = {k: v.to(device) for k, v in fields.items()}
    return ChiBatch(
        **fields,
        targets={k: v.to(device) for k, v in (targets or {}).items()},
        num_packs=1,
        num_samples=s,
        meta={"dataset_name": [dataset_name] * s},
    )
