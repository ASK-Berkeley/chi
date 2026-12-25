# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hydra compose tests for the Megatron trainer's config tree.

Hydra is a pure config composer here (no ``@hydra.main``): each root under
``configs/chi/`` selects one option per group. These compose the default root
(``commonchem``), and its smokes the way
``chi.trainers.mcore.pretrain.main`` does via ``-c``, plus the CI-size fixture root ``tiny``.
Composition only resolves YAML (no dataset, no GPU).
"""

from __future__ import annotations

import pytest
from omegaconf import DictConfig

from chi.config.runconfig import (
    build_resolved_config,
    clear_active_run_config,
    derive_heads_spec,
    derive_task_metadata,
    resolve_routes,
)
from tests.config import compose_root, resolve_root, resolve_tiny


# The default mixture (configs/chi/data/mixture/direct_pretrain.yaml): 33 datasets define the sorted dataset_id namespace.
V3_DATASETS = {
    "oc20_id", "oc20_md", "oc20_multi_adsorbate", "oc20_rattled", "oc20_slabs", "oc20_val_ood", "oc22_pbe",
    "oc22_val_ood_pbe", "oc25", "odac", "omat_aimd_pbe", "omat_rattled_pbe", "omc", "omol_biomolecules",
    "omol_community", "omol_elytes", "omol_main_group", "omol_metal_complexes", "omol_reactivity", "omol_relax",
    "omol_val", "omol_val_electrolytes_ood", "omol_val_id", "omol_val_metal_ligand_ood", "omol_val_uhs_ood",
    "opoly26_train_charged", "opoly26_train_charged2", "opoly26_train_fragmented", "opoly26_train_reactivity",
    "opoly26_train_unfragmented", "opoly26_val", "salex25_extra_pbe", "salex25_pbe",
}  # fmt: skip


@pytest.fixture(autouse=True)
def _clear_active_run_config():
    # Clear before AND after each test so a leak from a prior test can't satisfy a
    # ``get_active_run_config()`` call this test expects to fail.
    clear_active_run_config()
    yield
    clear_active_run_config()


def test_root_composes_to_expected_shape():
    """The default root composes to a 3-slot (per level of theory) EFS stack over its 33 datasets, every dataset in
    exactly one slot."""
    resolved = resolve_root("commonchem")
    assert isinstance(resolved, DictConfig)
    assert set(resolved.data.dataset_order) == V3_DATASETS
    by_name = {g.name: list(g.datasets) for g in resolved.supervision.groups}
    assert list(by_name) == ["omega_b97m_v", "pbe", "rpbe"]
    for group in resolved.supervision.groups:
        assert set(group.outputs.keys()) == {"energy", "forces", "stress"}
    covered = [ds for datasets in by_name.values() for ds in datasets]
    assert set(covered) == V3_DATASETS
    assert len(covered) == len(V3_DATASETS)  # each dataset in one slot
    assert "omol_relax" in by_name["omega_b97m_v"] and "oc25" in by_name["rpbe"] and "omc" in by_name["pbe"]


def test_packing_and_batch_dims_derive_from_max_atoms_per_rank():
    """fixed_num_packs / max_samples_per_batch / micro_batch_size derive from the
    single packing knob (max_atoms_per_rank); explicit values override."""
    resolved = resolve_root("commonchem")
    pk = resolved.data.packing
    assert pk.fixed_num_packs == pk.max_atoms_per_rank // pk.max_atoms_per_pack + 1 == 58
    assert pk.max_samples_per_batch == pk.max_atoms_per_rank // max(1, pk.min_atoms)
    assert resolved.training.batch.micro_batch_size == pk.fixed_num_packs

    # Raising max_atoms_per_rank re-derives the pack count (and micro_batch_size).
    bigger = resolve_root("commonchem", ["data.packing.max_atoms_per_rank=7000"])
    assert bigger.data.packing.fixed_num_packs == 7000 // 350 + 1  # 21
    assert bigger.training.batch.micro_batch_size == 21

    # An explicit fixed_num_packs overrides the derivation (cut packing-overflow drops).
    pinned = resolve_root("commonchem", ["data.packing.fixed_num_packs=32"])
    assert pinned.data.packing.fixed_num_packs == 32
    assert pinned.training.batch.micro_batch_size == 32


def test_max_samples_per_batch_clamped_to_at_least_one():
    """A min_atoms at/above the per-rank budget must not derive a 0 sample cap
    (the sampler rejects non-positive caps); it clamps to >= 1."""
    resolved = resolve_root("commonchem", ["data.packing.min_atoms=99999"])
    assert resolved.data.packing.max_samples_per_batch == 1


def test_job_stamps_timestamp():
    """build_resolved_config fills job.timestamp_id (no separate output_dir)."""
    resolved = resolve_root("commonchem")
    assert resolved.job.timestamp_id != ""
    # there is no output_dir: cluster.run_dir is the single source of truth.
    assert "output_dir" not in resolved.job


def test_root_inline_shape():
    resolved = resolve_root("commonchem")
    assert resolved.job.run_name == "commonchem"
    m = resolved.model
    assert (m.hidden_size, m.intermediate_size, m.num_hidden_layers) == (2048, 8192, 20)
    assert (m.num_attention_heads, m.head_dim) == (24, 128)
    assert "num_key_value_heads" not in m  # no grouped-query attention
    assert list(m.head_group_sizes) == [12, 12] and list(m.head_cutoff_caps) == [6.0, 30.0]
    assert "lattice_images" not in m and "use_pw_rope" not in m  # the list is the only path
    # training/default extended by the root; inherited fields survive.
    assert resolved.training.optimizer.name == "adam"
    assert resolved.training.batch.micro_batch_size == 58
    assert resolved.training.precision.policy == "fp32" and resolve_routes(resolved.model)["bf16_backbone"] is True


def test_tiny_fixture_root_composes():
    """The CI-size fixture keeps the default data / supervision and shrinks only the model."""
    resolved = resolve_tiny()
    assert resolved.job.run_name == "tiny"
    assert (resolved.model.hidden_size, resolved.model.num_hidden_layers) == (128, 2)
    assert (
        list(resolved.model.head_group_sizes) == [2, 2]
        and resolve_routes(resolved.model)["fused_list_attention"] == "off"
    )
    assert set(resolved.data.dataset_order) == V3_DATASETS
    assert resolved.data.packing.fixed_num_packs == 3


def test_cli_override_changes_field():
    """Hydra command-line overrides survive into the resolved config."""
    resolved = resolve_root("commonchem", ["job.seed=99", "++training.schedule.log_interval=7"])
    assert resolved.job.seed == 99
    assert resolved.training.schedule.log_interval == 7


def test_micro_batch_size_follows_fixed_num_packs():
    """micro_batch_size mirrors fixed_num_packs (one pack == one sample): overriding
    fixed_num_packs moves both, and an explicit disagreeing micro_batch_size is
    rejected (P is owned by the packing layer)."""
    resolved = resolve_root("commonchem", ["data.packing.fixed_num_packs=3"])
    assert resolved.data.packing.fixed_num_packs == 3
    assert resolved.training.batch.micro_batch_size == 3

    with pytest.raises(ValueError, match="micro_batch_size"):
        build_resolved_config(compose_root("commonchem", ["++training.batch.micro_batch_size=3"]))


@pytest.mark.parametrize(
    "root",
    [
        "commonchem",
        "commonchem_gradft",
        "commonchem_gradft_high_precision",
    ],
)
def test_shipped_supervision_derives_cleanly(root):
    """Each shipped root's supervision passes derive_heads_spec /
    derive_task_metadata — i.e. none of the supervision invariants (checked
    in the derivation funcs) trip on a config we actually ship."""
    resolved = resolve_root(root)
    m = resolved.model
    assert derive_heads_spec(resolved.supervision, regress_stress=m.regress_stress, direct_forces=m.direct_forces)
    assert derive_task_metadata(resolved.supervision)


def test_derived_slots_carry_group_datasets():
    """Each emitted slot carries its group's ``datasets`` verbatim, so target
    routing keys off explicit membership rather than normalizer coverage."""
    resolved = resolve_root("commonchem")
    heads = derive_heads_spec(resolved.supervision, regress_stress=resolved.model.regress_stress)
    (stack,) = heads.values()
    assert stack["kind"] == "stacked_direct_energy_force_stress"
    groups = list(resolved.supervision.groups)
    assert len(stack["slots"]) == len(groups)
    for slot, group in zip(stack["slots"], groups):
        assert slot["datasets"] == list(group.datasets)


def test_build_resolved_config_preserves_struct_mode_for_unrelated_writes():
    """Typos like ``r.training.precison.policy = X`` must still raise.

    ``open_dict`` is scoped to the job-stamp writes only; struct mode stays on
    everywhere else.
    """
    from omegaconf.errors import ConfigAttributeError

    resolved = resolve_root("commonchem")
    with pytest.raises(ConfigAttributeError):
        resolved.training.precision.this_is_a_typo = "fp42"
