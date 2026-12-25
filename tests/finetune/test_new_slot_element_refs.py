# SPDX-License-Identifier: Apache-2.0
"""``training.finetune.new_slot.element_refs`` in the ``{Z: value}`` form builds a network: the vector has the model's element count."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf


pytest.importorskip("nvalchemi_models.models.chi")

from chi.config.finetune import extend_run_config_for_finetune  # noqa: E402
from chi.config.runconfig import derive_heads_spec  # noqa: E402
from tests.finetune._tiny import tiny_config, tiny_network  # noqa: E402


N = 20  # tests.finetune._tiny's max_num_elements


def _cfg(refs, **model):
    base_group = {
        "name": "pbe",
        "datasets": ["ds_pbe"],
        "outputs": {
            "energy": {"task": "pbe_energy", "property": "energy", "level": "system",
                       "loss": {"kind": "per_atom_mae", "coefficient": 1.0}},
            "forces": {"task": "pbe_forces", "property": "forces", "level": "atom",
                       "loss": {"kind": "l2_norm", "coefficient": 1.0}},
        },
    }  # fmt: skip
    ns = {"name": "r2scan", "datasets": ["mp_a"], "periodic": True, "stats": {"mp_a": {"mean": 1.0, "std": 2.0}},
          "element_refs": {"mp_a": refs}}  # fmt: skip
    return OmegaConf.create({
        "data": {"dataset_order": ["ds_pbe"], "dataset_embedding_groups": {"ds_pbe": "pbe"}},
        "model": model,
        "supervision": {"groups": [base_group]},
        "training": {"finetune": {"enabled": True, "new_slot": ns}},
    })  # fmt: skip


def test_dict_refs_build_the_network():
    cfg = _cfg({"1": -1.0, "8": -2.0}, max_num_elements=N)
    assert extend_run_config_for_finetune(cfg)
    heads = derive_heads_spec(cfg.supervision, regress_stress=False, direct_forces=False)
    net = tiny_network(tiny_config(heads, list(cfg.data.dataset_order)))
    refs = next(t for k, t in net.state_dict().items() if k.endswith("refs_table"))
    assert refs.shape[-1] == N
    assert (
        refs[1, 1, 1].item() == -1.0 and refs[1, 1, 8].item() == -2.0
    )  # slot 1 (new), dataset mp_a (sorted id 0 = ds_pbe)


def test_dict_refs_default_to_the_model_packages_element_count():
    from nvalchemi_models.models.chi import ChiConfig

    cfg = _cfg({"1": -1.0}, regress_stress=False)  # a model block without max_num_elements
    extend_run_config_for_finetune(cfg)
    refs = cfg.supervision.groups[-1].outputs.energy.element_refs.refs.mp_a
    assert len(refs) == ChiConfig.model_fields["max_num_elements"].default


def test_dict_refs_outside_the_element_table_are_refused():
    with pytest.raises(ValueError, match="outside the model's element table"):
        extend_run_config_for_finetune(_cfg({str(N): 1.0}, max_num_elements=N))
