# SPDX-License-Identifier: Apache-2.0
"""``configs/chi/recipe/lora_r2scan_matpes.yaml`` composes on the 1-slot root ``scripts/cut_release_slot.py`` writes (CPU, the tiny
synthetic release of ``test_release_slot``): the recipe's LoRA, new slot, schedule and data replace the generated root's, the run
config passes the toolkit trainer's checks and grows the new slot."""

from __future__ import annotations

import shutil

import pytest
from hydra import compose, initialize_config_dir

from tests.config import CONFIG_DIR


pytest.importorskip("nvalchemi")

from chi.config.finetune import extend_run_config_for_finetune  # noqa: E402
from chi.config.runconfig import high_precision_line, run_routes, validate_trainer_knobs  # noqa: E402
from chi.export.release_slot import cut_slot, slot_root_files  # noqa: E402
from tests.export.test_release_slot import release  # noqa: E402, F401  (the module fixture)


def test_the_recipe_composes_on_a_generated_root(release, tmp_path):  # noqa: F811
    configs = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, configs)
    state, _, info = cut_slot(release, "pbe")
    for rel, text in slot_root_files(
        state, info, "local_r2", base_checkpoint=str(tmp_path / "base.safetensors")
    ).items():
        (configs / rel).write_text(text)
    with initialize_config_dir(config_dir=configs.as_posix(), version_base=None):
        bare = compose(config_name="local_r2", overrides=["cluster.data_path_full=/data"])
        cfg = compose(config_name="local_r2", overrides=["+recipe=lora_r2scan_matpes", "cluster.data_path_full=/data"])
    # the root: the default class (its bf16 route also needs the fused list layout, which the tiny release is outside of)
    assert not high_precision_line(bare.model) and bare.model.kernel_precision != "six_term"
    ft = cfg.training.finetune
    assert (ft.lora.rank, ft.lora.alpha, ft.lora.per_target, ft.head_lr_mult) == (16, 32.0, None, 5.0)
    assert len(ft.lora.targets) == 7 and ft.new_slot.into is None and ft.new_slot.init_from == "pbe"
    assert ft.new_slot.stress_cfg.coefficient == 1.0 and len(ft.new_slot.element_refs.matpes_r2scan) == 86
    assert cfg.training.schedule.train_iters == 5000 and cfg.training.optimizer.lr_decay_iters == 5000
    assert cfg.data.catalog.matpes_r2scan.splits.train.src == "/data/MatPES/matpes_train_r2scan_2025_2"
    assert [e.dataset for e in cfg.data.train.sampling.entries] == ["matpes_r2scan"]
    assert cfg.model.hidden_size == info["architecture"]["hidden_size"]  # the generated root's dimensions stay
    # the generated LoRA root trains in the default class; the recipe sets the high-precision class the shipped heads were made in
    assert run_routes(cfg)["bf16_backbone"] is False and cfg.model.linear_gemm_impl == "bf16w"
    assert cfg.model.kernel_precision == "six_term"
    assert (cfg.training.precision.policy, cfg.training.precision.tf32) == ("fp32", False)
    validate_trainer_knobs(cfg, "toolkit")
    # the tiny release has a 20-element table: the recipe's 86-element references would (rightly) be refused there
    cfg.training.finetune.new_slot.element_refs = {"matpes_r2scan": {1: -2.5, 8: -8.5}}
    assert extend_run_config_for_finetune(cfg)
    assert (
        cfg.data.dataset_order[-1] == "matpes_r2scan"
        and cfg.data.dataset_embedding_groups.matpes_r2scan == "r2scan_vasp"
    )
    (group,) = [g for g in cfg.supervision.groups if g.name == "r2scan"]
    assert group.outputs.energy.loss.coefficient == 4.0 and group.outputs.stress.loss.coefficient == 1.0
    assert len(group.outputs.energy.element_refs.refs.matpes_r2scan) == cfg.model.get("max_num_elements", 110)
