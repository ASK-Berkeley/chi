# SPDX-License-Identifier: Apache-2.0
"""A root written by ``slot_root_files`` builds its model from the release file's dataset maps alone (CPU, the tiny synthetic
release of ``test_release_slot``): the training root it inherits names datasets this release does not have, and those entries
must not reach the model. A dataset map naming a dataset outside the order fails at ``make_model_config`` with an error that
names the map, and the file generation when the order holds a renamed dataset's older name."""

from __future__ import annotations

import shutil

import pytest
from hydra import compose, initialize_config_dir

from tests.config import CONFIG_DIR, resolve_root


pytest.importorskip("nvalchemi")

from chi.config.runconfig import make_model_config  # noqa: E402
from chi.export.release_slot import cut_slot, slot_root_files  # noqa: E402
from chi.trainers.toolkit.model_build import build_train_model  # noqa: E402
from tests.export.test_release_slot import DATASETS, release  # noqa: E402, F401  (the module fixture)


def _compose(release, tmp_path, preset):  # noqa: F811
    configs = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, configs)
    state, _, info = cut_slot(release, preset)
    for rel, text in slot_root_files(
        state, info, "local_x", base_checkpoint=str(tmp_path / "base.safetensors")
    ).items():
        (configs / rel).write_text(text)
    with initialize_config_dir(config_dir=configs.as_posix(), version_base=None):
        return compose(config_name="local_x", overrides=["cluster.data_path_full=/data", "cluster.run_dir=/tmp"]), info


@pytest.mark.parametrize("preset", ("pbe", "omol"))
def test_a_generated_root_builds_from_the_release_maps_alone(release, tmp_path, preset):  # noqa: F811
    parent = resolve_root(
        "commonchem_gradft"
    )  # the training root of both classes (the high-precision root inherits it)
    # the training root names datasets the tiny release does not have (else this test would not exercise the reset)
    assert set(parent.model.head_group_datasets) - set(DATASETS)
    assert set(parent.data.dataset_embedding_groups) - set(DATASETS)
    cfg, info = _compose(release, tmp_path, preset)
    assert dict(cfg.model.head_group_datasets or {}) == {
        d: list(v) for d, v in (info.get("head_group_datasets") or {}).items()
    }
    assert set(cfg.data.dataset_embedding_groups or {}) <= set(DATASETS)
    make_model_config(cfg)
    build_train_model(cfg, device="cpu")


def test_a_map_naming_a_dataset_outside_the_order_is_refused_by_name(release, tmp_path):  # noqa: F811
    cfg, _ = _compose(release, tmp_path, "pbe")
    cfg.model.head_group_datasets = {"ds_gone": [0]}
    with pytest.raises(ValueError, match=r"head_group_datasets.*'ds_gone'.*not in data.dataset_order"):
        make_model_config(cfg)


def test_an_older_file_generation_is_named(release, tmp_path):  # noqa: F811
    """A release file whose order holds ``omol_relax_v7`` (the name before the rename) against configs naming ``omol_relax``."""
    cfg, _ = _compose(release, tmp_path, "pbe")
    cfg.data.dataset_order = [*cfg.data.dataset_order, "omol_relax_v7"]
    cfg.model.head_group_datasets = {**(cfg.model.head_group_datasets or {}), "omol_relax": [0, 1]}
    with pytest.raises(
        ValueError, match=r"'omol_relax_v7', the name a release file of an older generation uses for 'omol_relax'"
    ):
        make_model_config(cfg)
