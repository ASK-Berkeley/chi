# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose helpers for the config tests: the release roots under ``configs/chi`` and the CI-size fixture roots under
``tests/fixtures/configs`` (``tiny``), whose ``commonchem`` parent is found through ``hydra.searchpath``.

Composition only resolves YAML (no dataset, no GPU), exactly as the trainers' ``-c`` does.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from chi.config.runconfig import build_resolved_config
from chi.distill.student_root import STUDENT_CONFIG


REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / "configs" / "chi"
FIXTURE_DIR = REPO / "tests" / "fixtures" / "configs"


def generated_roots() -> list[str]:
    """Roots whose ``defaults`` name the generated student config, directly or through another such root (entries are strings or one-key dicts)."""
    defaults = {
        p.stem: [
            e if isinstance(e, str) else next(iter(e)) for e in yaml.safe_load(p.read_text()).get("defaults") or []
        ]
        for p in CONFIG_DIR.glob("*.yaml")
    }
    found: set[str] = set()
    while True:
        new = {
            r for r, names in defaults.items() if r not in found and (STUDENT_CONFIG in names or found & set(names))
        }
        if not new:
            return sorted(found)
        found |= new


def compose_root(root: str, overrides: list[str] | None = None) -> DictConfig:
    """Compose ``configs/chi/<root>.yaml`` (unresolved)."""
    with initialize_config_dir(config_dir=CONFIG_DIR.as_posix(), version_base=None):
        return compose(config_name=root, overrides=list(overrides or []))


def compose_fixture(root: str, overrides: list[str] | None = None) -> DictConfig:
    """Compose ``tests/fixtures/configs/<root>.yaml`` with ``configs/chi`` on the search path (unresolved)."""
    with initialize_config_dir(config_dir=FIXTURE_DIR.as_posix(), version_base=None):
        return compose(
            config_name=root,
            overrides=[f"hydra.searchpath=[file://{CONFIG_DIR.as_posix()}]", *(overrides or [])],
        )


def resolve_root(root: str, overrides: list[str] | None = None, *, world_size: int = 1) -> DictConfig:
    """``build_resolved_config`` of a release root."""
    return build_resolved_config(compose_root(root, overrides), world_size=world_size)


def resolve_tiny(overrides: list[str] | None = None, *, world_size: int = 1) -> DictConfig:
    """``build_resolved_config`` of the CI-size ``tiny`` fixture root."""
    return resolve_fixture("tiny", overrides, world_size=world_size)


def resolve_fixture(root: str, overrides: list[str] | None = None, *, world_size: int = 1) -> DictConfig:
    """``build_resolved_config`` of a fixture root under ``tests/fixtures/configs`` (``tiny``, ``tiny_h24``)."""
    return build_resolved_config(compose_fixture(root, overrides), world_size=world_size)


def plain(cfg: DictConfig) -> dict[str, Any]:
    """The resolved config as a plain dict, without the environment-stamped ``job.timestamp_id``."""
    out = OmegaConf.to_container(cfg, resolve=True)
    out.get("job", {}).pop("timestamp_id", None)
    return out


def flatten(tree: Any, prefix: str = "") -> dict[str, Any]:
    """Dotted-path leaves of a plain config (lists are leaves; an empty mapping is a leaf of its own)."""
    if not isinstance(tree, dict):
        return {prefix: tree}
    if not tree and prefix:
        return {prefix: {}}
    out: dict[str, Any] = {}
    for key, value in tree.items():
        out.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    return out


def config_delta(a: dict[str, Any], b: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """``{dotted path: (a value, b value)}`` for every leaf that differs (``<absent>`` on the side that lacks it).
    Types count: ``1`` and ``1.0`` differ, because a YAML int / float change is a config change."""
    fa, fb = flatten(a), flatten(b)
    missing = "<absent>"
    return {
        key: (fa.get(key, missing), fb.get(key, missing))
        for key in sorted(set(fa) | set(fb))
        if key not in fa or key not in fb or fa[key] != fb[key] or type(fa[key]) is not type(fb[key])
    }


def allowed(path: str, allow: set[str] | frozenset[str]) -> bool:
    """``path`` is in ``allow`` or under an allowed prefix."""
    return any(path == a or path.startswith(a + ".") for a in allow)
