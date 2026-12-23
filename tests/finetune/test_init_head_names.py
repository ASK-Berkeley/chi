# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""init_from_checkpoint: an export's head-stack prefix is renamed to the model's when it is the one unmatched, equal-suffix pair."""

from __future__ import annotations

from chi.finetune.init import align_head_names


def _keys(head: str) -> list[str]:
    return [f"heads.{head}.head.gate_W", f"heads.{head}.head.up_W", f"heads.{head}.head.down_W", "model.embed.weight"]


def test_the_gradient_twin_export_head_is_renamed_to_the_gradient_run_head():
    state = {k: i for i, k in enumerate(_keys("efs_stack"))}
    out, renamed = align_head_names(state, _keys("grad_efs_stack"))
    assert renamed == {"efs_stack": "grad_efs_stack"}
    assert set(out) == set(_keys("grad_efs_stack"))
    assert out["heads.grad_efs_stack.head.up_W"] == state["heads.efs_stack.head.up_W"]


def test_matching_names_and_non_head_keys_are_untouched():
    state = dict.fromkeys(_keys("efs_stack"), 1)
    out, renamed = align_head_names(state, _keys("efs_stack"))
    assert renamed == {} and out == state


def test_differing_suffixes_are_not_guessed():
    state = dict.fromkeys(_keys("efs_stack"), 1)
    other = [k for k in _keys("grad_efs_stack") if not k.endswith("up_W")]
    out, renamed = align_head_names(state, other)
    assert renamed == {} and set(out) == set(state)


def test_two_candidate_targets_are_ambiguous_and_left_alone():
    state = dict.fromkeys(_keys("efs_stack"), 1)
    out, renamed = align_head_names(state, _keys("a") + _keys("b"))
    assert renamed == {} and set(out) == set(state)
