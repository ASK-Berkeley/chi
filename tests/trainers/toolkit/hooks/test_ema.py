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

"""Unit tests of the EMA: the shadow update, the per-role shadow dtype under prefixed names, slot remapping, and the
validation wrapper that swaps the averaged weights in and out."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("nvalchemi")

from nvalchemi.training._stages import TrainingStage  # noqa: E402

from chi.config.precision import BF16_BACKBONE_FP32_RESIDUAL, FP32  # noqa: E402
from chi.trainers.shared.ema import LocalShardEMA, remap_shadow_slots  # noqa: E402
from chi.trainers.toolkit.hooks.ema_hook import (  # noqa: E402
    EMAUpdateHook,
    LocalShardEMAHook,
    wrap_validation_fn_with_ema,
)


def _network() -> torch.nn.Module:
    net = torch.nn.Module()
    net.model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.q_proj = torch.nn.Linear(2, 2, bias=False)  # a bf16-storage GEMM weight
    layer.post_attention_layernorm = torch.nn.Linear(2, 1, bias=False)  # a post-norm role: stays fp32
    net.model.layers = torch.nn.ModuleList([layer])
    net.model.embed_tokens = torch.nn.Embedding(3, 2)
    return net


def _train_model() -> torch.nn.Module:
    """The ChiTrainModel shape: the network as ``.potential`` plus loss coefficients beside it."""
    tm = torch.nn.Module()
    tm.potential = _network()
    tm.group_losses = torch.nn.ParameterDict({"coef": torch.nn.Parameter(torch.ones(1))})
    return tm


def _ctx(model):
    return SimpleNamespace(models={"main": model}, loss=None)


# -- LocalShardEMA -----------------------------------------------------------------------------------------------


def test_ema_rejects_bad_decay():
    with pytest.raises(ValueError):
        LocalShardEMA([torch.nn.Parameter(torch.zeros(1))], 1.0)


def test_ema_update_follows_the_decay_rule():
    p = torch.nn.Parameter(torch.zeros(3))
    ema = LocalShardEMA([p], 0.9)
    with torch.no_grad():
        p.fill_(1.0)
    ema.update()
    assert ema.shadow[0].tolist() == pytest.approx([0.1] * 3)
    assert ema.num_updates == 1


def test_ema_reads_bf16_storage_roles_through_bf16():
    p = torch.nn.Parameter(torch.tensor([1.0 + 2**-10]))  # not representable in bf16
    ema = LocalShardEMA([p], 0.5, input_dtypes=[torch.bfloat16])
    assert ema.shadow[0].dtype == torch.float32
    assert float(ema.shadow[0]) == float(p.detach().to(torch.bfloat16).float())
    with torch.no_grad():
        p.fill_(2.0 + 2**-9)
    ema.update()
    expected = 0.5 * float(torch.tensor(1.0 + 2**-10).bfloat16()) + 0.5 * float(torch.tensor(2.0 + 2**-9).bfloat16())
    assert float(ema.shadow[0]) == pytest.approx(expected)


def test_ema_swap_in_out_and_idempotence():
    p = torch.nn.Parameter(torch.zeros(2))
    ema = LocalShardEMA([p], 0.5)
    with torch.no_grad():
        p.fill_(4.0)
    ema.update()  # shadow = 2
    ema.swap_in()
    ema.swap_in()  # second call must not overwrite the backup with the averaged values
    assert p.tolist() == [2.0, 2.0]
    ema.swap_out()
    assert p.tolist() == [4.0, 4.0]
    ema.swap_out()  # no-op
    with ema.average_parameters():
        assert p.tolist() == [2.0, 2.0]
    assert p.tolist() == [4.0, 4.0]


def test_ema_state_roundtrip_and_reset_from_current():
    p = torch.nn.Parameter(torch.zeros(2))
    ema = LocalShardEMA([p], 0.5)
    with torch.no_grad():
        p.fill_(4.0)
    ema.update()
    other = LocalShardEMA([p], 0.5)
    other.load_state_dict(ema.state_dict())
    assert other.shadow[0].tolist() == [2.0, 2.0] and other.num_updates == 1
    other.reset_from_current()
    assert other.shadow[0].tolist() == [4.0, 4.0] and other.num_updates == 0
    with pytest.raises(RuntimeError, match="parameter count"):
        other.load_state_dict({"shadow": []})


# -- remap_shadow_slots ------------------------------------------------------------------------------------------


def test_remap_shadow_slots_reslots_prefixed_head_tensors():
    old = torch.arange(6.0).reshape(3, 2)  # three old slots
    new_param = torch.zeros(2, 2)  # two new slots inheriting old slots 2 and 0
    other = torch.ones(4)
    out = remap_shadow_slots(
        [old, other],
        [new_param, torch.zeros(4)],
        ["potential.heads.energy.weight", "potential.model.norm.weight"],
        [2, 0],
    )
    assert out[0].tolist() == [[4.0, 5.0], [0.0, 1.0]]
    assert out[1] is other


def test_remap_shadow_slots_refuses_a_shape_change_off_the_heads():
    with pytest.raises(RuntimeError, match="not a head-slot remap"):
        remap_shadow_slots([torch.zeros(3, 2)], [torch.zeros(2, 2)], ["potential.model.norm.weight"], [0, 1])


def test_remap_shadow_slots_validates_inputs():
    with pytest.raises(ValueError):
        remap_shadow_slots([torch.zeros(1)], [], [], [0])
    with pytest.raises(ValueError):
        remap_shadow_slots([torch.zeros(1)], [torch.zeros(1)], ["a"], [-1])


# -- the hook ----------------------------------------------------------------------------------------------------


def test_hook_shadow_dtype_per_role_uses_unprefixed_names():
    model = _train_model()
    with torch.no_grad():
        model.potential.model.layers[0].self_attn.q_proj.weight.fill_(1.0 + 2**-10)
        model.potential.model.layers[0].post_attention_layernorm.weight.fill_(1.0 + 2**-10)
    hook = LocalShardEMAHook(decay=0.9, precision_policy=BF16_BACKBONE_FP32_RESIDUAL)
    hook(_ctx(model), TrainingStage.SETUP)
    ema = hook.ema
    dtypes = dict(zip([n for n, _ in model.potential.named_parameters()], ema.input_dtypes))
    assert dtypes["model.layers.0.self_attn.q_proj.weight"] == torch.bfloat16
    assert dtypes["model.layers.0.post_attention_layernorm.weight"] is None
    assert dtypes["model.embed_tokens.weight"] is None
    by_name = dict(zip(dtypes, ema.shadow))
    assert float(by_name["model.layers.0.self_attn.q_proj.weight"][0, 0]) == 1.0  # RNE16 read
    assert float(by_name["model.layers.0.post_attention_layernorm.weight"][0, 0]) == pytest.approx(1.0 + 2**-10)


def test_hook_tracks_the_network_only_and_also_accepts_a_prefix_free_model():
    model = _train_model()
    hook = LocalShardEMAHook(decay=0.9, precision_policy=FP32)
    hook(_ctx(model), TrainingStage.SETUP)
    assert len(hook.shadow) == len(list(model.potential.parameters()))  # no group_losses entry
    assert all(dt is None for dt in hook.ema.input_dtypes)
    bare = LocalShardEMAHook(decay=0.9, precision_policy=FP32)
    bare(_ctx(_network()), TrainingStage.SETUP)
    assert len(bare.shadow) == len(hook.shadow)


def test_hook_skips_frozen_parameters():
    model = _train_model()
    model.potential.model.embed_tokens.weight.requires_grad_(False)
    hook = LocalShardEMAHook(decay=0.9, precision_policy=FP32)
    hook(_ctx(model), TrainingStage.SETUP)
    assert len(hook.shadow) == len(list(model.potential.parameters())) - 1


def test_update_hook_runs_once_per_optimizer_step_and_ignores_vetoed_microbatches():
    model = _train_model()
    hook = LocalShardEMAHook(decay=0.9, precision_policy=FP32)
    ctx = _ctx(model)
    update = EMAUpdateHook(hook)
    assert update(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)[0] is True  # before SETUP: no shadow, no-op
    hook(ctx, TrainingStage.SETUP)
    update(ctx, TrainingStage.DO_OPTIMIZER_STEP, True)
    update(ctx, TrainingStage.DO_BACKWARD, False)
    assert hook.num_updates == 0
    update(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)
    assert hook.num_updates == 1
    assert hook.update_hook.priority == 50 and hook.update_hook.owner is hook


def test_validation_wrapper_swaps_weights_in_then_after_validation_swaps_them_out():
    model = _train_model()
    hook = LocalShardEMAHook(decay=0.5, precision_policy=FP32)
    ctx = _ctx(model)
    hook(ctx, TrainingStage.SETUP)
    weight = model.potential.model.embed_tokens.weight
    live = weight.detach().clone()
    with torch.no_grad():
        weight.add_(4.0)
    hook.ema.update()  # shadow = 0.5 * old + 0.5 * new = old + 2
    trained = weight.detach().clone()
    seen = []

    def validation_fn(*args, **kwargs):
        seen.append(weight.detach().clone())
        return "result"

    wrapped = wrap_validation_fn_with_ema(validation_fn, hook)
    assert wrapped(1, key=2) == "result"
    wrapped()  # per batch: idempotent swap-in
    assert torch.allclose(seen[0], live + 2.0) and torch.allclose(seen[1], live + 2.0)
    hook(ctx, TrainingStage.AFTER_VALIDATION)
    assert torch.equal(weight.detach(), trained)


def test_after_validation_without_shadow_is_a_noop():
    hook = LocalShardEMAHook(decay=0.9, precision_policy=FP32)
    hook(_ctx(_train_model()), TrainingStage.AFTER_VALIDATION)
    hook.enter_eval()
    assert hook.num_updates == 0 and hook.shadow == []
    assert hook._runs_on_stage(TrainingStage.SETUP) and not hook._runs_on_stage(TrainingStage.AFTER_BATCH)
