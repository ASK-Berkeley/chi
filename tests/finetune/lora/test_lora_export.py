# SPDX-License-Identifier: Apache-2.0
"""``chi.export.finetune_variant``: a LoRA fine-tune's adapter-only checkpoint -> the native checkpoint serving it as a variant preset.

The chain on a tiny base (CPU, torch path): train a few steps with LoRA + a new slot, save through the trainer's hook, resume (the
continuation equals the uninterrupted run), export, then the exported file serves the variant preset as the train network with LoRA
and the base preset as the base checkpoint."""

from __future__ import annotations

import shutil

import pytest
import torch


pytest.importorskip("nvalchemi")

from nvalchemi_models.models.chi import ChiModel  # noqa: E402
from nvalchemi_models.models.chi.training import LoRAConfig, lora_state_dict  # noqa: E402

from chi.export.finetune_variant import (  # noqa: E402
    ExportWeightsError,
    export_finetune_variant,
    export_lora_merged,
    plain_network_state,
    read_adapter_checkpoint,
    rebuild_train_model,
)
from chi.inference.potential import with_precision  # noqa: E402
from chi.trainers.toolkit.hooks.checkpoint import MARKER  # noqa: E402
from tests.finetune._tiny import gradient_heads, slot, tiny_config, tiny_network, tiny_runtime  # noqa: E402
from tests.finetune.lora import _run  # noqa: E402


IDENTITY = {"model_name": "chi", "model_version": "0", "model_id": "chi-0-50m-cons"}
PRESET_COMMON = {"domain": "periodic", "charge_spin": False, "dispersion": "none", "variant": None}
LORA = LoRAConfig(rank=2, alpha=4.0)


def _base(tmp_path) -> str:
    cfg = tiny_config(
        gradient_heads([slot("old", "ds_b", mean=1.5, std=2.0)]),
        ["ds_b"],
        dataset_embedding_groups={"ds_b": "pbe"},
        format_version=2,
        presets={
            "pbe": {"slot": "old", "datasets": ["ds_b"], "embedding_group": "pbe", "theory": "pbe", **PRESET_COMMON}
        },
        **IDENTITY,
    )
    net = tiny_network(cfg, seed=3)
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n.startswith("heads."):
                p.normal_(0.0, 0.2)
    model = ChiModel(cfg, device="cpu")
    model.potential.load_state_dict(net.state_dict())
    path = tmp_path / "base.safetensors"
    model.save_checkpoint(path)
    return str(path)


def _run_steps(tmp_path, base, *, steps=6, save_at=None, save_dir=None):
    ext = _run.extend_with_slot(ChiModel.from_checkpoint(base, device="cpu").config, slot="r2", dataset="ds_r", group="r2scan",
                                stats=(-3.0, 1.0))  # fmt: skip
    run = _run.build_run(base, ext, "r2", lora=LORA, runtime=tiny_runtime(), lr=2e-3)
    systems = [
        _run.periodic_systems(2, seed=10, cell=8.0, grid=2)
    ] * steps  # one batch, one target set: the loss is a clean descent
    batches = [
        _run.to_batch(s, ext, "ds_r", n_pack=16, targets=_run.synthetic_targets(s, run.tasks, seed=0, n_pack=16))
        for s in systems
    ]
    if save_at is not None:
        _run.train(run, batches, save_at)
        _run.save(run, save_dir)
    _run.train(run, batches, steps)
    return run, ext, batches


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lora")
    base = _base(tmp)
    run, ext, batches = _run_steps(tmp, base, save_at=3, save_dir=str(tmp / "ck"))
    final = _run.save(run, str(tmp / "ck"))
    return {"tmp": tmp, "base": base, "run": run, "ext": ext, "batches": batches, "final": final}


def test_the_loss_goes_down_and_the_adapter_checkpoint_holds_the_trainable_tensors_only(chain):
    run = chain["run"]
    assert run.losses[-1] < run.losses[0], run.losses
    state = read_adapter_checkpoint(chain["final"])
    keys = set(state["model"])
    assert any(".parametrizations.weight.0.A" in k for k in keys) and any(
        ".parametrizations.weight.0.B" in k for k in keys
    )
    assert not any(
        k.endswith(".parametrizations.weight.original") for k in keys
    )  # the frozen base is the base checkpoint's
    assert (
        state["adapter_only"]["lora"]["rank"] == LORA.rank and state["chi_config"]["presets"]["pbe"]["slot"] == "old"
    )


def test_resume_continues_as_the_uninterrupted_run(chain):
    base, ext, batches = chain["base"], chain["ext"], chain["batches"]
    fresh = _run.build_run(
        base, ext, "r2", lora=LORA, runtime=tiny_runtime(), lr=2e-3, seed=7
    )  # another init: the restore decides
    mid = chain["tmp"] / "ck_mid"  # the step-3 save alone (the run dir's marker points at the final save)
    shutil.copytree(chain["tmp"] / "ck" / "iter_0000003", mid / "iter_0000003", dirs_exist_ok=True)
    (mid / MARKER).write_text("3\n")
    _run.resume(fresh, str(mid))
    assert fresh.step == 3
    got = _run.train(fresh, batches, 6)
    assert got == chain["run"].losses[3:], (got, chain["run"].losses[3:])
    want = chain["run"].train_model.state_dict()
    for k, v in fresh.train_model.state_dict().items():
        assert torch.equal(v, want[k]), k


def test_the_rebuilt_train_network_is_the_trained_one(chain):
    tm, _state = rebuild_train_model(chain["final"], runtime=tiny_runtime(), weights="raw")
    want = chain["run"].train_model.state_dict()
    for k, v in tm.state_dict().items():
        assert torch.equal(v, want[k].cpu()), k


def test_the_export_serves_the_variant_as_the_train_network_and_the_base_preset_unchanged(chain):
    out = chain["tmp"] / "native.safetensors"
    rep = export_finetune_variant(
        chain["final"], out, name="mytuned", variant="r2scan_lora", preset="r2scan", theory="r2scan", weights="raw"
    )
    assert rep.slot == "r2" and rep.datasets == ["ds_r"] and rep.embedding_group == "r2scan" and rep.adapters > 0
    model = ChiModel.from_checkpoint(str(out), device="cpu")
    cfg = model.config
    assert cfg.variants["r2scan_lora"]["lora"] == LORA.spec()
    assert cfg.presets["r2scan"]["variant"] == "r2scan_lora" and cfg.presets["pbe"]["variant"] is None
    assert (
        cfg.model_id == "mytuned-0-50m-cons"
    )  # its own identity, never the base's (a preset name never leaks into it)
    # the stored base weights are the BASE's (never folded), the adapters are the trained ones
    net = chain["run"].train_model.potential
    plain = plain_network_state(net)
    for k, v in model.potential.state_dict().items():
        assert torch.equal(v, plain[k]), k
    for k, v in lora_state_dict(net).items():
        assert torch.equal(model.variants.adapters("r2scan_lora")[k], v), k

    systems = _run.periodic_systems(3, seed=99, cell=8.0, grid=2)
    tasks = chain["run"].tasks
    batch = _run.to_batch(systems, chain["ext"], "ds_r", n_pack=16)
    # the train network with LoRA in the served precision class (six-term list attention, bf16-weight decoder linears)
    hp_net, _ = rebuild_train_model(
        chain["final"], runtime=tiny_runtime(kernel_precision="six_term", linear_gemm_impl="bf16w"), weights="raw"
    )
    ref = _run.predictions(hp_net.potential, batch, tasks)
    hp = with_precision(model, True)
    got = _run.served(hp, "r2scan", systems, "cpu", backend="torch")
    for kind in ("energy", "forces"):
        rel = float((got[kind] - ref[kind]).abs().max() / ref[kind].abs().max())
        assert rel < 1e-6, (kind, rel)
    # the base preset of the exported file serves what the base checkpoint serves
    base = with_precision(ChiModel.from_checkpoint(chain["base"], device="cpu"), True)
    e_base = _run.served(base, "pbe", systems, "cpu", backend="torch")
    e_out = _run.served(
        with_precision(ChiModel.from_checkpoint(str(out), device="cpu"), True), "pbe", systems, "cpu", backend="torch"
    )
    for kind in ("energy", "forces"):
        assert torch.allclose(e_out[kind], e_base[kind], rtol=1e-6, atol=0.0), kind


def test_refusals(chain, tmp_path):
    other = _base(tmp_path)  # the same construction with another weight: not the file the adapter was trained on
    m = ChiModel.from_checkpoint(other, device="cpu")
    with torch.no_grad():
        next(iter(m.potential.parameters())).add_(1.0)
    m.save_checkpoint(other)
    with pytest.raises(ValueError, match="sha256 differs"):
        rebuild_train_model(chain["final"], base_checkpoint=other, runtime=tiny_runtime(), weights="raw")
    full = tmp_path / "full" / "iter_0000001"
    full.mkdir(parents=True)
    torch.save({"model": {}, "chi_config": {"heads": {}}}, full / "state.pt")
    with pytest.raises(ValueError, match="not an adapter-only checkpoint"):
        read_adapter_checkpoint(full)


# ------------------------------------------------------------------------------------------------ replacing variant
def test_an_adapter_on_the_base_datasets_exports_as_a_replacing_variant(tmp_path):
    base = _base(tmp_path)
    cfg = _run.same_namespace(ChiModel.from_checkpoint(base, device="cpu").config)
    run = _run.build_run(base, cfg, "old", lora=LORA, runtime=tiny_runtime(), lr=2e-3, into="old")
    s = _run.periodic_systems(2, seed=21, cell=8.0, grid=2)
    batch = _run.to_batch(s, cfg, "ds_b", n_pack=16, targets=_run.synthetic_targets(s, run.tasks, seed=0, n_pack=16))
    _run.train(run, [batch] * 6, 6)
    assert run.losses[-1] < run.losses[0], run.losses
    final = _run.save(run, str(tmp_path / "ck"))
    out = tmp_path / "native.safetensors"
    with pytest.raises(ValueError, match="replaces="):
        export_finetune_variant(final, out, name="mytuned", variant="pbe_lora", theory="pbe-ft", weights="raw")
    rep = export_finetune_variant(
        final, out, name="mytuned", variant="pbe_lora", preset="pbe-ft", replaces="pbe", theory="pbe-ft", weights="raw"
    )
    assert not rep.owns_slot and rep.datasets == [] and rep.slot == "old"
    model = ChiModel.from_checkpoint(str(out), device="cpu")
    v = model.config.variants["pbe_lora"]
    assert v["owns_slot"] is False and v["datasets"] == [] and v["embedding_group"] is None
    p = model.config.presets["pbe-ft"]
    assert p["variant"] == "pbe_lora" and p["datasets"] == ["ds_b"] and p["slot"] == "old"
    assert model.config.presets["pbe"]["variant"] is None
    # the variant export follows the identity rule: its own model_id, the base's in the trained text, the base's id refused
    assert model.config.model_id == "mytuned-0-50m-cons" and IDENTITY["model_id"] in v["trained"]
    with pytest.raises(ValueError, match="is the base release's"):
        export_finetune_variant(
            final,
            tmp_path / "y.safetensors",
            name="chi",
            variant="pbe_lora",
            preset="pbe-ft",
            replaces="pbe",
            theory="t",
            weights="raw",
        )
    # the head rows are the base's (frozen); the served replacing preset is the train network with LoRA; the base preset is the base
    systems = _run.periodic_systems(3, seed=98, cell=8.0, grid=2)
    hp_net, _ = rebuild_train_model(
        final, runtime=tiny_runtime(kernel_precision="six_term", linear_gemm_impl="bf16w"), weights="raw"
    )
    ref = _run.predictions(hp_net.potential, _run.to_batch(systems, cfg, "ds_b", n_pack=16), run.tasks)
    got = _run.served(with_precision(model, True), "pbe-ft", systems, "cpu", backend="torch")
    for kind in ("energy", "forces"):
        assert float((got[kind] - ref[kind]).abs().max() / ref[kind].abs().max()) < 1e-6, kind
    e_base = _run.served(
        with_precision(ChiModel.from_checkpoint(base, device="cpu"), True), "pbe", systems, "cpu", backend="torch"
    )
    e_out = _run.served(
        with_precision(ChiModel.from_checkpoint(str(out), device="cpu"), True), "pbe", systems, "cpu", backend="torch"
    )
    assert all(torch.equal(e_out[k], e_base[k]) for k in ("energy", "forces"))
    assert any(not torch.equal(got[k], e_base[k]) for k in ("energy",))  # the adapter moved the served energy


def test_a_changed_frozen_base_row_refuses_the_raw_export(tmp_path, chain):
    state = torch.load(f"{chain['final']}/state.pt", map_location="cpu", weights_only=True)
    key = next(k for k in state["model"] if k.endswith("down_W"))
    state["model"][key] = state["model"][key].clone()
    state["model"][key][0] += 1.0  # slot 0 is a BASE slot: frozen
    bad = tmp_path / "bad" / "iter_0000006"
    bad.mkdir(parents=True)
    torch.save(state, bad / "state.pt")
    with pytest.raises(ValueError, match="changed frozen base rows"):
        export_finetune_variant(
            bad, tmp_path / "x.safetensors", name="mytuned", variant="v", preset="p", theory="t", weights="raw"
        )


def test_the_merged_export_of_a_release_base_is_format_1(chain, tmp_path):
    # a fine-tune of a release (presets carried into the run's record): the merged file drops the release keys (an empty adapter
    # store behind a LoRA preset would serve the base silently) and serves the trained slot by dataset id as the train network
    out = str(tmp_path / "merged.safetensors")
    rep = export_lora_merged(chain["final"], out, name="mytuned", weights="raw")
    assert any("dropped the carried" in line for line in rep.lines)
    model = ChiModel.from_checkpoint(out, device="cpu")
    assert not model.config.presets and not model.config.variants and model.config.format_version is None
    assert model.config.model_id == "mytuned-0-50m-cons" and rep.base_model_id == IDENTITY["model_id"]
    systems = _run.periodic_systems(3, seed=97, cell=8.0, grid=2)
    hp_net, _ = rebuild_train_model(
        chain["final"], runtime=tiny_runtime(kernel_precision="six_term", linear_gemm_impl="bf16w"), weights="raw"
    )
    ref = _run.predictions(
        hp_net.potential, _run.to_batch(systems, chain["ext"], "ds_r", n_pack=16), chain["run"].tasks
    )
    got = _run.served(with_precision(model, True), None, systems, "cpu", backend="torch", dataset="ds_r")
    for kind in ("energy", "forces"):
        assert float((got[kind] - ref[kind]).abs().max() / ref[kind].abs().max()) < 1e-5, (
            kind
        )  # fp32: the folded weight rounds once, the parametrized forward adds in fp32 each call


def test_the_ema_export_refuses_a_run_that_kept_no_ema(chain, tmp_path):
    # the weights an export serves are a named choice: "ema" (the default) on a run without an EMA shadow refuses, nothing falls back
    with pytest.raises(ExportWeightsError, match="no EMA shadow"):
        export_lora_merged(chain["final"], str(tmp_path / "m.safetensors"), name="mytuned")
    with pytest.raises(ExportWeightsError, match="no EMA shadow"):
        export_finetune_variant(
            chain["final"], str(tmp_path / "v.safetensors"), name="mytuned", variant="v", theory="t"
        )
    with pytest.raises(ExportWeightsError, match="one of"):
        rebuild_train_model(chain["final"], runtime=tiny_runtime(), weights="last")


def test_the_ema_export_serves_the_ema_shadow(chain, tmp_path):
    # a save with an EMA shadow (the raw trainable tensors, the LoRA B perturbed): weights="ema" exports the shadow, names it in its
    # lines and serves the rebuilt EMA network; the raw network differs by the perturbation (the EMA - raw gap is a weight choice)
    raw_net, _ = rebuild_train_model(chain["final"], runtime=tiny_runtime(), weights="raw")
    gen = torch.Generator().manual_seed(5)
    shadow = []
    for name, p in raw_net.named_parameters():
        if p.requires_grad:
            t = p.detach().float().clone()
            shadow.append(t + 0.05 * torch.randn(t.shape, generator=gen) if name.endswith(".B") else t)
    state = torch.load(f"{chain['final']}/state.pt", map_location="cpu", weights_only=True)
    state["ema_shadow"] = shadow
    ema_dir = tmp_path / "ema" / chain["final"].rsplit("/", 1)[-1]
    ema_dir.mkdir(parents=True)
    torch.save(state, ema_dir / "state.pt")
    out = str(tmp_path / "merged_ema.safetensors")
    rep = export_lora_merged(ema_dir, out, name="mytuned")
    assert rep.ema and any("weights ema" in line for line in rep.lines), rep.lines
    runtime = tiny_runtime(kernel_precision="six_term", linear_gemm_impl="bf16w")
    systems = _run.periodic_systems(3, seed=97, cell=8.0, grid=2)
    batch = _run.to_batch(systems, chain["ext"], "ds_r", n_pack=16)
    ref = {w: _run.predictions(rebuild_train_model(ema_dir, runtime=runtime, weights=w)[0].potential, batch, chain["run"].tasks)
           for w in ("ema", "raw")}  # fmt: skip
    got = _run.served(with_precision(ChiModel.from_checkpoint(out, device="cpu"), True), None, systems, "cpu", backend="torch",
                      dataset="ds_r")  # fmt: skip
    for kind in ("energy", "forces"):
        scale = ref["ema"][kind].abs().max()
        same = float((got[kind] - ref["ema"][kind]).abs().max() / scale)
        gap = float((ref["raw"][kind] - ref["ema"][kind]).abs().max() / scale)
        print(f"{kind}: served EMA export vs EMA network rel {same:.3e}; EMA vs raw network rel {gap:.3e}")
        assert same < 1e-5, (
            kind
        )  # fp32: the folded weight rounds once, the parametrized forward adds in fp32 each call
        assert gap > 100 * same, (kind, gap, same)  # the raw network is a different weight set


def _fold_error(got, w0, terms):
    """``(N, rel)``: max |got - exact| in ulps of the fold's operand magnitude max(|W0|, sum_t s_t |B_t| |A_t|) at got's dtype, and
    max |got - exact| / max |update|, exact = W0 + sum_t s_t B_t A_t in fp64."""
    exact, mag = w0.double().clone(), torch.zeros_like(w0, dtype=torch.float64)
    for a, b, s in terms:
        exact += s * (b.double() @ a.double())
        mag += abs(s) * (b.double().abs() @ a.double().abs())
    scale = torch.maximum(w0.double().abs(), mag).clamp_min(torch.finfo(got.dtype).tiny)
    _, ex = torch.frexp(scale)
    ulp = torch.finfo(got.dtype).eps * torch.pow(2.0, (ex - 1).double())
    err = (got.double() - exact).abs()
    return float((err / ulp).max()), float(err.max() / (exact - w0.double()).abs().max().clamp_min(1e-300))


def test_the_merged_export_folds_the_trained_adapter_into_every_adapted_linear(chain, tmp_path):
    # weight-level, independent of serving: every adapted linear of the merged file is the fp64-exact fold W0 + s B A rounded to
    # its dtype, within 2 + sqrt(rank) ulps of the fold's operand magnitude (the fp32 B A sums `rank` products; the precision bar)
    # and 1e-2 of the update (a gross-error discriminator: one fp32 rounding of W0 is already ~1e-4 of a small update). Negative
    # controls: a doubled scale and a dropped adapter must each fail both bars.
    out = str(tmp_path / "merged.safetensors")
    export_lora_merged(chain["final"], out, name="mytuned", weights="raw")
    got = ChiModel.from_checkpoint(out, device="cpu").potential.state_dict()
    net = chain["run"].train_model.potential
    controls, bars = {"x2 scale": [], "adapter dropped": []}, []
    for name, mod in net.named_modules():
        par = getattr(mod, "parametrizations", None)
        if par is None or "weight" not in par:
            continue
        p = par.weight[0]
        w0, a, b = par.weight.original.detach().cpu(), p.A.detach().cpu(), p.B.detach().cpu()
        if float(b.abs().max()) == 0.0:
            continue  # an adapter that never moved off B = 0 folds to W0 exactly: no update to measure against
        bar = 2.0 + p.rank**0.5
        n, rel = _fold_error(got[f"{name}.weight"], w0, [(a, b, float(p.scale))])
        print(f"{name}: {n:.2f} ulp (bar {bar:.1f}), error / update {rel:.2e}")
        assert n <= bar and rel <= 1e-2, (name, n, rel)
        controls["x2 scale"].append(_fold_error(got[f"{name}.weight"], w0, [(a, b, 2.0 * float(p.scale))]))
        controls["adapter dropped"].append(_fold_error(w0.clone(), w0, [(a, b, float(p.scale))]))
        bars.append(bar)
    assert bars  # the run moved at least one adapter
    for (
        control,
        rows,
    ) in controls.items():  # over the model, as the check is read: the worst linear must fail both bars
        worst_n, worst_rel = max(r[0] for r in rows), max(r[1] for r in rows)
        print(f"control {control}: {worst_n:.3g} ulp (bar {max(bars):.1f}), error / update {worst_rel:.3g}")
        assert worst_n > max(bars) and worst_rel > 1e-2, (control, worst_n, worst_rel)


# ------------------------------------------------------------------------------------------------ head-only (no LoRA)
@pytest.fixture(scope="module")
def head_only(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("head_only")
    base = _base(tmp)
    ext = _run.extend_with_slot(ChiModel.from_checkpoint(base, device="cpu").config, slot="r2", dataset="ds_r", group="r2scan",
                                stats=(-3.0, 1.0))  # fmt: skip
    run = _run.build_run(base, ext, "r2", lora=None, runtime=tiny_runtime(), lr=2e-3)
    s = _run.periodic_systems(2, seed=10, cell=8.0, grid=2)
    batch = _run.to_batch(s, ext, "ds_r", n_pack=16, targets=_run.synthetic_targets(s, run.tasks, seed=0, n_pack=16))
    _run.train(run, [batch] * 6, 6)
    return {"tmp": tmp, "base": base, "ext": ext, "run": run, "final": _run.save(run, str(tmp / "ck"))}


def test_a_new_slot_without_lora_exports_as_a_head_only_variant_serving_the_trained_rows(head_only):
    run, tmp = head_only["run"], head_only["tmp"]
    assert run.losses[-1] < run.losses[0], run.losses
    assert read_adapter_checkpoint(head_only["final"])["adapter_only"]["lora"] is None
    out = tmp / "native.safetensors"
    rep = export_finetune_variant(
        head_only["final"], out, name="mytuned", variant="r2scan_ft", preset="r2scan", theory="r2scan", weights="raw"
    )
    assert rep.adapters == 0 and rep.owns_slot and rep.slot == "r2" and rep.datasets == ["ds_r"]
    assert any("head-only" in line for line in rep.lines), rep.lines
    model = ChiModel.from_checkpoint(str(out), device="cpu")
    assert model.config.variants["r2scan_ft"]["lora"] is None
    assert model.config.presets["r2scan"]["variant"] == "r2scan_ft" and model.config.presets["pbe"]["variant"] is None
    # every tensor is the trained network's: the base's outside the new slot's rows, the trained rows inside them
    plain = plain_network_state(run.train_model.potential)
    for k, v in model.potential.state_dict().items():
        assert torch.equal(v, plain[k]), k
    base_sd = ChiModel.from_checkpoint(head_only["base"], device="cpu").potential.state_dict()
    for k, b in base_sd.items():
        v = model.potential.state_dict()[k]
        if tuple(v.shape) == tuple(b.shape):
            assert torch.equal(v, b), k
    systems = _run.periodic_systems(3, seed=99, cell=8.0, grid=2)
    batch = _run.to_batch(systems, head_only["ext"], "ds_r", n_pack=16)
    hp_net, _ = rebuild_train_model(
        head_only["final"], runtime=tiny_runtime(kernel_precision="six_term", linear_gemm_impl="bf16w"), weights="raw"
    )
    ref = _run.predictions(hp_net.potential, batch, run.tasks)
    got = _run.served(with_precision(model, True), "r2scan", systems, "cpu", backend="torch")
    for kind in ("energy", "forces"):
        rel = float((got[kind] - ref[kind]).abs().max() / ref[kind].abs().max())
        assert rel < 1e-6, (kind, rel)
    # negative control: the same file with the new slot's head rows zeroed does not serve the trained function
    zeroed = ChiModel.from_checkpoint(str(out), device="cpu")
    with torch.no_grad():
        for n, p in zeroed.potential.named_parameters():
            if n.startswith("heads.") and n.rsplit(".", 1)[-1] in ("down_W", "down_b") and p.shape[0] == 2:
                p[1].zero_()
    bad = _run.served(with_precision(zeroed, True), "r2scan", systems, "cpu", backend="torch")
    assert float((bad["energy"] - ref["energy"]).abs().max() / ref["energy"].abs().max()) > 1e-3


def test_the_folding_exports_refuse_a_head_only_fine_tune(head_only, tmp_path):
    with pytest.raises(ValueError, match="trained no LoRA adapter"):
        export_lora_merged(head_only["final"], tmp_path / "m.safetensors", name="mytuned", weights="raw")


def test_finetune_runs_no_tool_exports_are_refused_at_config_load():
    from chi.config.runconfig import check_finetune_exportable

    def cfg(**ft):
        return {"training": {"finetune": {"enabled": True, "lora": {"enabled": False}, **ft}, "schedule": {}}}

    check_finetune_exportable(cfg(new_slot={"name": "r2"}))  # head-only new slot: exported by export_finetune_variant
    check_finetune_exportable(cfg(lora={"enabled": True}, new_slot={"into": "pbe"}))  # an adapter on an existing slot
    check_finetune_exportable(
        cfg(freeze_backbone=False, new_slot={"name": "r2"})
    )  # a full fine-tune: a standalone file
    with pytest.raises(ValueError, match="LoRA adapter rides a frozen backbone"):
        check_finetune_exportable(cfg(freeze_backbone=False, lora={"enabled": True}, new_slot={"name": "r2"}))
    with pytest.raises(ValueError, match="trains nothing"):
        check_finetune_exportable(cfg(new_slot={"into": "pbe"}))
    eval_only = cfg(new_slot={"into": "pbe"})
    eval_only["training"]["schedule"]["eval_only"] = True
    check_finetune_exportable(eval_only)  # an eval of an old slot on new data trains nothing and exports nothing


def test_an_unknown_finetune_key_is_refused_naming_the_allowed_set():
    from pathlib import Path

    import yaml

    from chi.config.runconfig import FINETUNE_KEYS, check_finetune_keys

    default = Path(__file__).resolve().parents[3] / "configs" / "chi" / "training" / "default.yaml"
    assert sorted(FINETUNE_KEYS) == sorted(yaml.safe_load(default.read_text())["finetune"]), (
        "FINETUNE_KEYS != default.yaml"
    )
    check_finetune_keys({"training": {"finetune": {"enabled": True, "new_slot": {}}}})
    with pytest.raises(ValueError, match=r"unknown training.finetune key\(s\) \['train_norms'\]; allowed"):
        check_finetune_keys({"training": {"finetune": {"enabled": True, "train_norms": True}}})
