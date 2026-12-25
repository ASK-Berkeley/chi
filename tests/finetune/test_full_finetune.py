# SPDX-License-Identifier: Apache-2.0
"""Full fine-tuning (``training.finetune.freeze_backbone: false``) of a released model, on a tiny synthetic release (CPU, torch path).

The base is the 1-slot cut of a release preset (``chi.export.release_slot``; a LoRA-served preset with its adapter folded in). Two
cases: the same level of theory (``new_slot.into`` the cut slot: the backbone and the slot train) and a new level of theory (a new slot:
the backbone and the new slot train, the cut slot's rows stay masked). Each run saves through the trainer's hook, resumes as the
uninterrupted run, and exports (``export_full_finetune``) as one standalone file serving one preset as the train network, claiming no
other preset of the release. A zero-step fine-tune serves the release preset."""

from __future__ import annotations

import inspect
import shutil

import pytest
import torch


pytest.importorskip("nvalchemi")

from nvalchemi_models.models.chi import ChiModel  # noqa: E402

from chi.export.finetune_variant import (  # noqa: E402
    export_finetune_variant,
    export_full_finetune,
    export_lora_merged,
    export_lora_onto_release,
    plain_network_state,
    rebuild_train_model,
)
from chi.export.release_slot import cut_slot, slot_root_files, write_slot_base  # noqa: E402
from chi.inference.potential import with_precision  # noqa: E402
from chi.trainers.toolkit.hooks.checkpoint import MARKER  # noqa: E402
from tests.export import test_release_slot as _rs  # noqa: E402
from tests.finetune._tiny import tiny_runtime  # noqa: E402
from tests.finetune.lora import _run  # noqa: E402


release = _rs.release  # the tiny release fixture (three slots, a LoRA-served preset)


def _served(model: ChiModel, preset, systems, **kw) -> dict:
    """``_run.served`` on the canonical torch path, under either execution keyword (``backend`` / the older ``optimized``)."""
    sel = {"backend": "torch"} if "backend" in inspect.signature(_run.served).parameters else {"optimized": False}
    return _run.served(model, preset, systems, "cpu", **sel, **kw)


def _hp(path: str) -> ChiModel:
    return with_precision(ChiModel.from_checkpoint(path, device="cpu"), True)


def _full_run(release, tmp, preset, *, new_slot=None, steps=6, save_at=None, lr=2e-3):
    """A full fine-tune of the cut of ``preset``: ``(run, run config, batches, cut path, train dataset)``."""
    base = str(tmp / f"{preset}_cut.safetensors")
    info = write_slot_base(release, preset, base)
    cut_cfg = ChiModel.from_checkpoint(base, device="cpu").config
    if new_slot:
        cfg = _run.extend_with_slot(cut_cfg, slot=new_slot, dataset="ds_n", group="newg", stats=(-3.0, 1.0))
        slot, into, ds = new_slot, None, "ds_n"
    else:
        cfg = _run.same_namespace(cut_cfg)
        slot, into, ds = info["slot"], info["slot"], info["train_dataset"]
    run = _run.build_run(base, cfg, slot, lora=None, runtime=tiny_runtime(), lr=lr, into=into, freeze_backbone=False,
                         base_release=release, base_preset=preset)  # fmt: skip
    s = _run.periodic_systems(2, seed=31, cell=8.0, grid=2)
    batch = _run.to_batch(s, cfg, ds, n_pack=16, targets=_run.synthetic_targets(s, run.tasks, seed=0, n_pack=16))
    batches = [batch] * steps
    if save_at is not None:
        _run.train(run, batches, save_at)
        _run.save(run, str(tmp / "ck"))
    _run.train(run, batches, steps)
    return run, cfg, batches, base, ds


@pytest.fixture(scope="module")
def same_theory(release, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("full_same")
    run, cfg, batches, base, ds = _full_run(release, tmp, "omol", save_at=3)
    return {"tmp": tmp, "run": run, "cfg": cfg, "batches": batches, "base": base, "ds": ds,
            "final": _run.save(run, str(tmp / "ck"))}  # fmt: skip


@pytest.fixture(scope="module")
def new_theory(release, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("full_new")
    run, cfg, batches, base, ds = _full_run(release, tmp, "pbe", new_slot="r2n")
    return {"tmp": tmp, "run": run, "cfg": cfg, "base": base, "ds": ds, "final": _run.save(run, str(tmp / "ck"))}


def _moved(run, base: str) -> tuple[list[str], list[str]]:
    """(backbone tensors that moved off the base, head-stack tensors that moved)."""
    base_sd = ChiModel.from_checkpoint(base, device="cpu").potential.state_dict()
    plain = plain_network_state(run.train_model.potential)
    backbone = [
        k
        for k, v in plain.items()
        if k.startswith("model.layers.") and k in base_sd and not torch.equal(v, base_sd[k])
    ]
    heads = [k for k, v in plain.items() if k.startswith("heads.") and k.endswith(".head.down_W")
             and (k not in base_sd or v.shape != base_sd[k].shape or not torch.equal(v, base_sd[k]))]  # fmt: skip
    return backbone, heads


def test_the_same_theory_run_trains_the_backbone_and_its_slot(same_theory):
    run = same_theory["run"]
    assert run.losses[-1] < run.losses[0], run.losses
    backbone, heads = _moved(run, same_theory["base"])
    assert backbone and heads, (backbone, heads)  # the into slot's head rows train too (unmasked)


def test_resume_continues_as_the_uninterrupted_run(release, same_theory):
    tmp = same_theory["tmp"]
    fresh = _run.build_run(same_theory["base"], same_theory["cfg"], "omega", lora=None,
                           runtime=tiny_runtime(), lr=2e-3, seed=7, into="omega", freeze_backbone=False,
                           base_release=release, base_preset="omol")  # fmt: skip
    mid = tmp / "ck_mid"
    shutil.copytree(tmp / "ck" / "iter_0000003", mid / "iter_0000003", dirs_exist_ok=True)
    (mid / MARKER).write_text("3\n")
    _run.resume(fresh, str(mid))
    assert fresh.step == 3
    got = _run.train(fresh, same_theory["batches"], 6)
    assert got == same_theory["run"].losses[3:], (got, same_theory["run"].losses[3:])
    want = same_theory["run"].train_model.state_dict()
    for k, v in fresh.train_model.state_dict().items():
        assert torch.equal(v, want[k]), k


def test_the_same_theory_export_is_a_standalone_file_serving_the_preset(release, same_theory):
    out = str(same_theory["tmp"] / "full.safetensors")
    rep = export_full_finetune(
        same_theory["final"], out, name="mytuned", weights="raw"
    )  # preset / preset_like from the run
    assert rep.preset == "omol" and rep.slot == "omega" and rep.model_id == "mytuned-0-50m-cons", rep
    assert any("standalone" in line for line in rep.lines), rep.lines
    model = ChiModel.from_checkpoint(out, device="cpu")
    assert sorted(model.config.presets) == ["omol"] and not model.config.variants
    assert model.config.presets["omol"]["variant"] is None
    assert "full fine-tune of chi-0-50m-cons (sha256 " in model.config.presets["omol"]["theory"]
    plain = plain_network_state(same_theory["run"].train_model.potential)
    for k, v in model.potential.state_dict().items():
        assert torch.equal(v, plain[k]), k
    systems = _run.periodic_systems(3, seed=97, cell=8.0, grid=2)
    hp_net, _ = rebuild_train_model(
        same_theory["final"],
        runtime=tiny_runtime(kernel_precision="six_term", linear_gemm_impl="bf16w"),
        weights="raw",
    )
    ref = _run.predictions(hp_net.potential, _run.to_batch(systems, same_theory["cfg"], same_theory["ds"], n_pack=16),
                           same_theory["run"].tasks)  # fmt: skip
    got = _served(with_precision(model, True), "omol", systems)
    for kind in ("energy", "forces"):
        rel = float((got[kind] - ref[kind]).abs().max() / ref[kind].abs().max())
        assert rel < 1e-6, (kind, rel)
    # control: the release's own preset is not the fine-tune
    want = _served(_hp(release), "omol", systems)
    assert float((want["energy"] - got["energy"]).abs().max()) > 1e-3
    with pytest.raises(Exception, match="pbe"):
        ChiModel.from_checkpoint(out, device="cpu").select_preset("pbe")
    # --merged is accepted as a synonym
    rep2 = export_lora_merged(
        same_theory["final"], str(same_theory["tmp"] / "full2.safetensors"), name="mytuned", weights="raw"
    )
    assert rep2.preset == "omol"


@pytest.mark.parametrize("preset", ["omol", "pbe"])
def test_a_zero_step_full_fine_tune_serves_the_release_preset(release, tmp_path, preset):
    run, cfg, _, base, ds = _full_run(release, tmp_path, preset, steps=0)
    final = _run.save(run, str(tmp_path / "ck"))
    out = str(tmp_path / "zero.safetensors")
    export_full_finetune(final, out, name="mytuned", weights="raw")
    systems = _run.periodic_systems(3, seed=41, cell=8.0, grid=2)
    want = _served(_hp(release), preset, systems)
    got = _served(_hp(out), preset, systems)
    # fp32: the 1-slot head stack sums in another order than the full one (the cut's own bar)
    assert float((got["energy"] - want["energy"]).abs().max()) < 1e-5
    assert float((got["forces"] - want["forces"]).abs().max()) < 1e-5


def test_the_new_theory_run_keeps_the_cut_slot_rows_and_serves_the_new_slot(new_theory):
    run = new_theory["run"]
    assert run.losses[-1] < run.losses[0], run.losses
    backbone, _ = _moved(run, new_theory["base"])
    assert backbone
    with pytest.raises(ValueError, match="theory= is required"):
        export_full_finetune(
            new_theory["final"], str(new_theory["tmp"] / "x.safetensors"), name="mytuned", weights="raw"
        )
    out = str(new_theory["tmp"] / "full.safetensors")
    rep = export_full_finetune(new_theory["final"], out, name="mytuned", weights="raw", theory="r2scan-new")
    assert rep.preset == "r2n" and rep.slot == "r2n" and rep.masked_rows == 4, rep
    model = ChiModel.from_checkpoint(out, device="cpu")
    assert sorted(model.config.presets) == ["r2n"] and model.config.presets["r2n"]["datasets"] == ["ds_n"]
    assert model.config.presets["r2n"]["domain"] == "periodic"  # the cut preset's
    base_sd = ChiModel.from_checkpoint(new_theory["base"], device="cpu").potential.state_dict()
    sd = model.potential.state_dict()
    rows = [k for k in sd if k.startswith("heads.") and k.rsplit(".", 1)[-1] in ("gate_W", "up_W", "down_W", "down_b")]
    assert len(rows) == 4
    for k in rows:  # the masked cut slot: bitwise the base's rows in the exported file
        assert torch.equal(sd[k][:1], base_sd[k]), k
    systems = _run.periodic_systems(3, seed=96, cell=8.0, grid=2)
    hp_net, _ = rebuild_train_model(
        new_theory["final"], runtime=tiny_runtime(kernel_precision="six_term", linear_gemm_impl="bf16w"), weights="raw"
    )
    ref = _run.predictions(hp_net.potential, _run.to_batch(systems, new_theory["cfg"], "ds_n", n_pack=16), run.tasks)
    got = _served(with_precision(model, True), "r2n", systems)
    for kind in ("energy", "forces"):
        rel = float((got[kind] - ref[kind]).abs().max() / ref[kind].abs().max())
        assert rel < 1e-6, (kind, rel)


def test_the_variant_forms_refuse_a_full_fine_tune(release, same_theory, tmp_path):
    with pytest.raises(ValueError, match="full fine-tune"):
        export_finetune_variant(same_theory["final"], tmp_path / "v.safetensors", variant="v", theory="t", name="mytuned",
                                replaces="omol", weights="raw")  # fmt: skip
    with pytest.raises(ValueError, match="full fine-tune"):
        export_lora_onto_release(same_theory["final"], release, tmp_path / "r.safetensors", cut_preset="omol", variant="v",
                                 preset="omol-ft", name="mytuned", weights="raw")  # fmt: skip


def test_a_release_base_with_lora_variants_is_refused(release, same_theory, tmp_path):
    from nvalchemi_models.models.chi.training import build_training_potential

    from chi.finetune.finetune import FinetuneSettings, apply_finetune
    from chi.trainers.toolkit.model import ChiTrainModel

    cfg = ChiModel.from_checkpoint(release, device="cpu").config
    tm = ChiTrainModel(build_training_potential(_run.same_namespace(cfg), tiny_runtime(), device=torch.device("cpu")))
    with pytest.raises(ValueError, match="carries LoRA variants"):
        apply_finetune(
            tm, tm.config, FinetuneSettings(base_checkpoint=release, lora=None, freeze_backbone=False, into="omega")
        )
    # the export checks the base too: a checkpoint whose record names the release
    ck = tmp_path / "ck" / "iter_0000006"
    shutil.copytree(same_theory["final"], ck)
    state = torch.load(ck / "state.pt", map_location="cpu", weights_only=True)
    state["adapter_only"]["base_checkpoint"] = release
    torch.save(state, ck / "state.pt")
    with pytest.raises(ValueError, match="carries LoRA variants"):
        export_full_finetune(str(ck), str(tmp_path / "x.safetensors"), name="mytuned", weights="raw")


def test_the_config_load_rules():
    import chi.config.runconfig as rc

    def cfg(model=None, **ft):
        return {
            "model": model or {"kernel_precision": "six_term"},  # the high-precision line: no bf16 backbone
            "training": {"finetune": {"enabled": True, "lora": {"enabled": False}, **ft}, "schedule": {}},
        }

    rc.check_finetune_exportable(cfg(freeze_backbone=False, new_slot={"into": "pbe"}))  # full, same level of theory
    rc.check_finetune_exportable(cfg(freeze_backbone=False, new_slot={"name": "r2"}))  # full, a new level of theory
    with pytest.raises(ValueError, match="LoRA adapter rides a frozen backbone"):
        rc.check_finetune_exportable(cfg(freeze_backbone=False, lora={"enabled": True}, new_slot={"into": "pbe"}))
    with pytest.raises(ValueError, match="save_mode=adapter"):
        rc.check_finetune_exportable(cfg(freeze_backbone=False, save_mode="full", new_slot={"into": "pbe"}))
    with pytest.raises(ValueError, match="trains nothing"):
        rc.check_finetune_exportable(cfg(new_slot={"into": "pbe"}))  # frozen, no LoRA, an existing slot


def test_the_bf16_backbone_rule(caplog):
    from chi.config.runconfig import check_finetune_bf16_backbone

    def cfg(**ft):
        return {"training": {"finetune": {"enabled": True, "lora": {"enabled": False}, **ft}}}

    full, head_only = cfg(freeze_backbone=False, new_slot={"into": "pbe"}), cfg(new_slot={"name": "r2"})
    lora = cfg(lora={"enabled": True}, new_slot={"into": "pbe"})
    for effective in (
        True,
        False,
    ):  # the bf16 backbone the run trains with (make_model_config's routes: it follows the layout)
        for run in (full, head_only):  # full and head-only: run, with the notice on the bf16 backbone
            caplog.clear()
            with caplog.at_level("WARNING", logger="chi.config.runconfig"):
                check_finetune_bf16_backbone(run, effective)
            assert ("starts near, not at, the release" in caplog.text) is effective
        caplog.clear()
        with caplog.at_level("WARNING", logger="chi.config.runconfig"):  # LoRA rides the bf16 backbone route
            check_finetune_bf16_backbone(lora, effective)
        assert ("starts near, not at, the release" in caplog.text) is effective
    check_finetune_bf16_backbone({"training": {"finetune": {"enabled": False, "lora": {"enabled": True}}}}, True)


def _compose_root(release, tmp_path, name, *, full, default_class, preset="omol", free=()):
    from hydra import compose, initialize_config_dir

    from tests.config import CONFIG_DIR

    configs = tmp_path / "configs"
    if not configs.exists():
        shutil.copytree(CONFIG_DIR, configs)
    state, _, info = cut_slot(release, preset)
    cls = None if default_class is None else ("default" if default_class else "high")
    files = slot_root_files(
        state,
        info,
        name,
        full=full,
        free_datasets=free,
        precision_class=cls,
        base_checkpoint=str(tmp_path / "b.safetensors"),
    )
    for rel, text in files.items():
        (configs / rel).write_text(text)
    with initialize_config_dir(config_dir=configs.as_posix(), version_base=None):
        return compose(config_name=name, overrides=["cluster.data_path_full=/data"])


def test_the_generated_roots_pass_the_load_rules(release, tmp_path, caplog):
    from chi.config.runconfig import (
        check_finetune_bf16_backbone,
        check_finetune_exportable,
        high_precision_line,
        run_routes,
    )

    # the class each mode picks: a LoRA root the default class (the bf16 backbone), a full root the high-precision class
    for full, high in ((False, False), (True, True)):
        cfg = _compose_root(release, tmp_path, f"local_auto_{int(full)}", full=full, default_class=None)
        assert high_precision_line(cfg.model) is high, full
    for full in (True, False):  # both roots in the high-precision class
        cfg = _compose_root(release, tmp_path, f"local_hp_{int(full)}", full=full, default_class=False)
        assert run_routes(cfg)["bf16_backbone"] is False  # the high-precision class
        check_finetune_exportable(cfg)
    # the same roots on the default class: both run; the notice follows the bf16 backbone the run trains with
    for full in (True, False):
        cfg = _compose_root(release, tmp_path, f"local_dc_{int(full)}", full=full, default_class=True)
        on = run_routes(cfg)["bf16_backbone"]
        check_finetune_exportable(cfg)
        caplog.clear()
        with caplog.at_level("WARNING", logger="chi.config.runconfig"):
            check_finetune_bf16_backbone(cfg, on)
        assert ("starts near, not at, the release" in caplog.text) is on


def test_the_root_names_its_precision_class_and_the_switch(release):
    from omegaconf import OmegaConf

    from chi.export.release_slot import SlotCutError

    state, _, info = cut_slot(release, "omol")
    for kw, first, other in (
        ({}, "commonchem_gradft", "high"),
        ({"full": True}, "commonchem_gradft_high_precision", "default"),
        ({"precision_class": "high"}, "commonchem_gradft_high_precision", "default"),
        ({"full": True, "precision_class": "default"}, "commonchem_gradft", "high"),
    ):
        text = slot_root_files(state, info, "x", **kw)["x.yaml"]
        assert OmegaConf.create(text).defaults[0] == first, kw
        assert f"--precision-class {other}" in text, kw
    with pytest.raises(SlotCutError, match="precision_class 'tf32'"):
        slot_root_files(state, info, "x", precision_class="tf32")


def test_the_full_root_files(release):
    from omegaconf import OmegaConf

    state, _, info = cut_slot(release, "omol")
    full = OmegaConf.create(slot_root_files(state, info, "full_x", full=True)["full_x.yaml"])
    lora = OmegaConf.create(slot_root_files(state, info, "lora_x")["lora_x.yaml"])
    ft = full.training.finetune
    assert ft.freeze_backbone is False and "lora" not in ft and ft.new_slot.into == "omega"
    assert ft.base.release == info["release"] and ft.base.preset == "omol"
    assert full.training.optimizer.lr == 1.0e-5 and lora.training.optimizer.lr == 1.0e-4
    assert lora.training.finetune.lora.enabled and "freeze_backbone" not in lora.training.finetune
    text = slot_root_files(state, info, "full_x", full=True)["full_x.yaml"]
    assert "Full fine-tune: the backbone and slot 'omega' train" in text and "not tuned" in text


def test_a_full_root_with_freed_datasets_composes(release, tmp_path):
    from chi.config.runconfig import check_finetune_exportable

    cfg = _compose_root(
        release, tmp_path, "local_full_free", full=True, default_class=False, preset="pbe", free=("ds_r1",)
    )
    ft = cfg.training.finetune
    assert ft.freeze_backbone is False and not ft.lora.enabled and ft.base.preset == "pbe"
    assert "ds_r1" not in cfg.data.dataset_order and "ds_r1" not in cfg.data.dataset_embedding_groups
    check_finetune_exportable(cfg)
