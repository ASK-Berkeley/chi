# SPDX-License-Identifier: Apache-2.0
"""A LoRA fine-tune of a release cut that ADDS a head slot (a new level of theory), through each export form. Every form serves the
trained new slot as the train network does; the release's own presets in the onto-release file serve as the release does.

On the tiny release of ``test_release_slot`` (CPU, torch path): the cut of ``pbe`` (a plain preset) or ``omol`` (a LoRA-served one:
the two adapter stages combine), a new slot ``r2n`` on dataset ``ds_n``, LoRA."""

from __future__ import annotations

import inspect

import pytest


pytest.importorskip("nvalchemi")

from nvalchemi_models.models.chi import ChiModel  # noqa: E402
from nvalchemi_models.models.chi.training import LoRAConfig  # noqa: E402

from chi.export.finetune_variant import (  # noqa: E402
    export_finetune_variant,
    export_lora_merged,
    export_lora_onto_release,
    rebuild_train_model,
)
from chi.export.release_slot import write_slot_base  # noqa: E402
from chi.inference.potential import with_precision  # noqa: E402
from tests.export import test_release_slot as _rs  # noqa: E402
from tests.finetune._tiny import tiny_runtime  # noqa: E402
from tests.finetune.lora import _run  # noqa: E402


release = _rs.release  # the tiny release fixture (three slots, a LoRA-served preset)
LORA = LoRAConfig(rank=2, alpha=4.0)
BAR_FOLD = 1e-5  # rel: the fold rounds the adapter into the weights (the LoRA tests' merged bar)


def _sel() -> dict:
    return {"backend": "torch"} if "backend" in inspect.signature(_run.served).parameters else {"optimized": False}


def _served(model: ChiModel, preset, systems, **kw) -> dict:
    return _run.served(model, preset, systems, "cpu", **_sel(), **kw)


def _hp(path) -> ChiModel:
    return with_precision(ChiModel.from_checkpoint(str(path), device="cpu"), True)


def _rel(got: dict, ref: dict) -> dict[str, float]:
    return {k: float((got[k] - ref[k]).abs().max() / ref[k].abs().max()) for k in ("energy", "forces")}


@pytest.fixture(scope="module", params=["pbe", "omol"])
def new_slot_run(release, tmp_path_factory, request):
    cut_preset = request.param
    tmp = tmp_path_factory.mktemp(f"new_slot_lora_{cut_preset}")
    base = str(tmp / "cut.safetensors")
    write_slot_base(release, cut_preset, base)
    cfg = _run.extend_with_slot(ChiModel.from_checkpoint(base, device="cpu").config, slot="r2n", dataset="ds_n", group="r2ng",
                                stats=(-3.0, 1.0))  # fmt: skip
    run = _run.build_run(base, cfg, "r2n", lora=LORA, runtime=tiny_runtime(), lr=2e-3)
    s = _run.periodic_systems(2, seed=33, cell=8.0, grid=2)
    batch = _run.to_batch(s, cfg, "ds_n", n_pack=16, targets=_run.synthetic_targets(s, run.tasks, seed=0, n_pack=16))
    _run.train(run, [batch] * 5, 5)
    final = _run.save(run, str(tmp / "ck"))
    systems = _run.periodic_systems(3, seed=95, cell=8.0, grid=2)
    hp_net, _ = rebuild_train_model(
        final, runtime=tiny_runtime(kernel_precision="six_term", linear_gemm_impl="bf16w"), weights="raw"
    )
    ref = _run.predictions(hp_net.potential, _run.to_batch(systems, cfg, "ds_n", n_pack=16), run.tasks)
    return {"cut": cut_preset, "final": final, "systems": systems, "ref": ref}


def test_the_variant_mode_and_the_plain_merged_file_serve_the_new_slot(new_slot_run, tmp_path):
    final, systems, ref = new_slot_run["final"], new_slot_run["systems"], new_slot_run["ref"]
    out = tmp_path / "variant.safetensors"
    export_finetune_variant(
        final, out, variant="r2n_lora", theory="r2", preset="r2n", name="mytuned", size="50m", weights="raw"
    )
    assert all(v < 1e-6 for v in _rel(_served(_hp(out), "r2n", systems), ref).values())
    plain = tmp_path / "merged_plain.safetensors"
    export_lora_merged(final, plain, name="mytuned", size="50m", weights="raw")
    assert all(v < BAR_FOLD for v in _rel(_served(_hp(plain), None, systems, dataset="ds_n"), ref).values())


def test_the_merged_file_serves_the_new_preset_on_the_new_slot(release, new_slot_run, tmp_path):
    out = tmp_path / "merged.safetensors"
    like = (release, new_slot_run["cut"])
    with pytest.raises(ValueError, match="needs theory"):
        export_lora_merged(new_slot_run["final"], out, name="mytuned", preset="r2n", preset_like=like, weights="raw")
    assert not out.exists()
    export_lora_merged(
        new_slot_run["final"], out, name="mytuned", preset="r2n", preset_like=like, theory="r2", weights="raw"
    )
    model = ChiModel.from_checkpoint(str(out), device="cpu")
    assert sorted(model.config.presets) == ["r2n"] and model.config.presets["r2n"]["slot"] == "r2n"
    assert model.config.presets["r2n"]["datasets"] == ["ds_n"]
    rel = _rel(_served(_hp(out), "r2n", new_slot_run["systems"]), new_slot_run["ref"])
    assert all(v < BAR_FOLD for v in rel.values()), rel


def test_onto_release_grows_the_release_by_the_slot_and_keeps_its_presets(release, new_slot_run, tmp_path):
    systems = new_slot_run["systems"]
    out = tmp_path / "release_plus.safetensors"
    rep = export_lora_onto_release(new_slot_run["final"], release, out, cut_preset=new_slot_run["cut"], variant="r2n_lora",
                                   preset="r2n", theory="r2", name="mytuned", weights="raw")  # fmt: skip
    assert rep.slot == "r2n", rep
    model = ChiModel.from_checkpoint(str(out), device="cpu")
    rel_model = ChiModel.from_checkpoint(release, device="cpu")
    # the record: the release's presets / variants unchanged, one owning variant in the release's own shape, one new preset
    assert set(model.config.presets) == set(rel_model.config.presets) | {"r2n"}
    assert all(model.config.presets[n] == p for n, p in rel_model.config.presets.items())
    assert all(model.config.variants[n] == v for n, v in rel_model.config.variants.items())
    v = model.config.variants["r2n_lora"]
    assert v["slot"] == "r2n" and v["datasets"] == ["ds_n"] and v["lora"] and "owns_slot" not in v, v
    assert model.config.presets["r2n"]["variant"] == "r2n_lora" and model.config.presets["r2n"]["slot"] == "r2n"
    # served: the new preset as the train network; every release preset as the release (the 4-slot stack sums in another order)
    rel = _rel(_served(_hp(out), "r2n", systems), new_slot_run["ref"])
    assert all(x < BAR_FOLD for x in rel.values()), rel
    both = _hp(out)
    for name in sorted(rel_model.config.presets):
        want = _served(_hp(release), name, systems)
        got = _served(both, name, systems)  # one model object: select_preset switches between old and new presets
        assert float((got["energy"] - want["energy"]).abs().max()) < 1e-5, name
        assert float((got["forces"] - want["forces"]).abs().max()) < 1e-5, name
    again = _served(both, "r2n", systems)
    assert all(x < BAR_FOLD for x in _rel(again, new_slot_run["ref"]).values())
    with pytest.raises(ValueError, match="needs theory"):
        export_lora_onto_release(new_slot_run["final"], release, tmp_path / "x.safetensors", cut_preset=new_slot_run["cut"],
                                 variant="v2", preset="r2x", name="mytuned", weights="raw")  # fmt: skip


def test_the_variant_export_takes_the_size_from_the_recorded_release(release, tmp_path):
    # a 1-slot cut carries no release identity: the size of the fine-tune's id comes from training.finetune.base.release
    base = str(tmp_path / "cut.safetensors")
    write_slot_base(release, "pbe", base)
    cfg = _run.extend_with_slot(ChiModel.from_checkpoint(base, device="cpu").config, slot="r2n", dataset="ds_n", group="r2ng",
                                stats=(-3.0, 1.0))  # fmt: skip
    kw = {"lora": LORA, "runtime": tiny_runtime()}
    bare = _run.save(_run.build_run(base, cfg, "r2n", **kw), str(tmp_path / "bare"))
    with pytest.raises(ValueError, match="size= is needed"):
        export_finetune_variant(
            bare, tmp_path / "a.safetensors", variant="v", theory="r2", preset="r2n", name="mytuned", weights="raw"
        )
    rec = _run.save(
        _run.build_run(base, cfg, "r2n", base_release=release, base_preset="pbe", **kw), str(tmp_path / "rec")
    )
    out = tmp_path / "b.safetensors"
    export_finetune_variant(rec, out, variant="v", theory="r2", preset="r2n", name="mytuned", weights="raw")
    size = ChiModel.from_checkpoint(release, device="cpu").config.model_id.split("-")[2]
    assert ChiModel.from_checkpoint(str(out), device="cpu").config.model_id.split("-")[2] == size
