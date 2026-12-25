# SPDX-License-Identifier: Apache-2.0
"""``chi.export.release_slot``: a release file -> the 1-slot fine-tune base of one preset, and its 1-slot root.

On a tiny synthetic release (CPU, torch path): three slots (one whose two datasets share ONE embedding group, one with two groups,
one served by a base preset and by a LoRA variant preset). The cut model serves each preset as the release does; the cut's rows are
the release's rows; the root files carry the cut's numbers; a LoRA trained on a cut exports as one standalone file serving the train
network, and back onto the release as a variant preset (single stage for a plain preset; the two stages combined for a LoRA-served
one, on shared or disjoint modules) with every release preset bitwise unchanged."""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf


pytest.importorskip("nvalchemi")

from nvalchemi_models.models.chi import ChiModel  # noqa: E402
from nvalchemi_models.models.chi._presets import PresetError  # noqa: E402
from nvalchemi_models.models.chi.training import LoRAConfig  # noqa: E402

from chi.export.finetune_variant import (  # noqa: E402
    export_lora_merged,
    export_lora_onto_release,
    rebuild_train_model,
    set_variant_adapters,
)
from chi.export.release_slot import SlotCutError, cut_slot, slot_root_files, write_slot_base  # noqa: E402
from chi.inference.potential import with_precision  # noqa: E402
from tests.finetune._tiny import gradient_heads, slot, tiny_config, tiny_network, tiny_runtime  # noqa: E402
from tests.finetune.lora import _run  # noqa: E402


IDENTITY = {"model_name": "chi", "model_version": "0", "model_id": "chi-0-50m-cons"}
COMMON = {"domain": "periodic", "charge_spin": False, "dispersion": "none"}
VARIANT_LORA = LoRAConfig(rank=2, alpha=4.0, targets=("q_proj", "v_proj"))
LORA = LoRAConfig(rank=2, alpha=4.0)
DATASETS = ["ds_a", "ds_a2", "ds_m", "ds_r1", "ds_r2"]
GROUPS = {"ds_a": "pbe", "ds_a2": "pbe", "ds_m": "omol", "ds_r1": "r2a", "ds_r2": "r2b"}
PRESETS = ("pbe", "omol_base", "omol", "r2a", "r2b")
PRESET_DATASET = {"pbe": "ds_a", "omol_base": "ds_m", "omol": "ds_m", "r2a": "ds_r1", "r2b": "ds_r2"}


def _slot2(tag, dss, means):
    s = slot(tag, dss[0], mean=means[0], std=1.0 + means[0] / 10)
    s["datasets"] = list(dss)
    for d, m in zip(dss[1:], means[1:], strict=True):
        s["energy_normalizer"]["dataset_stats"][d] = {"mean": m, "std": 1.0 + m / 10}
    s["energy_element_references"] = {
        "default_dataset": dss[0],
        "dataset_element_references": {d: [0.1 * (i + 1) * z for z in range(20)] for i, d in enumerate(dss)},
    }
    return s


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("release")
    heads = gradient_heads(
        [
            _slot2("pbe", ["ds_a", "ds_a2"], [1.5, 1.25]),
            _slot2("omega", ["ds_m"], [-0.5]),
            _slot2("r2", ["ds_r1", "ds_r2"], [2.0, 3.0]),
        ]
    )
    presets = {
        "pbe": {
            "slot": "pbe",
            "datasets": ["ds_a", "ds_a2"],
            "embedding_group": "pbe",
            "theory": "pbe",
            "variant": None,
        },
        "omol_base": {
            "slot": "omega",
            "datasets": ["ds_m"],
            "embedding_group": "omol",
            "theory": "wb97",
            "variant": None,
        },
        "omol": {
            "slot": "omega",
            "datasets": ["ds_m"],
            "embedding_group": "omol",
            "theory": "wb97",
            "variant": "omol_lora",
        },
        "r2a": {"slot": "r2", "datasets": ["ds_r1"], "embedding_group": "r2a", "theory": "r2scan", "variant": None},
        "r2b": {"slot": "r2", "datasets": ["ds_r2"], "embedding_group": "r2b", "theory": "r2scan", "variant": None},
    }
    variants = {
        "omol_lora": {"lora": VARIANT_LORA.spec(), "slot": "omega", "datasets": [], "embedding_group": None, "sha256": None,
                      "trained": "", "eval": "", "owns_slot": False},
    }  # fmt: skip
    cfg = tiny_config(heads, DATASETS, dataset_embedding_groups=GROUPS, format_version=2,
                      presets={k: {**v, **COMMON} for k, v in presets.items()}, variants=variants, **IDENTITY)  # fmt: skip
    net = tiny_network(cfg, seed=5)
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n.startswith("heads.") or "dataset_embedding" in n:
                p.normal_(0.0, 0.2)
    model = ChiModel(cfg, device="cpu")
    model.potential.load_state_dict(net.state_dict())
    g = torch.Generator().manual_seed(7)
    set_variant_adapters(
        model,
        "omol_lora",
        {k: torch.randn(v.shape, generator=g) * 0.05 for k, v in model.variants.adapters("omol_lora").items()},
    )
    path = tmp / "release.safetensors"
    model.save_checkpoint(path)
    return str(path)


def _hp(path: str) -> ChiModel:
    return with_precision(ChiModel.from_checkpoint(path, device="cpu"), True)


@pytest.mark.parametrize("preset", PRESETS)
def test_the_cut_serves_the_preset(release, tmp_path, preset):
    out = str(tmp_path / f"{preset}.safetensors")
    info = write_slot_base(release, preset, out)
    cut = ChiModel.from_checkpoint(out, device="cpu")
    assert len(cut.config.heads["grad_stack"]["slots"]) == 1 and not cut.config.presets and not cut.config.variants
    assert info["folded_variant"] == ("omol_lora" if preset == "omol" else None)
    systems = _run.periodic_systems(3, seed=41, cell=8.0, grid=2)
    want = _run.served(_hp(release), preset, systems, "cpu", backend="torch")
    got = _run.served(with_precision(cut, True), None, systems, "cpu", backend="torch", dataset=PRESET_DATASET[preset])
    # fp32: the 1-slot head stack sums in another order than the full one
    assert float((got["energy"] - want["energy"]).abs().max()) < 1e-5
    assert float((got["forces"] - want["forces"]).abs().max()) < 1e-5


def test_the_lora_preset_is_folded_and_the_base_preset_is_not(release, tmp_path):
    folded, _, _ = cut_slot(release, "omol")
    plain, _, _ = cut_slot(release, "omol_base")
    q = [k for k in folded if k.endswith("q_proj.weight")]
    o = [k for k in folded if k.endswith("o_proj.weight")]
    assert q and all(not torch.equal(folded[k], plain[k]) for k in q)
    assert all(torch.equal(folded[k], plain[k]) for k in o)  # o_proj is not a target of the variant


def test_single_group_slot_keeps_its_trained_row(release):
    state, cfg, info = cut_slot(release, "pbe")
    assert cfg.get("dataset_embedding_single_group") is True and info["embedding_groups"] == ["pbe"]
    full = ChiModel.from_checkpoint(release, device="cpu").potential.state_dict()
    key = next(k for k in state if k.endswith("dataset_embedding.weight"))
    groups = sorted(set(GROUPS.values()))
    assert torch.equal(state[key][0], full[key][groups.index("pbe")])
    _, cfg2, _ = cut_slot(release, "r2a")
    assert not cfg2.get("dataset_embedding_single_group")  # two groups: the table builds anyway


def test_the_cut_rows_are_the_release_rows(release):
    full = ChiModel.from_checkpoint(release, device="cpu").potential.state_dict()
    state, cfg, info = cut_slot(release, "r2b")
    assert info["slot_index_in_release"] == 2 and cfg["dataset_list"] == ["ds_r1", "ds_r2"]
    names = sorted(DATASETS)
    for k, v in state.items():
        leaf = k.rsplit(".", 1)[-1]
        if leaf in ("gate_W", "up_W", "down_W", "down_b", "coefficients"):
            assert torch.equal(v[0], full[k][2]), k
        elif leaf in ("mean_table", "rmsd_table", "refs_table"):
            for j, d in enumerate(["ds_r1", "ds_r2"]):
                assert torch.equal(v[0, j], full[k][2, names.index(d)]), k
        elif not k.endswith("dataset_embedding.weight"):
            assert torch.equal(v, full[k]), k


def test_refusals(release, tmp_path):
    with pytest.raises(SlotCutError, match="unknown preset"):
        cut_slot(release, "nope")
    with pytest.raises(SlotCutError, match="release checkpoint file"):
        cut_slot(str(tmp_path), "pbe")
    plain = str(tmp_path / "plain.safetensors")
    write_slot_base(release, "pbe", plain)
    with pytest.raises(SlotCutError, match="not a release file"):
        cut_slot(plain, "pbe")


@pytest.mark.parametrize("preset", ("pbe", "omol"))
def test_the_root_files_carry_the_cut_rows(release, preset):
    state, cfg, info = cut_slot(release, preset)
    files = slot_root_files(state, info, "lora_1slot_x")
    sup = OmegaConf.create(files["supervision/lora_1slot_x.yaml"].split("\n", 1)[1])
    root = OmegaConf.create(files["lora_1slot_x.yaml"])
    (group,) = sup.groups
    e = group.outputs.energy
    key = next(k for k in state if k.endswith("energy_transform.normalizer.mean_table"))
    for i, d in enumerate(info["datasets"]):
        assert e.normalizer.stats[d].mean == float(state[key][0, i])
        refs = state[next(k for k in state if k.endswith("element_references.refs_table"))][0, i]
        assert list(e.element_refs.refs[d]) == [float(x) for x in refs.tolist()]
    assert group.name == info["slot"] and root.training.finetune.new_slot.into == info["slot"]
    assert list(root.data.dataset_order) == DATASETS
    assert root.model.hidden_size == cfg["hidden_size"] and root.model.direct_forces is False
    # tuples (head-group selections, cutoff caps) are YAML lists, never their repr
    assert "'(" not in files["lora_1slot_x.yaml"]
    for d, v in (info["head_group_datasets"] or {}).items():
        assert list(root.model.head_group_datasets[d]) == list(v)
    # every model key of the generated root is a model-group key or a ChiConfig field (a key nothing reads is a dead setting)
    from nvalchemi_models.models.chi import ChiConfig

    from tests.config import resolve_root

    known = set(resolve_root("commonchem_gradft_high_precision").model) | set(ChiConfig.model_fields)
    assert not set(root.model) - known, sorted(set(root.model) - known)


def test_freed_datasets_leave_the_root_and_a_new_slot_takes_the_name(release):
    """``free_datasets``: a release dataset served by another slot leaves the root's dataset list and embedding map, so a new slot
    of the fine-tune trains on a dataset of that name; the cut's own datasets and unknown names are refused."""
    state, _, info = cut_slot(release, "pbe")
    root = OmegaConf.create(slot_root_files(state, info, "x", free_datasets=("ds_r1",))["x.yaml"])
    assert list(root.data.dataset_order) == [d for d in DATASETS if d != "ds_r1"]
    assert "ds_r1" not in root.data.dataset_embedding_groups and root.data.dataset_embedding_groups.ds_r2 == "r2b"
    from chi.config.finetune import extend_run_config_for_finetune

    root.training.finetune.new_slot = {"name": "r2new", "datasets": ["ds_r1"], "stats": {"ds_r1": {"mean": 0.0, "std": 1.0}},
                                       "embedding_group": "r2new", "periodic": True}  # fmt: skip
    root.supervision = OmegaConf.create(slot_root_files(state, info, "x")["supervision/x.yaml"].split("\n", 1)[1])
    assert extend_run_config_for_finetune(root)
    assert list(root.data.dataset_order)[-1] == "ds_r1" and root.data.dataset_embedding_groups.ds_r1 == "r2new"
    with pytest.raises(SlotCutError, match="cannot be freed"):
        slot_root_files(state, info, "x", free_datasets=("ds_a",))
    with pytest.raises(SlotCutError, match="not datasets of the release"):
        slot_root_files(state, info, "x", free_datasets=("nope",))


def test_a_lora_on_the_cut_exports_as_one_standalone_file(release, tmp_path):
    base = str(tmp_path / "omol_slot.safetensors")
    write_slot_base(release, "omol", base)
    cfg = _run.same_namespace(ChiModel.from_checkpoint(base, device="cpu").config)
    run = _run.build_run(base, cfg, "omega", lora=LORA, runtime=tiny_runtime(), lr=2e-3, into="omega")
    s = _run.periodic_systems(2, seed=21, cell=8.0, grid=2)
    batch = _run.to_batch(s, cfg, "ds_m", n_pack=16, targets=_run.synthetic_targets(s, run.tasks, seed=0, n_pack=16))
    _run.train(run, [batch] * 4, 4)
    final = _run.save(run, str(tmp_path / "ck"))
    out = str(tmp_path / "tuned.safetensors")
    rep = export_lora_merged(
        final, out, name="mytuned", size="50m", weights="raw"
    )  # the cut carries no identity: the size is given
    assert rep.adapters == len(LORA.targets) * cfg.num_hidden_layers and rep.slots == ["omega"]
    systems = _run.periodic_systems(3, seed=98, cell=8.0, grid=2)
    hp_net, _ = rebuild_train_model(
        final, runtime=tiny_runtime(kernel_precision="six_term", linear_gemm_impl="bf16w"), weights="raw"
    )
    ref = _run.predictions(hp_net.potential, _run.to_batch(systems, cfg, "ds_m", n_pack=16), run.tasks)
    got = _run.served(_hp(out), None, systems, "cpu", backend="torch", dataset="ds_m")
    for kind in ("energy", "forces"):
        assert float((got[kind] - ref[kind]).abs().max() / ref[kind].abs().max()) < 1e-5, (
            kind
        )  # fp32: the folded weight rounds once, the parametrized forward adds in fp32 each call
    untuned = _run.served(_hp(base), None, systems, "cpu", backend="torch", dataset="ds_m")
    assert not torch.equal(got["energy"], untuned["energy"])  # the adapter moved the served energy
    # the same file with ONE plain preset (a copy of the preset the base was cut for): served by name, the same numbers; every other
    # preset name raises, listing what the file serves
    named = str(tmp_path / "tuned_named.safetensors")
    rep = export_lora_merged(
        final, named, name="mytuned", preset="omol-ft", preset_like=(release, "omol"), weights="raw"
    )
    model = ChiModel.from_checkpoint(named, device="cpu")
    assert sorted(model.config.presets) == ["omol-ft"] and not model.config.variants
    # its own identity, never the release's (the size / kind from the release's model_id); the release's identity is in the lines only
    assert (model.config.model_id, model.config.model_name, model.config.model_version) == (
        "mytuned-0-50m-cons",
        "mytuned",
        "0",
    )
    assert rep.base_model_id == "chi-0-50m-cons" and any("chi-0-50m-cons" in line for line in rep.lines)
    with pytest.raises(ValueError, match="is the base release's"):
        export_lora_merged(
            final,
            str(tmp_path / "same.safetensors"),
            name="chi",
            preset="omol-ft",
            preset_like=(release, "omol"),
            weights="raw",
        )
    with pytest.raises(Exception, match="model_id"):
        export_lora_merged(
            final,
            str(tmp_path / "bad.safetensors"),
            name="My-Tuned",
            preset="omol-ft",
            preset_like=(release, "omol"),
            weights="raw",
        )
    assert model.config.presets["omol-ft"]["variant"] is None and model.config.presets["omol-ft"]["datasets"] == [
        "ds_m"
    ]
    by_name = _run.served(_hp(named), "omol-ft", systems, "cpu", backend="torch")
    assert all(torch.equal(by_name[k], got[k]) for k in ("energy", "forces"))
    for dropped in PRESETS:
        with pytest.raises(PresetError, match="omol-ft"):
            ChiModel.from_checkpoint(named, device="cpu").select_preset(dropped)
    # format 1: no preset to select (a clear refusal), served by dataset NAME
    with pytest.raises(PresetError, match="no presets"):
        ChiModel.from_checkpoint(out, device="cpu").select_preset("omol")
    with pytest.raises(ValueError, match="unknown dataset"):
        _run.served(_hp(out), None, systems, "cpu", backend="torch", dataset="omol")


def model_id_of(path: str) -> str:
    return ChiModel.from_checkpoint(path, device="cpu").config.model_id


def _train_on_cut(release, tmp_path, preset, slot_name, dataset, lora):
    base = str(tmp_path / f"{preset}_slot.safetensors")
    write_slot_base(release, preset, base)
    cfg = _run.same_namespace(ChiModel.from_checkpoint(base, device="cpu").config)
    run = _run.build_run(base, cfg, slot_name, lora=lora, runtime=tiny_runtime(), lr=2e-3, into=slot_name)
    s = _run.periodic_systems(2, seed=23, cell=8.0, grid=2)
    batch = _run.to_batch(s, cfg, dataset, n_pack=16, targets=_run.synthetic_targets(s, run.tasks, seed=0, n_pack=16))
    _run.train(run, [batch] * 4, 4)
    return _run.save(run, str(tmp_path / f"ck_{preset}")), cfg, run


@pytest.mark.parametrize(
    ("preset", "slot_name", "dataset", "lora", "how"),
    [
        ("pbe", "pbe", "ds_a", LORA, "single"),
        ("omol", "omega", "ds_m", LORA, "stacked"),  # the fine-tune adapts q / v too: shared with the shipped variant
        ("omol", "omega", "ds_m", LoRAConfig(rank=2, alpha=4.0, targets=("o_proj", "up_proj")), "combine"),
    ],
)
def test_a_lora_on_the_cut_exports_back_onto_the_release(release, tmp_path, preset, slot_name, dataset, lora, how):
    final, cfg, run = _train_on_cut(release, tmp_path, preset, slot_name, dataset, lora)
    out = str(tmp_path / "release_plus.safetensors")
    rep = export_lora_onto_release(
        final, release, out, cut_preset=preset, variant="ft_lora", preset=f"{preset}-ft", name="mytuned", weights="raw"
    )
    assert rep.combined == how
    # its own identity; the base release's id + file sha256 in the new variant's trained text; every release variant unchanged
    assert (
        model_id_of(out) == "mytuned-0-50m-cons" != IDENTITY["model_id"] and rep.base_model_id == IDENTITY["model_id"]
    )
    trained = ChiModel.from_checkpoint(out, device="cpu").config.variants["ft_lora"]["trained"]
    assert IDENTITY["model_id"] in trained and "sha256" in trained
    with pytest.raises(ValueError, match="is the base release's"):
        export_lora_onto_release(
            final,
            release,
            str(tmp_path / "same.safetensors"),
            cut_preset=preset,
            variant="v2",
            preset="p2",
            name="chi",
            weights="raw",
        )
    model = ChiModel.from_checkpoint(out, device="cpu")
    assert model.config.presets[f"{preset}-ft"]["variant"] == "ft_lora"
    assert model.config.variants["ft_lora"]["owns_slot"] is False
    systems = _run.periodic_systems(3, seed=99, cell=8.0, grid=2)
    hp_net, _ = rebuild_train_model(
        final, runtime=tiny_runtime(kernel_precision="six_term", linear_gemm_impl="bf16w"), weights="raw"
    )
    ref = _run.predictions(hp_net.potential, _run.to_batch(systems, cfg, dataset, n_pack=16), run.tasks)
    got = _run.served(_hp(out), f"{preset}-ft", systems, "cpu", backend="torch")
    for kind in ("energy", "forces"):
        # dev's fp32 tolerance (1e-5 relative): the full head stack and the 1-slot one sum in another order, and the served variant
        # folds the adapter into the weights (one fp32 rounding); measured 3e-6 (E) / 4e-6 (F) relative here
        rel = float((got[kind] - ref[kind]).abs().max() / ref[kind].abs().max())
        print(f"export back [{how}] {kind}: max rel {rel:.3e}")
        assert rel < 1e-5, (kind, rel)
    for name in PRESETS:  # every release preset serves bitwise as before
        a = _run.served(_hp(out), name, systems, "cpu", backend="torch")
        b = _run.served(_hp(release), name, systems, "cpu", backend="torch")
        assert all(torch.equal(a[k], b[k]) for k in ("energy", "forces")), name
    untuned = _run.served(_hp(release), preset, systems, "cpu", backend="torch")
    assert not torch.equal(got["energy"], untuned["energy"])


def test_export_back_refuses_another_cut(release, tmp_path):
    final, _, _ = _train_on_cut(release, tmp_path, "pbe", "pbe", "ds_a", LORA)
    with pytest.raises(ValueError, match="is not the cut of preset"):
        export_lora_onto_release(
            final,
            release,
            str(tmp_path / "x.safetensors"),
            cut_preset="omol_base",
            variant="v",
            preset="p",
            name="mytuned",
            weights="raw",
        )


def test_cut_script_reports_a_preset_the_model_refuses(release, tmp_path, monkeypatch, capsys):
    """A preset error of the model package (here: an unavailable dispersion) exits 2 with the message and the file's presets."""
    import importlib.util
    from pathlib import Path

    from nvalchemi_models.models.chi import _presets

    def refuse(cfg, name):
        raise PresetError(f"preset {name!r}: dispersion 'd3' is not available in this release")

    monkeypatch.setattr(_presets, "resolve_preset", refuse)
    script = Path(__file__).resolve().parents[2] / "scripts" / "cut_release_slot.py"
    spec = importlib.util.spec_from_file_location("cut_release_slot", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main([release, "pbe", str(tmp_path / "out.safetensors")]) == 2
    err = capsys.readouterr().err
    assert "error: preset 'pbe': dispersion 'd3' is not available" in err
    assert "presets of this file: omol, omol_base, pbe, r2a, r2b" in err


def test_a_student_restricted_to_its_dataset_serves_it_with_no_arguments(release, tmp_path):
    """``restrict_to_dataset``: the file the on-policy trainer exports for a student trained on ds_a2 (id 1 of its slot's two datasets)
    serves ds_a2 through ``ChiPotential.from_checkpoint(path)`` with no arguments, and through the ASE calculator the docs page uses."""
    import numpy as np
    from ase import Atoms

    from chi.export.release_slot import restrict_to_dataset
    from chi.inference.ase_calculator import ChiCalculator
    from chi.inference.potential import ChiPotential

    cut_file, student = str(tmp_path / "cut.safetensors"), str(tmp_path / "student.safetensors")
    write_slot_base(release, "pbe", cut_file)
    restrict_to_dataset(cut_file, "ds_a2", student)
    restricted = ChiModel.from_checkpoint(student, device="cpu")
    assert list(restricted.config.dataset_list) == ["ds_a2"] and not restricted.config.presets
    systems = _run.periodic_systems(3, seed=41, cell=8.0, grid=2)
    cut = with_precision(ChiModel.from_checkpoint(cut_file, device="cpu"), True)
    want = _run.served(cut, None, systems, "cpu", backend="torch", dataset="ds_a2")
    other = _run.served(cut, None, systems, "cpu", backend="torch", dataset="ds_a")
    assert (
        float((other["energy"] - want["energy"]).abs().max()) > 1e-3
    )  # the two datasets differ: a wrong id would show
    got = _run.served(with_precision(restricted, True), None, systems, "cpu", backend="torch")
    assert float((got["energy"] - want["energy"]).abs().max()) < 1e-5
    assert float((got["forces"] - want["forces"]).abs().max()) < 1e-5
    # the user's path: from_checkpoint with no arguments, then the ASE calculator, on the same first system
    sys0 = systems[0]
    atoms = Atoms(
        numbers=sys0.atomic_numbers.numpy(),
        positions=sys0.positions.double().numpy(),
        cell=sys0.cell.double().numpy(),
        pbc=True,
    )
    atoms.calc = ChiCalculator(
        ChiPotential.from_checkpoint(student, device="cpu", backend="torch", high_precision=True)
    )
    n0 = len(atoms)
    assert float(np.abs(atoms.get_forces() - want["forces"][:n0].numpy()).max()) < 1e-4
