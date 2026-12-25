# SPDX-License-Identifier: Apache-2.0
"""The served teacher's ``dataset_id``: the datapath numbers the datasets by ``sorted(data.dataset_order)`` of the run, the served model
by its own ``sorted(dataset_list)``. The teacher-label path translates by name once, in ``ChiToolkitModel`` (``dataset_names``); the
on-policy scorer translates its own structures' ids and takes the pass-through view (``ChiToolkitModel.raw()``), and refuses a teacher
that translates already (a double map)."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
from torch import nn


pytest.importorskip("nvalchemi")
pytest.importorskip("nvalchemi_models")

from nvalchemi.data import AtomicData, Batch  # noqa: E402

from chi.inference.toolkit import ChiToolkitModel, dataset_index_table  # noqa: E402


# the teacher's sorted(dataset_list) and a run's sorted(data.dataset_order) that number the same datasets differently (the 1.5b-cons
# release and the gradft mixture: omat_rattled_pbe is 13 for the teacher and 11 for the run, whose 11th teacher name is odac)
TEACHER = sorted(
    ["odac", "oc20_id", "omat_aimd_pbe", "omat_rattled_pbe", "omc", "omol_relax", "omol_elytes", "zz_teacher_only"]
)
RUN = sorted(["odac", "omat_rattled_pbe", "omc", "omol_relax"])


class _Net(nn.Module):
    def __init__(self, names):
        super().__init__()
        self.potential = SimpleNamespace(config=SimpleNamespace(dataset_list=list(names)))


class _StubPotential:
    """The attributes ``ChiToolkitModel`` (and ``build_on_policy``) read from a served potential; ``predict`` records the mapping."""

    device = torch.device("cpu")
    outputs = frozenset({"energy", "forces"})

    def __init__(self, names=TEACHER):
        self.model = _Net(names)
        self.dataset_names = sorted(set(names))
        self.maps: list[dict[str, torch.Tensor]] = []

    def predict(self, mapping, outputs=("energy", "forces")):
        self.maps.append(mapping)
        b = int(mapping["batch_ptr"].numel()) - 1
        return {"energy": torch.zeros(b, 1), "forces": torch.zeros(mapping["positions"].shape[0], 3)}


def _batch(ids: list[int]) -> Batch:
    data = []
    for i in ids:
        d = AtomicData(positions=torch.rand(2, 3), atomic_numbers=torch.tensor([1, 8]))
        d.add_system_property("dataset_id", torch.tensor([i], dtype=torch.long))
        data.append(d)
    return Batch.from_data_list(data, device="cpu")


def test_the_run_ids_are_translated_by_name():
    stub = _StubPotential()
    teacher = ChiToolkitModel(stub, dataset_names=RUN)
    with torch.no_grad():
        teacher(_batch([RUN.index("omat_rattled_pbe"), RUN.index("omc"), RUN.index("omol_relax")]))
    got = stub.maps[-1]["dataset_index"].tolist()
    assert got == [TEACHER.index("omat_rattled_pbe"), TEACHER.index("omc"), TEACHER.index("omol_relax")]
    # the defect: the run's id of omat_rattled_pbe, read in the teacher's numbering, names another dataset
    assert TEACHER[RUN.index("omat_rattled_pbe")] != "omat_rattled_pbe"


def test_a_run_dataset_the_teacher_lacks_raises_at_construction():
    with pytest.raises(ValueError, match="not_a_teacher_dataset"):
        ChiToolkitModel(_StubPotential(), dataset_names=[*RUN, "not_a_teacher_dataset"])
    with pytest.raises(ValueError, match="not_a_teacher_dataset"):
        dataset_index_table(["not_a_teacher_dataset"], TEACHER)


def test_a_one_slot_teacher_serves_the_run_datasets_it_has():
    # a format-1 teacher with fewer datasets than the run's dataset_order: only the trained / validated ones are required at the load,
    # another dataset it lacks raises at the call that carries it
    stub = _StubPotential(names=["omol_relax"])
    teacher = ChiToolkitModel(stub, dataset_names=RUN, required_datasets=["omol_relax"])
    with torch.no_grad():
        teacher(_batch([RUN.index("omol_relax")]))
        assert stub.maps[-1]["dataset_index"].tolist() == [0]
        with pytest.raises(ValueError, match="not a dataset of the served model"):
            teacher(_batch([RUN.index("omc")]))
    with pytest.raises(ValueError, match="omc"):
        ChiToolkitModel(stub, dataset_names=RUN, required_datasets=["omol_relax", "omc"])


def test_the_required_datasets_are_the_train_and_val_mixtures():
    from omegaconf import OmegaConf

    from chi.distill.distill import mixture_datasets

    cfg = OmegaConf.create(
        {"data": {"train": {"sampling": {"entries": [{"dataset": "omc"}, {"dataset": "omol_relax"}]}},
                  "val": {"sampling": {"entries": [{"dataset": "omat_rattled_pbe", "split": "val"}]}}}}
    )  # fmt: skip
    assert mixture_datasets(cfg) == ["omat_rattled_pbe", "omc", "omol_relax"]


def test_an_id_outside_the_run_names_raises():
    teacher = ChiToolkitModel(_StubPotential(), dataset_names=RUN)
    with torch.no_grad(), pytest.raises(ValueError, match="outside"):
        teacher(_batch([len(RUN)]))


def test_raw_passes_the_ids_through_over_the_same_potential():
    stub = _StubPotential()
    teacher = ChiToolkitModel(stub, dataset_names=RUN)
    raw = teacher.raw()
    assert raw.potential is stub and raw.dataset_index_of is None and teacher.dataset_index_of is not None
    with torch.no_grad():
        raw(_batch([TEACHER.index("omat_rattled_pbe")]))
    assert stub.maps[-1]["dataset_index"].tolist() == [TEACHER.index("omat_rattled_pbe")]
    # a drop-in for the on-policy scorer's wrapper: what build_on_policy and BitsTeacher read
    from chi.distill.distill import EnergyBitsTeacher

    assert raw.potential.model.potential.config.dataset_list == TEACHER
    assert "energy" in raw.model_config.outputs
    EnergyBitsTeacher(raw)


def test_without_names_the_ids_pass_through():
    stub = _StubPotential()
    with torch.no_grad():
        ChiToolkitModel(stub)(_batch([3]))
    assert stub.maps[-1]["dataset_index"].tolist() == [3]


def test_main_translates_the_strategy_teacher_once_and_hands_on_policy_the_raw_view():
    from chi.distill import distill
    from chi.trainers.toolkit import main as toolkit_main

    src = inspect.getsource(toolkit_main.main)
    assert "dataset_names=sorted(set(run_cfg.data.dataset_order))" in src
    assert "required_datasets=mixture_datasets(run_cfg)" in src
    assert "teacher.raw()" in src
    assert "dataset_names=dataset_names, required_datasets=required_datasets" in inspect.getsource(
        distill.load_teacher
    )


def test_on_policy_refuses_a_teacher_that_translates_already(tmp_path):
    from chi.distill.on_policy import OnPolicyConfigError, OnPolicySettings, build_on_policy

    student = SimpleNamespace(potential=SimpleNamespace(config=SimpleNamespace(dataset_list=["omol_relax"])))
    translating = ChiToolkitModel(_StubPotential(), dataset_names=RUN)
    with pytest.raises(OnPolicyConfigError, match="raw"):
        build_on_policy(
            OnPolicySettings(dataset="omol_relax"),
            student,
            translating,
            device=torch.device("cpu"),
            workdir=str(tmp_path),
        )
    # the pass-through view gets past the guard (the fakes then stop the build further on, at the structures)
    try:
        build_on_policy(
            OnPolicySettings(dataset="omol_relax"),
            student,
            translating.raw(),
            device=torch.device("cpu"),
            workdir=str(tmp_path),
        )
    except OnPolicyConfigError as exc:
        assert "raw" not in str(exc)
    except Exception:  # noqa: BLE001, S110 -- anything past the guard is outside this test
        pass
