# SPDX-License-Identifier: Apache-2.0
"""``ChiPotential.predict`` above the single-call limit: routing, the memory rule and the refusals (CPU, stub predictors)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("nvalchemi_models")

from nvalchemi_models.potentials import PotentialRequest  # noqa: E402

from chi.inference import large_system as ls  # noqa: E402
from chi.inference.potential import ChiPotential, SystemInput, _slice_mapping, systems_to_mapping  # noqa: E402


SHIPPED = {"50m": (768, 6), "150m": (1024, 8), "500m": (1280, 12), "1.5b": (2048, 20)}


def _model(hidden, layers):
    return SimpleNamespace(
        potential=SimpleNamespace(config=SimpleNamespace(hidden_size=hidden, num_hidden_layers=layers))
    )


def test_every_shipped_size_has_a_memory_row():
    for name, key in SHIPPED.items():
        assert key in ls.MEMORY_TABLE, name
    assert (2048, 20) in ls.DIRECT_ROWS  # the direct 1.5b


def test_the_cheapest_way_that_fits_is_taken():
    m = _model(*SHIPPED["1.5b"])
    kw = {"gradient": True, "free_host_gib": 2000.0}
    assert ls.plan_route(m, 500_000, free_gpu_gib=277.0, **kw) == "plain"  # 114 GiB
    assert ls.plan_route(m, 1_500_000, free_gpu_gib=277.0, **kw) == "lean"  # 342 plain, 183 lean
    assert ls.plan_route(m, 4_000_000, free_gpu_gib=277.0, **kw) == "spill"
    with pytest.raises(ls.LargeSystemRefused) as e:
        ls.plan_route(m, 12_000_000, free_gpu_gib=277.0, **kw)
    assert e.value.code == "too_large"


def test_spill_needs_the_host_bytes():
    m = _model(*SHIPPED["1.5b"])
    with pytest.raises(ls.LargeSystemRefused):
        ls.plan_route(m, 4_000_000, gradient=True, free_gpu_gib=277.0, free_host_gib=100.0)


def test_a_direct_model_plans_plain_at_20m_on_277_gib():
    """Measured peak of the direct 1.5b at 20M atoms: Cu 221 GiB, water 254 GiB. The table predicts 260 GiB: above 0.9 x free, below free,
    so the call is tried."""
    m = _model(*SHIPPED["1.5b"])
    kw = {"gradient": False, "free_gpu_gib": 277.0, "free_host_gib": 0.0}
    assert ls.plan_route(m, 20_000_000, **kw) == "plain"
    with pytest.raises(ls.LargeSystemRefused):
        ls.plan_route(m, 22_000_000, **kw)  # 286 GiB predicted


def test_10m_conservative_1p5b_is_tried_with_the_host_way():
    """Measured: 263.7 GiB allocated (274.6 reserved) of 277 at 10M atoms, 770 GiB pinned host."""
    m = _model(*SHIPPED["1.5b"])
    assert ls.plan_route(m, 10_000_000, gradient=True, free_gpu_gib=277.0, free_host_gib=2000.0) == "spill"
    # the host bytes (775 GiB) of the 10M point are above 0.85 x 864 GiB MemAvailable but under it: tried
    assert ls.plan_route(m, 10_000_000, gradient=True, free_gpu_gib=277.0, free_host_gib=864.0) == "spill"
    with pytest.raises(ls.LargeSystemRefused):
        ls.plan_route(m, 10_000_000, gradient=True, free_gpu_gib=277.0, free_host_gib=500.0)


def test_the_refusal_names_the_remedies_not_the_memory_ways():
    with pytest.raises(ls.LargeSystemRefused) as e:
        ls.plan_route(_model(*SHIPPED["1.5b"]), 50_000_000, gradient=True, free_gpu_gib=277.0, free_host_gib=2000.0)
    msg = str(e.value).lower()
    assert "50,000,000 atoms" in msg and "2048-wide" in msg and "direct-force model" in msg and "several gpus" in msg
    for word in ("offload", "tier", "spill", "lean", "checkpoint"):
        assert word not in msg


def _mapping(counts):
    n = sum(counts)
    ptr = [0]
    for c in counts:
        ptr.append(ptr[-1] + c)
    return {
        "atomic_numbers": torch.arange(n, dtype=torch.int32),
        "positions": torch.arange(3 * n, dtype=torch.float32).reshape(n, 3),
        "batch_idx": torch.repeat_interleave(torch.arange(len(counts), dtype=torch.int32), torch.tensor(counts)),
        "batch_ptr": torch.tensor(ptr, dtype=torch.int32),
        "cell": torch.eye(3).repeat(len(counts), 1, 1),
        "pbc": torch.ones(len(counts), 3, dtype=torch.bool),
    }


def test_slice_mapping_renumbers_the_systems():
    m = _mapping([3, 4, 5])
    s = _slice_mapping(m, m["batch_ptr"].tolist(), 1, 3)
    assert s["batch_ptr"].tolist() == [0, 4, 9] and s["batch_idx"].tolist() == [0] * 4 + [1] * 5
    assert s["atomic_numbers"].tolist() == list(range(3, 12)) and s["cell"].shape[0] == 2


class _Single:
    """Stand-in single-call predictor: energy = sum of the atomic numbers, forces = positions."""

    def __call__(self, mapping):
        b = mapping["batch_ptr"].numel() - 1
        e = torch.stack([mapping["atomic_numbers"][mapping["batch_idx"] == k].double().sum() for k in range(b)])
        return {"energy": e.reshape(b, 1), "forces": mapping["positions"].clone(), "stress": torch.zeros(b, 3, 3)}


class _Server:
    calls: list[int] = []

    def predict_system(self, pos, z, cell, pbc, ds, charge, spin, *, want_stress):
        self.calls.append(int(pos.shape[0]))
        return z.double().sum(), pos.clone(), torch.ones(3, 3) if want_stress else None

    def release(self):  # the server's process group (none here)
        pass


def _potential(monkeypatch, limit=10, backend="cute"):
    monkeypatch.setattr(ls, "SINGLE_CALL_MAX_ATOMS", limit)
    p = ChiPotential.__new__(ChiPotential)
    p.backend, p.dispersion, p._large, p._addback = backend, "none", _Server(), None
    p.model = SimpleNamespace(spec=SimpleNamespace(outputs=frozenset({"energy", "forces", "stress"})))
    p._predictors = {frozenset({"energy", "forces", "stress"}): _Single(), frozenset({"energy", "forces"}): _Single()}
    p._execution = object()  # the stub predictors are in place
    p._single_call_limit = lambda: limit
    return p


def test_a_mixed_mapping_comes_back_in_the_callers_order(monkeypatch):
    p = _potential(monkeypatch)
    _Server.calls = []
    m = _mapping([4, 25, 3, 5, 30])
    out = p.predict(m, ("energy", "forces", "stress"))
    assert _Server.calls == [25, 30]  # the large ones, one at a time
    want = [float(m["atomic_numbers"][m["batch_idx"] == k].double().sum()) for k in range(5)]
    assert out["energy"].reshape(-1).tolist() == want
    assert torch.equal(out["forces"], m["positions"])  # caller order, no atom moved
    assert out["stress"].shape == (5, 3, 3)


def test_the_torch_backend_refuses_above_the_limit(monkeypatch):
    p = _potential(monkeypatch, backend="torch")
    with pytest.raises(ls.LargeSystemRefused) as e:
        p.predict(_mapping([25]), ("energy", "forces"))
    assert e.value.code == "no_gpu_backend"


def test_small_systems_that_pack_above_the_limit_run_in_runs(monkeypatch):
    p = _potential(monkeypatch)
    seen: list[int] = []

    class _Rec(_Single):
        def __call__(self, mapping):
            seen.append(int(mapping["positions"].shape[0]))
            return super().__call__(mapping)

    p._predictors = {k: _Rec() for k in p._predictors}
    _Server.calls = []
    m = _mapping([6, 6, 6, 3])  # 21 atoms, none above the limit of 10
    out = p.predict(m, ("energy", "forces"))
    assert _Server.calls == [] and max(seen) <= 10 and sum(seen) == 21 and len(seen) >= 3
    want = [float(m["atomic_numbers"][m["batch_idx"] == k].double().sum()) for k in range(4)]
    assert out["energy"].reshape(-1).tolist() == want
    assert torch.equal(out["forces"], m["positions"])


def test_the_torch_backend_keeps_small_systems_in_one_call(monkeypatch):
    p = _potential(monkeypatch, backend="torch")
    out = p.predict(_mapping([6, 6, 6]), ("energy", "forces"))
    assert out["energy"].shape == (3, 1)


def test_a_large_call_frees_the_single_calls_execution_first(monkeypatch):
    p = _potential(monkeypatch)
    monkeypatch.setattr(ChiPotential, "device", property(lambda self: torch.device("cpu")))
    p._execution = object()
    assert list(p._predictors)
    p._release_single_call()
    assert p._execution is None and not p._predictors


def test_the_domain_route_gets_the_spin_multiplicity_not_the_public_2s():
    """Passing the mapping's spin 0 (2S) made the domain route hit its unknown-spin sentinel and differ from the
    single call by 7.9e-3 eV/atom (Cu) / 1.7e-3 (water) on the 1.5b direct model."""
    ds, charge, spin = ls.domain_call_args(
        None, 10, torch.tensor([0], dtype=torch.int32), torch.tensor([0], dtype=torch.int32), "cpu"
    )
    assert ds.tolist() == [10] and charge.tolist() == [0] and spin.tolist() == [1]
    for twice_spin, mult in ((0, 1), (1, 2), (2, 3)):  # singlet, doublet, triplet
        _, _, m = ls.domain_call_args(
            torch.tensor([3]), 10, None, torch.tensor([twice_spin], dtype=torch.int32), "cpu"
        )
        assert m.tolist() == [mult]
    # the chi front ends take the multiplicity: SystemInput(multiplicity=3) -> mapping spin 2 -> route multiplicity 3
    s = SystemInput(
        torch.tensor([8]), torch.zeros(1, 3), torch.eye(3), torch.zeros(3, dtype=torch.bool), multiplicity=3
    )
    mp = systems_to_mapping([s], [], "cpu")
    assert mp["spin"].tolist() == [2] and ls.domain_call_args(None, 0, None, mp["spin"], "cpu")[2].tolist() == [3]
    ds, charge, spin = ls.domain_call_args(torch.tensor([3]), 10, None, None, "cpu")
    assert ds.tolist() == [3] and charge is None and spin is None  # the route's own defaults: neutral singlet


def _server_with(model_cfg=None):
    pot = SimpleNamespace(
        model=SimpleNamespace(potential=SimpleNamespace(config=SimpleNamespace(hidden_size=768, num_hidden_layers=6)))
    )
    return ls.LargeSystemServer(pot)


class _Coded(RuntimeError):
    """A stand-in for a package refusal: the mapping reads its ``code`` and nothing else."""

    def __init__(self, code, msg="package wording: dense embedding group, list-math shortcut, dense attention heads"):
        super().__init__(msg)
        self.code = code


_PERIODIC, _SLAB, _OPEN = torch.tensor([True] * 3), torch.tensor([True, True, False]), torch.tensor([False] * 3)


def test_a_periodic_molecular_system_is_refused_in_the_users_terms(monkeypatch):
    monkeypatch.setattr(ls, "SINGLE_CALL_MAX_ATOMS", 131072)
    raised = _Coded("dense_embedding_group")
    out = _server_with()._typed(raised, 139968, _PERIODIC)
    assert isinstance(out, ls.LargeSystemRefused) and out.code == "periodic_molecular"
    msg = str(out)
    assert "139,968" in msg and "non-periodic" in msg and "materials preset" in msg and "131,072" in msg
    assert "embedding" not in msg and "list-math" not in msg and "attention" not in msg  # no package wording
    # a non-periodic system raising the same code is not this refusal: it passes through
    assert _server_with()._typed(raised, 139968, _OPEN) is raised


def test_a_slab_on_a_molecular_preset_is_not_sent_to_a_materials_preset(monkeypatch):
    monkeypatch.setattr(ls, "SINGLE_CALL_MAX_ATOMS", 131072)
    out = _server_with()._typed(_Coded("dense_embedding_group"), 143748, _SLAB)
    assert out.code == "periodic_molecular" and "partly periodic" in str(out)
    assert "materials preset" not in str(out) and "131,072" in str(out)  # a slab is served by neither kind of preset


def test_an_open_or_slab_system_on_a_materials_preset_is_refused_in_the_users_terms(monkeypatch):
    monkeypatch.setattr(ls, "SINGLE_CALL_MAX_ATOMS", 131072)
    for pbc, molecular_ok in ((_OPEN, True), (_SLAB, False)):  # a molecular preset serves an open cell, not a slab
        out = _server_with()._typed(_Coded("dense_heads_required"), 143748, pbc)
        assert isinstance(out, ls.LargeSystemRefused) and out.code == "open_cell_materials"
        msg = str(out)
        assert "143,748" in msg and "fully periodic" in msg and "131,072" in msg
        assert ("molecular preset" in msg) is molecular_ok
        assert ("partly periodic" in msg) is (not molecular_ok)  # the message says what the system is
        assert (", or a system" in msg) is molecular_ok  # no comma before "or" in a two-item list
        assert "attention" not in msg and "dense" not in msg


def test_other_errors_pass_through_the_mapping():
    err = RuntimeError("boom")
    assert _server_with()._typed(err, 10, _PERIODIC) is err
    other = _Coded("arena_capacity")
    assert _server_with()._typed(other, 10, _PERIODIC) is other


def _fallback_potential(monkeypatch, script, backend="cute"):
    """A potential whose single call follows ``script`` (a list of exceptions to raise, or ``None`` for the stub result), one entry per call;
    ``events`` records the order of single calls and releases."""
    p = _potential(monkeypatch, backend=backend)
    events: list[str] = []
    steps = iter(script)
    stub = _Single()

    def single(self, mapping, request, *, dispersion=True):
        events.append("single")
        step = next(steps, None)
        if step is not None:
            raise step
        return stub(mapping)

    monkeypatch.setattr(ChiPotential, "_predict_single", single)
    monkeypatch.setattr(ChiPotential, "_release_single_call", lambda self: events.append("release"))
    return p, events


@pytest.mark.parametrize("code", sorted(ls.MEMORY_REFUSAL_CODES))
def test_a_memory_refusal_is_retried_once_after_releasing_the_cached_plans(monkeypatch, caplog, code):
    p, events = _fallback_potential(monkeypatch, [_Coded(code), None])
    _Server.calls = []
    m = _mapping([5])
    with caplog.at_level("INFO", logger="chi.inference.potential"):
        out = p.predict(m, ("energy", "forces"))
    assert events == ["single", "release", "single"] and _Server.calls == []  # the retry on a fresh plan served it
    assert out["energy"].reshape(-1).tolist() == [float(m["atomic_numbers"].double().sum())]
    notes = [r.getMessage() for r in caplog.records if r.levelname == "INFO"]
    assert len(notes) == 1 and code in notes[0] and "releasing the cached plans" in notes[0]


def test_a_second_memory_refusal_goes_to_the_large_route(monkeypatch, caplog):
    p, events = _fallback_potential(monkeypatch, [_Coded("stage_oom"), _Coded("arena_capacity")])
    _Server.calls = []
    m = _mapping([5])
    with caplog.at_level("INFO", logger="chi.inference.potential"):
        out = p.predict(m, ("energy", "forces"))
    assert events == ["single", "release", "single"] and _Server.calls == [5]
    assert torch.equal(out["forces"], m["positions"])
    notes = [r.getMessage() for r in caplog.records if r.levelname == "INFO"]
    assert len(notes) == 2 and "arena_capacity" in notes[1] and "large-system route" in notes[1]


def test_a_cuda_out_of_memory_in_the_single_call_takes_the_same_way(monkeypatch):
    p, events = _fallback_potential(
        monkeypatch, [torch.OutOfMemoryError("CUDA out of memory"), torch.OutOfMemoryError("again")]
    )
    _Server.calls = []
    p.predict(_mapping([3, 4]), ("energy", "forces"))
    assert _Server.calls == [3, 4]  # every system of the call goes to the domain route, one at a time


def test_a_refusal_that_is_not_about_memory_is_not_retried(monkeypatch):
    err = _Coded("rows_above_max")
    p, events = _fallback_potential(monkeypatch, [err])
    _Server.calls = []
    with pytest.raises(_Coded) as e:
        p.predict(_mapping([5]), ("energy", "forces"))
    assert e.value is err and events == ["single"] and _Server.calls == []


def test_the_torch_backend_does_not_retry(monkeypatch):
    err = _Coded("stage_oom")
    p, events = _fallback_potential(monkeypatch, [err], backend="torch")
    with pytest.raises(_Coded) as e:
        p.predict(_mapping([5]), ("energy", "forces"))
    assert e.value is err and events == ["single"]


def test_when_the_large_route_refuses_too_the_second_single_call_refusal_is_raised(monkeypatch):
    first, second = _Coded("stage_oom"), _Coded("arena_capacity")
    p, events = _fallback_potential(monkeypatch, [first, second])
    big = ls.LargeSystemRefused("too large", code="too_large")

    class _Refusing_Server:
        def predict_system(self, *a, **k):
            raise big

        def release(self):
            pass

    p._large = _Refusing_Server()
    with pytest.raises(_Coded) as e:
        p.predict(_mapping([5]), ("energy", "forces"))
    assert e.value is second and e.value.__cause__ is big


def test_a_non_memory_error_on_the_retry_is_raised_as_it_is(monkeypatch):
    other = _Coded("rows_above_max")
    p, events = _fallback_potential(monkeypatch, [_Coded("stage_oom"), other])
    with pytest.raises(_Coded) as e:
        p.predict(_mapping([5]), ("energy", "forces"))
    assert e.value is other and events == ["single", "release", "single"]


def test_release_memory_drops_the_plans_and_the_large_predictor(monkeypatch):
    p = _potential(monkeypatch)
    monkeypatch.setattr(ChiPotential, "device", property(lambda self: torch.device("cpu")))
    assert p._large is not None and p._execution is not None and p._predictors
    p.release_memory()
    assert p._large is None and p._execution is None and not p._predictors


def test_the_failed_calls_frames_are_not_kept_while_the_memory_is_released(monkeypatch):
    """A traceback holds the frames of the failed call, which hold its tensors: the exception that outlives the call carries none."""
    cause = torch.OutOfMemoryError("CUDA out of memory")
    p, events = _fallback_potential(monkeypatch, [None])

    def single(self, mapping, request, *, dispersion=True):
        _big = torch.zeros(4)  # a local of the failed call
        try:
            raise cause
        except torch.OutOfMemoryError as c:
            raise _Coded("stage_oom") from c

    monkeypatch.setattr(ChiPotential, "_predict_single", single)
    got = p._try_single(_mapping([5]), PotentialRequest(("energy", "forces")))
    assert isinstance(got, _Coded) and got.code == "stage_oom"
    assert got.__traceback__ is None and got.__cause__.__traceback__ is None


def test_a_size_served_by_the_large_route_after_a_memory_refusal_skips_the_single_call_next_time(monkeypatch):
    p, events = _fallback_potential(monkeypatch, [_Coded("stage_oom"), _Coded("arena_capacity")])
    monkeypatch.setattr(ChiPotential, "device", property(lambda self: torch.device("cpu")))
    _Server.calls = []
    m = _mapping([5])
    p.predict(m, ("energy", "forces"))
    assert events == ["single", "release", "single"] and _Server.calls == [5]
    p.predict(m, ("energy", "forces"))  # the same size: straight to the large route
    assert events == ["single", "release", "single"] and _Server.calls == [5, 5]
    p.predict(
        _mapping([6]), ("energy", "forces")
    )  # another size is tried on the single call first (the script is exhausted: it serves)
    assert events[-1] == "single" and _Server.calls == [5, 5]


def test_release_memory_and_a_preset_change_forget_the_sizes_that_went_to_the_large_route(monkeypatch):
    p, events = _fallback_potential(monkeypatch, [_Coded("stage_oom"), _Coded("arena_capacity"), None])
    monkeypatch.setattr(ChiPotential, "device", property(lambda self: torch.device("cpu")))
    m = _mapping([5])
    p.predict(m, ("energy", "forces"))
    assert (5,) in p.__dict__["_memory_routed"]
    p.release_memory()
    assert "_memory_routed" not in p.__dict__
    events.clear()
    p.predict(m, ("energy", "forces"))  # tried on the single call again (served)
    assert events == ["single"]


def test_every_conservative_memory_row_has_a_chunk_workspace():
    assert set(ls.CHUNK_WORKSPACE_GIB) == set(ls.MEMORY_TABLE)


def test_the_fast_chunk_is_taken_only_on_blackwell_and_only_where_its_workspace_fits():
    blackwell, hopper = (10, 3), (9, 0)
    m = _model(*SHIPPED["50m"])
    assert ls.chunk_rows(m, 196_608, "plain", free_gpu_gib=277.0, arch=blackwell) == ls.CHUNK_FAST
    assert (
        ls.chunk_rows(m, 196_608, "plain", free_gpu_gib=277.0, arch=hopper) == ls.CHUNK
    )  # Hopper and Ampere: at most 16,384 rows
    assert ls.chunk_rows(m, 196_608, "plain", free_gpu_gib=277.0, arch=(8, 0)) == ls.CHUNK
    big = _model(*SHIPPED["1.5b"])
    assert (
        ls.chunk_rows(big, 1_900_000, "lean", free_gpu_gib=277.0, arch=blackwell) == ls.CHUNK
    )  # 232 + 46 GiB over 0.9 x 277
    assert (
        ls.chunk_rows(big, 1_500_000, "lean", free_gpu_gib=277.0, arch=blackwell) == ls.CHUNK_FAST
    )  # 183 + 46 GiB fits


def test_the_chunk_choice_never_changes_the_way_or_the_served_sizes():
    for key in SHIPPED.values():
        m = _model(*key)
        row = ls.MEMORY_TABLE[key]
        for n in (150_000, 500_000, 2_000_000, 8_000_000, 20_000_000):
            try:
                way = ls.plan_route(m, n, gradient=True, free_gpu_gib=277.0, free_host_gib=2000.0)
            except ls.LargeSystemRefused:
                continue
            chunk = ls.chunk_rows(m, n, way, free_gpu_gib=277.0, arch=(10, 3))
            peak = getattr(row, way) * n / 1e6 + (ls.CHUNK_WORKSPACE_GIB[key] if chunk == ls.CHUNK_FAST else 0.0)
            assert chunk == ls.CHUNK or peak < ls.GPU_FRACTION * 277.0


def _group_server(monkeypatch, *, initialized, world=1):
    """A server on a stub ``torch.distributed``: ``events`` records every init / destroy (with the backend), ``state["world"]`` is the
    default group object (None: uninitialised)."""
    import torch.distributed as dist

    events: list[str] = []
    state = {"world": object() if initialized else None}
    monkeypatch.setattr(dist, "is_initialized", lambda: state["world"] is not None)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: world)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=None))

    def init(backend, *a, **k):
        events.append(f"init {backend}")
        state["world"] = object()
        dist.group.WORLD = state["world"]

    def destroy(*a, **k):
        events.append("destroy")
        state["world"] = None
        dist.group.WORLD = None

    if initialized:
        dist.group.WORLD = state["world"]
    monkeypatch.setattr(dist, "init_process_group", init)
    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    pot = SimpleNamespace(device=torch.device("cuda", 0))
    return ls.LargeSystemServer(pot), events, state


def test_the_route_creates_one_group_and_keeps_it_until_release(monkeypatch):
    """No caller group: the first call creates a one-rank gloo + NCCL group, later calls reuse it, ``release`` destroys it once."""
    server, events, state = _group_server(monkeypatch, initialized=False)
    server._ensure_group()
    server._ensure_group()
    assert events == ["init cpu:gloo,cuda:nccl"] and state["world"] is not None
    server.release()
    server.release()
    assert events == ["init cpu:gloo,cuda:nccl", "destroy"] and state["world"] is None
    server._ensure_group()  # the next call creates a new one
    assert events[-1] == "init cpu:gloo,cuda:nccl"


def test_dropping_the_server_destroys_its_group(monkeypatch):
    import gc

    server, events, state = _group_server(monkeypatch, initialized=False)
    server._ensure_group()
    del server
    gc.collect()
    assert events == ["init cpu:gloo,cuda:nccl", "destroy"] and state["world"] is None


def test_a_group_someone_else_replaced_is_not_destroyed(monkeypatch):
    """The route's group destroyed and a new default group made by other code: the route uses that one as the caller's and its own
    release leaves it alone."""
    import torch.distributed as dist

    server, events, state = _group_server(monkeypatch, initialized=False)
    server._ensure_group()
    dist.destroy_process_group()
    dist.init_process_group("gloo")
    theirs = state["world"]
    server._ensure_group()
    server.release()
    assert state["world"] is theirs and events == ["init cpu:gloo,cuda:nccl", "destroy", "init gloo"]


def test_a_callers_group_is_used_and_left_as_it_was(monkeypatch):
    server, events, state = _group_server(monkeypatch, initialized=True)
    world = state["world"]
    server._ensure_group()
    server.release()
    assert events == [] and state["world"] is world  # never created, replaced or destroyed
    server, events, _ = _group_server(monkeypatch, initialized=True, world=2)
    with pytest.raises(ls.LargeSystemRefused, match="2-rank group"):
        server._ensure_group()
    assert events == []


def test_the_domain_route_refuses_an_unnamed_dataset_of_a_file_without_presets():
    from nvalchemi_models.models.chi._presets import PresetError

    with pytest.raises(PresetError, match=r"serves 2 datasets \(ds_a, ds_b\)"):
        ls.domain_call_args(None, None, None, None, "cpu", dataset_names=["ds_a", "ds_b"])
    assert ls.domain_call_args(None, None, None, None, "cpu", dataset_names=["ds_a"])[0].tolist() == [0]
    assert ls.domain_call_args(torch.tensor([1]), None, None, None, "cpu", dataset_names=["ds_a", "ds_b"])[
        0
    ].tolist() == [1]
