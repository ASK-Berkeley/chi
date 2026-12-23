# SPDX-License-Identifier: Apache-2.0
"""Export a toolkit-trainer checkpoint to a native Chi checkpoint (``chi.export.checkpoint.export_toolkit_checkpoint``).

    python scripts/export_checkpoint.py --ckpt <run checkpoint dir | iter_XXXXXXX> --out model.safetensors [--weights raw]
    python scripts/export_checkpoint.py --ckpt <distillation run> --out <dir>    # one native file per student + students.json

The run's EMA weights by default (``--weights raw``: the optimizer's last weights). The file serves through
``ChiPotential.from_checkpoint`` and warm-starts a run through ``training.hooks.init_from_checkpoint``. A Megatron-Core checkpoint
exports through ``scripts/export_mcore_checkpoint.py``; a ``training.finetune`` run (LoRA or head-only) through ``scripts/export_finetune_variant.py``.

``--verify``: each written file's network, rebuilt from the file alone (its construction and tensors), against the network rebuilt
from the checkpoint, on one synthetic molecule per file: energies and forces must agree exactly (same weights, same code path).
"""

from __future__ import annotations

import argparse
import sys

import torch


def _molecule_batch(record: dict, *, n: int = 6, n_pack: int = 16, seed: int = 0):
    """One pack holding one non-periodic molecule of ``n`` atoms (elements 1..8) of the record's first dataset."""
    from nvalchemi_models.models.chi.training import ChiBatch

    datasets = sorted(set(record["dataset_list"]))
    name = record["dataset_list"][0]
    g = torch.Generator().manual_seed(seed)
    zs = torch.zeros(1, n_pack, dtype=torch.long)
    zs[0, :n] = torch.randint(1, 9, (n,), generator=g)
    pos = torch.zeros(1, n_pack, 3)
    pos[0, :n] = torch.rand(n, 3, generator=g) * 4.0
    mask = torch.zeros(1, n_pack, dtype=torch.bool)
    mask[0, :n] = True
    sid = torch.full((1, n_pack), -1, dtype=torch.long)
    sid[0, :n] = 0
    return ChiBatch(
        atomic_numbers=zs, pos=pos, atom_mask=mask, sample_id=sid, fixed=torch.zeros(1, n_pack, dtype=torch.long),
        batch=torch.zeros(1, n_pack, dtype=torch.long), natoms=torch.tensor([n]), sample_mask=torch.ones(1, dtype=torch.bool),
        cell=torch.eye(3).unsqueeze(0) * 20.0, pbc=torch.zeros(1, 3, dtype=torch.bool), charge=torch.zeros(1), spin=torch.ones(1),
        dataset_id=torch.tensor([datasets.index(name)]), targets={}, num_packs=1, num_samples=1, meta={"dataset_name": [name]},
    )  # fmt: skip


def _outputs(network, batch) -> dict[str, torch.Tensor]:
    """The network's physical per-task predictions (``predict``, eval mode), flattened to ``task`` / ``task/kind`` keys."""
    with torch.enable_grad():
        pred = network.eval().predict(batch)
    out: dict[str, torch.Tensor] = {}
    for task, v in pred.items():
        if isinstance(v, torch.Tensor):
            out[task] = v.detach()
        elif isinstance(v, dict):
            out.update({f"{task}/{k}": t.detach() for k, t in v.items() if isinstance(t, torch.Tensor)})
    return out


def verify(ckpt: str, exports, weights: str) -> bool:
    from chi.export.checkpoint import _iter_dir, checkpoint_networks

    state = torch.load(_iter_dir(ckpt) / "state.pt", map_location="cpu", weights_only=True)
    nets = checkpoint_networks(state, weights)
    # One CPU thread: multithreaded CPU autograd does not repeat bitwise (the force / stress heads differ between two calls of the
    # same network at ~1e-4 eV/A), so an exact comparison needs a single thread.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _verify(exports, nets)
    finally:
        torch.set_num_threads(threads)


def _verify(exports, nets) -> bool:
    from nvalchemi_models.models.chi import ChiModel

    from chi.export.checkpoint import _build_network

    ok = True
    for e, (record, ref, _) in zip(exports, nets.values(), strict=True):
        model = ChiModel.from_checkpoint(e.path, device="cpu")
        got = _build_network(model.config.model_dump())
        got.load_state_dict(model.potential.state_dict(), strict=True)
        batch = _molecule_batch(record)
        a, b = _outputs(ref, batch), _outputs(got, batch)
        keys = sorted(k for k in set(a) & set(b) if a[k].shape == b[k].shape)
        diffs = {k: float((a[k] - b[k]).abs().max()) for k in keys}
        good = bool(keys) and all(v == 0.0 for v in diffs.values())
        print(
            f"VERIFY {e.path}: {len(keys)} outputs, max |file - checkpoint| {diffs}: {'ok' if good else 'FAIL'}",
            flush=True,
        )
        ok = ok and good
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True, help="the run's checkpoint dir (its latest save) or one iter_XXXXXXX dir")
    ap.add_argument("--out", required=True, help="the native file (a multi-student run: a directory)")
    ap.add_argument(
        "--weights", choices=("ema", "raw"), default="ema", help="the EMA shadow (default) or the last weights"
    )
    ap.add_argument(
        "--verify", action="store_true", help="rebuild each file and compare energies / forces with the checkpoint"
    )
    args = ap.parse_args(argv)
    from chi.export.checkpoint import export_toolkit_checkpoint

    exports = export_toolkit_checkpoint(args.ckpt, args.out, weights=args.weights)
    for e in exports:
        print(f"EXPORT {e.path}: {e.tensors} tensors, weights {e.weights}"
              + (" (the EMA shadow)" if e.weights == "ema" else " (the last weights)")
              + f", model_id {e.model_id}" + (f", projection {e.distill_proj}" if e.distill_proj else ""), flush=True)  # fmt: skip
    if args.verify and not verify(args.ckpt, exports, args.weights):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
