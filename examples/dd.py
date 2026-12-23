# SPDX-License-Identifier: Apache-2.0
"""One large periodic system split over several GPUs (domain decomposition), checked against a single-GPU evaluation.

    torchrun --standalone --nproc-per-node=4 examples/dd.py --checkpoint chi-0-50m-cons/model.safetensors
    torchrun --standalone --nproc-per-node=4 examples/dd.py --checkpoint ... --system si --repeat 8

Each rank owns a block of atoms and evaluates it with a halo of its neighbours' atoms
(``nvalchemi_models.models.chi.domain_decomposition``).
- The energy is the system's (the same on every rank).
- Each rank returns the forces of its own atoms. The example gathers them on rank 0.
- Stress is the model's stress output, or the virial for a conservative model.

Ownership follows the package's rule: the global atom ids, in order, are cut into 128-atom tiles, and the tiles are dealt to
the ranks in contiguous blocks. The atoms are first sorted along a space-filling (Morton) curve, so that a block is a compact
region of space and its halo stays small.

Systems (``omat-pbe`` preset, rattled by 0.03 Angstrom, fixed seed):
- ``nacl``: rock salt, ``repeat**3`` conventional cells (8 atoms each; 4 -> 512 atoms);
- ``si``: diamond silicon, ``repeat**3`` cubic cells (8 atoms each).

Rank 0 then evaluates the whole system on its own GPU through :class:`~chi.inference.potential.ChiPotential` (the same model,
the same precision class, the optimized single-GPU path) and prints one line:
``RESULT dd system=.. n=.. world=.. dE=.. eV/atom dF_rel_l2=.. dF_max=.. eV/A dS_max=.. eV/A^3 wall=..s``.

Requirements and limits:
- one process per GPU, NCCL, the optimized kernels;
- every rank needs at least one tile, so ``n > (world - 1) * 128``;
- the package refuses what it does not serve (an architecture, a too-large block for a gradient head, ...) with a typed error
  that every rank raises alike.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist


TILE = 128  # atoms per ownership tile of the package's partition
FCC = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
SYSTEMS = {
    # name: (basis in fractional coordinates of the cubic cell, atomic numbers, lattice constant in Angstrom)
    "nacl": (np.concatenate([FCC, (FCC + [0.5, 0.0, 0.0]) % 1.0]), [11] * 4 + [17] * 4, 5.64),
    "si": (np.concatenate([FCC, FCC + 0.25]), [14] * 8, 5.43),
}


def morton_order(frac: np.ndarray, bits: int = 10) -> np.ndarray:
    """Permutation sorting points with fractional coordinates ``frac`` along a 3-D Morton (Z-order) curve."""
    q = np.clip((np.mod(frac, 1.0) * (1 << bits)).astype(np.int64), 0, (1 << bits) - 1)
    code = np.zeros(len(q), dtype=np.int64)
    for b in range(bits):
        for d in range(3):
            code |= ((q[:, d] >> b) & 1) << (3 * b + d)
    return np.argsort(code, kind="stable")


def build_system(name: str, repeat: int, *, rattle: float = 0.03, seed: int = 1):
    """``(positions [N, 3] float32, atomic numbers [N] int64, cell [3, 3] float32)``, Morton-sorted."""
    basis, numbers, a = SYSTEMS[name]
    grid = np.array([[i, j, k] for i in range(repeat) for j in range(repeat) for k in range(repeat)], dtype=np.float64)
    pos = ((grid[:, None, :] + basis[None]) * a).reshape(-1, 3)
    z = np.tile(np.asarray(numbers, dtype=np.int64), len(grid))
    cell = np.eye(3) * (repeat * a)
    pos = pos + np.random.default_rng(seed).normal(scale=rattle, size=pos.shape)
    order = morton_order(pos @ np.linalg.inv(cell))
    return pos[order].astype(np.float32), z[order], cell.astype(np.float32)


def owned_block(n: int, world: int, rank: int) -> tuple[int, int]:
    """``[lo, hi)``: the global ids rank ``rank`` owns. ``ceil(n / 128)`` tiles go to the ranks in contiguous blocks, the first
    ``tiles % world`` ranks taking one tile more; the last block ends at ``n``."""
    tiles = -(-n // TILE)
    base, extra = divmod(tiles, world)
    bounds = [0]
    for r in range(world):
        bounds.append(min(n, bounds[-1] + (base + (1 if r < extra else 0)) * TILE))
    bounds[-1] = n
    return bounds[rank], bounds[rank + 1]


def preset_dataset_id(potential, preset: str) -> int:
    """Index of the preset's dataset in ``sorted(dataset_list)`` (the ``dataset_id`` of the domain-decomposed call).

    The model package has no public preset -> dataset-id lookup yet: this takes the preset's first dataset from the
    checkpoint's preset table (how the package resolves a plain preset) and maps the name with the public
    ``dataset_key_to_id_from_config``. It serves PLAIN presets only: a preset with a LoRA variant (its
    adapter is folded in by ``select_preset``, which the domain-decomposed path does not see) or a per-element route (+U)
    exits with an error here; run those on one GPU through :class:`~chi.inference.potential.ChiPotential`."""
    table = potential.model.potential.config.presets or {}
    entry = table.get(preset)
    if entry is None:
        raise SystemExit(f"unknown preset {preset!r}; this model has {sorted(table)}")
    if entry.get("route") or entry.get("variant"):
        raise SystemExit(
            f"preset {preset!r} has a LoRA variant or a per-element route; this example serves plain presets only "
            f"(e.g. omat-pbe, salex-pbe, oc20); run it on one GPU with ChiPotential instead"
        )
    from nvalchemi_models.models.chi.training import dataset_key_to_id_from_config

    return dataset_key_to_id_from_config(potential.model.potential.config)[str(entry["datasets"][0])]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="native Chi checkpoint (model.safetensors)")
    ap.add_argument("--system", choices=sorted(SYSTEMS), default="nacl")
    ap.add_argument("--repeat", type=int, default=4, help="cubic cells per axis (8 atoms each)")
    ap.add_argument("--preset", default="omat-pbe")
    ap.add_argument(
        "--no-reference", action="store_true", help="skip the single-GPU comparison (systems too large for one GPU)"
    )
    args = ap.parse_args(argv)

    from nvalchemi_models.models.chi.domain_decomposition import load_domain_predictor

    from chi.inference.potential import ChiPotential, SystemInput, systems_to_mapping

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)

    # optimized=False: this rank needs only the model; the domain predictor builds its own optimized runtime
    potential = ChiPotential.from_checkpoint(
        args.checkpoint, device=device, preset=args.preset, optimized=False, high_precision=True
    )
    dataset_id = preset_dataset_id(potential, args.preset)
    pos, z, cell = build_system(args.system, args.repeat)
    n = len(z)
    lo, hi = owned_block(n, world, rank)

    predictor = load_domain_predictor(potential.model.potential, high_precision=True, device=device)
    pbc = torch.ones(3, dtype=torch.bool, device=device)
    dist.barrier()
    t0 = time.perf_counter()
    result = predictor.predict(
        torch.as_tensor(pos[lo:hi], device=device),
        torch.as_tensor(z[lo:hi], device=device),
        n,
        torch.as_tensor(cell, device=device),
        pbc,
        torch.tensor([dataset_id], device=device),
        want_stress=True,
    )
    torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0

    # gather every rank's (global ids, forces) on every rank; rank 0 assembles the force array
    local = torch.cat([result.gids.reshape(-1, 1).double(), result.forces.double()], dim=1)
    counts = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(world)]
    dist.all_gather(counts, torch.tensor([local.shape[0]], device=device))
    width = int(max(c.item() for c in counts))
    padded = torch.zeros(width, 4, dtype=torch.float64, device=device)
    padded[: local.shape[0]] = local
    parts = [torch.empty_like(padded) for _ in range(world)]
    dist.all_gather(parts, padded)
    walls = [torch.zeros(1, dtype=torch.float64, device=device) for _ in range(world)]
    dist.all_gather(walls, torch.tensor([wall], dtype=torch.float64, device=device))

    status = 0
    if rank == 0:
        forces = np.zeros((n, 3))
        for part, c in zip(parts, counts, strict=True):
            rows = part[: int(c.item())].cpu().numpy()
            forces[rows[:, 0].astype(np.int64)] = rows[:, 1:]
        energy = float(result.energy)
        stress = None if result.stress is None else result.stress.double().cpu().numpy()
        wall_max = max(float(w.item()) for w in walls)
        line = f"RESULT dd system={args.system} n={n} world={world} preset={args.preset}"
        if args.no_reference:
            print(f"{line} E={energy:.6f} eV wall={wall_max:.2f}s", flush=True)
        else:
            reference = ChiPotential(potential.model, optimized=True)
            mapping = systems_to_mapping(
                [
                    SystemInput(
                        torch.as_tensor(z),
                        torch.as_tensor(pos),
                        torch.as_tensor(cell),
                        torch.ones(3, dtype=torch.bool),
                    )
                ],
                reference.dataset_names,
                device,
            )
            mapping["dataset_index"] = torch.tensor([dataset_id], dtype=torch.int32, device=device)
            ref = reference.predict(mapping, ("energy", "forces", "stress"))
            f_ref = ref["forces"].double().cpu().numpy()
            s_ref = ref["stress"].reshape(3, 3).double().cpu().numpy()
            s_ref6 = np.array([s_ref[0, 0], s_ref[1, 1], s_ref[2, 2], s_ref[1, 2], s_ref[0, 2], s_ref[0, 1]])
            de = abs(energy - float(ref["energy"].reshape(-1)[0])) / n
            df = forces - f_ref
            ds = "n/a" if stress is None else f"{float(np.abs(stress.reshape(-1)[:6] - s_ref6).max()):.2e}"
            print(
                f"{line} dE={de:.2e} eV/atom dF_rel_l2={np.linalg.norm(df) / np.linalg.norm(f_ref):.2e} "
                f"dF_max={np.abs(df).max():.2e} eV/A dS_max={ds} eV/A^3 E={energy:.6f} eV wall={wall_max:.2f}s",
                flush=True,
            )
    dist.barrier()
    dist.destroy_process_group()
    return status


if __name__ == "__main__":
    sys.exit(main())
