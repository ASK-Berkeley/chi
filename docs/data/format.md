# Dataset format

## Store layout (`src/chi/data/zarr_layout.py`)

Each split `src` in `data.catalog` points to a sealed Zarr group directory (a path without `*` that ends in `.zarr` or contains `zarr.json`). Stores use Zarr format 3 (zarr-python 3 or later):

```text
<name>.zarr/
  zarr.json                      group metadata and sealing attributes
  meta/
    atoms_ptr                    int64   (N + 1,)  per-structure atom offsets (required)
  core/
    atom_f32                     float32 (A, 6)    positions + forces (required)
    atom_u8                      uint8   (A, 2)    atomic numbers + fixed mask (required)
    system_f32                   float32 (N, 20)   cell, stress, pbc, charge, spin (required)
    energy                       float64 (N, 1)    total energy (required)
    d3_correction_atom_f32       float32 (A, 3)    D3 forces (optional)
    d3_correction_system_f64     float64 (N, 7)    D3 energy + stress (optional)
```

`N` is the number of structures and `A` is the total atom count; structure `i` owns atom rows `atoms_ptr[i] : atoms_ptr[i + 1]`.

## Array columns and units

| Array | Columns | Units and conventions |
|---|---|---|
| `atom_f32` | `positions` `0:3`, `forces` `3:6` | Å and eV/Å |
| `atom_u8` | `atomic_numbers` `0:1`, `fixed` `1:2` | Atomic number `Z`; nonzero `fixed` excludes the atom from force loss |
| `system_f32` | `cell` `0:9`, `stress` `9:15`, `pbc` `15:18`, `charge` `18:19`, `spin` `19:20` | Row-major 3×3 lattice vectors (Å); Voigt-6 stress `[xx, yy, zz, yz, xz, xy]` in eV/Å³ (`NaN` when unlabeled); `pbc` nonzero = periodic; total charge (`e`); spin multiplicity `2S + 1` (`1` = singlet) |
| `energy` | `0:1` | Extensive total energy in eV (`float64`; `NaN` when unlabeled) |
| `d3_correction_*` | atom `forces` `0:3`; system `energy` `0:1`, `stress` `1:7` | Subtracted at read time when `d3_correction: subtract` |

At read time (`regularize_cell=True`, default):

- Cells with `|det(cell)| < 1e-6` have `pbc` forced to `[False, False, False]` (store molecules with `cell = zeros(3, 3)` and `pbc = [0, 0, 0]`).
- Non-periodic axes have their cell row replaced by a `300 Å` basis vector.
- When `data.canonical_cell: true` and all three axes are periodic, cells are Niggli-reduced first.

## Required group attributes and fast shard reads

| Attribute (`zarr.json`) | Required | Meaning |
|---|---|---|
| `store_version` | yes | Must equal `3` (`STORE_FORMAT_VERSION`); write this attribute last to seal the store |
| `all_active` | yes | Must be `true` (dense stores only; soft-deleted masks are rejected) |
| `columns` | optional | If present, must match the column spans above |
| `d3_correction` | for `d3_correction: subtract` | `{"complete": true, "spec": {...}, "columns": {...}}` |

Each attribute may also carry a single `<word>_` prefix (e.g. `legacy_store_version`); if both bare and prefixed keys exist, their values must match (`knobs` records writer settings for inspection).

`src/chi/data/zarr_direct.py` bypasses `zarr-python` overhead during training when arrays use Zarr row-only sharding (`bytes` + `blosc` inner codecs, full-width chunks/shards, `shard_rows % chunk_rows == 0`), falling back to `zarr-python` with a warning otherwise.

## Writing a Zarr store (`src/chi/data/zarr_writer.py`)

`chi.data.zarr_writer.write_store` writes a sealed row-sharded (`bytes` + `blosc` zstd) store from an iterable of per-structure dicts, writing `store_version` last to seal the group:

| Key | Shape / type | Notes |
|---|---|---|
| `numbers` | `(n,)` int | Atomic numbers |
| `positions`, `forces` | `(n, 3)` | Å, eV/Å |
| `cell` | `(3, 3)` or `(9,)` | Å, row-major lattice vectors |
| `pbc` | `(3,)` bool | |
| `stress` | `(6,)` | eV/Å³, Voigt `[xx, yy, zz, yz, xz, xy]`, ASE sign (tension positive); all `NaN` when unlabeled |
| `charge`, `spin` | float | Total charge; spin multiplicity `2S + 1` (`1` = singlet) |
| `energy` | float | Total energy in eV, stored as float64 |
| `fixed` | `(n,)` bool, optional | Atoms held fixed (default all `False`) |

```python
import numpy as np
from chi.data.zarr_writer import write_store

rng = np.random.default_rng(0)
structures = [
    dict(
        numbers=rng.integers(1, 10, size=n),
        positions=rng.uniform(0, 4, size=(n, 3)),
        forces=rng.normal(size=(n, 3)),
        cell=np.eye(3) * 6.0,
        pbc=[True, True, True],
        stress=[0.01, 0.01, 0.01, 0.0, 0.0, 0.0],
        charge=0.0,
        spin=1.0,
        energy=-10.0 * n,
    )
    for n in (3, 5, 2)
]
write_store("example.zarr", structures)
```

A 3×3 stress tensor `s` converts to the Voigt vector with `[s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]`.

Verify the store with `make_reader`:

```python
from chi.data.reader_factory import make_reader

reader = make_reader("example.zarr")
print(len(reader), reader.natoms)
```

For existing ASE-LMDB datasets, `scripts/convert_aselmdb.py` converts `.aselmdb` directories directly (`pip install lmdb`), and `scripts/convert_matpes_r2scan.py` converts the MatPES r2SCAN JSONL splits ([](../training/lora-r2scan.md)).

To train on a new store, register it under `data.catalog.<dataset>.splits.{train,val}.src` ([](configs.md)) or cut a fine-tune root with `scripts/cut_release_slot.py` ([](../training/lora.md)).
