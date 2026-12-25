# Data configs

Files under `configs/chi/data/` and `configs/chi/supervision/` are Hydra config groups mounted via `# @package` headers ([](../configuration/files.md)). Every key is in the commented files under [`configs/chi/data/`](https://github.com/ASK-Berkeley/chi/blob/main/configs/chi/data) and [`configs/chi/supervision/`](https://github.com/ASK-Berkeley/chi/blob/main/configs/chi/supervision).

```{table}
:class: cw-40-14-46

| Root | `catalog` & `mixture` | `supervision` |
|---|---|---|
| `commonchem.yaml` | `direct_pretrain` | `commonchemfull_efs_direct_pretrain` (direct heads) |
| `commonchem_distill_base.yaml` | `gradft` | `commonchemfull_efs_direct_pretrain` (direct heads) |
| `commonchem_gradft.yaml` & `*_grad.yaml` | `gradft` | `commonchemfull_efs_grad` (gradient heads) |
```

`stats` (`commonchemfull_f50_nod3`), `element_refs` (`commonchemfull_nod3`), and `embedding_groups` (`commonchemfull`) are shared across all main roots.

## Catalog (`configs/chi/data/catalog/{direct_pretrain,gradft}.yaml`)

Mounted at `data.catalog`. Maps each dataset name to its Zarr stores per split:

```yaml
<dataset>:
  splits:
    train:
      src: ${cluster.data_path_full}/<Family>/<store>
      sample_n: null            # optional cap: expose first min(sample_n, N) structures
      d3_correction: keep       # keep (default) | subtract
```

- `d3_correction: subtract` is set on `oc25`, `odac`, and `omc` splits so D3 side arrays are subtracted at read time.
- `gradft.yaml` adds an `oc25.splits.train_nosolv` split on top of `direct_pretrain.yaml`. Both catalogs name the OMol25 relaxation set `omol_relax`: `direct_pretrain.yaml` points it at `omol_relax_v6_{train,val}`, `gradft.yaml` at `omol_relax_v7_{train,val}` (large-system frames).

## Mixture (`configs/chi/data/mixture/{direct_pretrain,gradft}.yaml`)

Mounted at `data`. Defines the active dataset namespace, train/val sampling, and `data.packing` / `data.loader` defaults ([](keys.md)):

```{table}
:class: cw-34-66

| Key | Purpose |
|---|---|
| `dataset_order` | Active dataset names (`dataset_id` = index in `sorted(dataset_order)`); every mixture entry must appear here |
| `train.augment_rotation` | Random global SO(3) rotation per training sample (`true` by default) |
| `train.sampling` | `type: explicit` with `{dataset, split, weight}` entries (`weight >= 1` is an integer/float expansion ratio; see [](mixture.md)) |
| `val.sampling` | `type: temperature` (`temperature: 1.0`) over `{dataset, split}` validation splits |
```

A dataset can appear multiple times in `entries` under different splits (for example, `oc20_slabs` on `val` and `val_ood`, or `oc25` on `train` and `train_nosolv` in `gradft.yaml`).

## Stats, element references, and embedding groups

- **`data/stats/commonchemfull_f50_nod3.yaml`** (`@package data.stats`): per-family normalizer constants (`mu_E`, `sigma_E`, `sigma_F`, `mu_S`, `sigma_S`) interpolated into `supervision/*.yaml`.
- **`data/element_refs/commonchemfull_nod3.yaml`** (`@package data.element_refs`): per-family 110-element atomic reference energy vectors (indexed by atomic number `Z`; index `0` unused), interpolated into energy supervision blocks.
- **`data/embedding_groups/commonchemfull.yaml`** (`@package data`): maps datasets in `dataset_embedding_groups` to shared learned dataset-embedding rows while keeping normalizers, element references, and metrics per dataset.

## Supervision (`configs/chi/supervision/*.yaml`)

Mounted at `supervision` and parsed by `derive_heads_spec` (`src/chi/config/runconfig.py`). Each entry in `supervision.groups` defines one output head slot (`omega_b97m_v`, `pbe`, `rpbe`):

```yaml
groups:
  - name: omega_b97m_v
    datasets: [...]
    outputs:
      energy:
        task: omega_b97m_v_energy
        property: energy
        level: system
        loss: {kind: per_atom_mae, coefficient: 2.0, reduction: mean}
        metrics: [mae, per_atom_mae]
        normalizer: {transform: arcsinh_atom, default_dataset: omol_biomolecules, stats: {...}}
        element_refs: {default_dataset: omol_biomolecules, refs: {...}}
      forces: ...
      stress: ...
```

Direct-head supervision files attach `arcsinh_norm` (forces) and `arcsinh` (stress) normalizers; `commonchemfull_efs_grad.yaml` omits force and stress normalizers so conservative derivatives are supervised directly in physical units ([](../configuration/run-to-model.md#precision-head-kinds-and-fine-tune-expansion)).
