# Models and presets

## Models

Checkpoints are hosted on Hugging Face under [nvidia/alchemi](https://huggingface.co/collections/nvidia/alchemi) as single `model.safetensors` files.

| Model | Hugging Face ID | Forces |
|---|---|---|
| Chi-0 | `chi-0-1.5b-cons` | conservative (`-dE/dr`) |
| Chi-0-L | `chi-0-500m-cons` | conservative (`-dE/dr`) |
| Chi-0-M | `chi-0-150m-cons` | conservative (`-dE/dr`) |
| Chi-0-S | `chi-0-50m-cons` | conservative (`-dE/dr`) |
| Chi-0 direct | `chi-0-1.5b-direct` | direct head output |

Model IDs follow `<name>-<version>-<size>-<cons|direct>`. Each checkpoint records its available presets, default precision class, and periodic-image mode.

## Presets

A preset selects a level of theory (output head and dataset embedding). Checkpoints have no default preset; pass `preset=` to `ChiPotential.from_checkpoint` or call `potential.select_preset(name)` on a loaded model.

- Preset names match case-insensitively; member dataset names of a base preset are also accepted.
- Omitting `preset` or passing an unknown name raises `PresetError` listing valid presets.
- Presets trained only on neutral singlets raise `PresetError` if given nonzero charge or `spin != 1`.
- Supported elements are `Z = 1..110` (larger atomic numbers are clamped to `Z = 110` without error).

| Preset | Level of theory | Trained on | Domain |
|---|---|---|---|
| `omat-pbe`, `omat-pbe-u` | PBE, PBE+U (VASP; raw totals, no MP2020 corrections) | OMat24 | periodic |
| `salex-pbe`, `salex-pbe-u` | PBE, PBE+U (VASP; raw totals, no MP2020 corrections) | sAlex | periodic |
| `r2scan-matpes` | r2SCAN (VASP) | MatPES | periodic |
| `r2scan-mad` | r2SCAN (FHI-aims) | MAD-1.6 | periodic |
| `oc20`, `oc25` | RPBE (VASP) | OC20, OC25 | periodic |
| `oc22` | PBE (VASP) | OC22 | periodic |
| `odac` | PBE (VASP) | ODAC25 | periodic |
| `omc` | PBE (VASP) | OMC25 | periodic |
| `omol` | ωB97M-V/def2-TZVPD | OMol25 | molecules |
| `omol_nodisp` | ωB97M-D4rev (D4rev subtracted) | OMol25 | molecules |
| `opoly` | ωB97M-V/def2-TZVPD | OPoly26 | molecules |

`Chi-0 direct` includes `oc20`, `oc22`, `oc25`, `odac`, `omat-pbe`, `omc`, `opoly`, and `salex-pbe`.

### Energies

- `omol`, `omol_nodisp`, `opoly`, and `r2scan-mad` return total electronic energies (`float64`, eV); all other presets use their dataset's reference energies.
- Energies are not comparable across presets.
- Isolated single atoms (`pbc` all `False`) return the checkpoint's tabulated isolated-atom energy (with zero forces and stress) when an entry exists for that element and charge.

### Dispersion

| Presets | Training labels |
|---|---|
| `omc` | D3 (zero damping) subtracted |
| `odac` | D3 (Becke-Johnson damping) subtracted |
| `oc25` | D3 (zero damping, RPBE) subtracted |
| `omol_nodisp` | charge-dependent D4rev subtracted |
| all others | dispersion included in labels or not applicable |

`ChiPotential(..., dispersion=...)` accepts `"none"` (default), `"auto"`, `d3-pbe-zero`, `d3-pbe-bj`, `d3-rpbe-zero`, and `d4rev` (`src/chi/inference/dispersion/`). Runtime dispersion add-back is not yet included in this release; non-`"none"` values raise `DispersionUnavailable` on the first call.

### +U routing

`omat-pbe-u` and `salex-pbe-u` route each structure by composition: structures containing at least one of `{Co, Cr, Fe, Mn, Mo, Ni, V, W}` and at least one of `{O, F}` use PBE+U, and all others use plain PBE. Explicit `dataset_id` inputs override this rule. Plain presets (`omat-pbe`, `salex-pbe`) never route. Domain decomposition does not support routed presets.

### Domains, charge, and spin

- All presets embed total charge and spin into every atom's representation (defaulting to a neutral singlet; see [](../simulations/molecules.md)).
- Molecular presets (`omol`, `omol_nodisp`, `opoly`) require `dense_periodic="image_sum"` to evaluate periodic cells ([](../simulations/molecules.md)).
- Evaluating a non-periodic molecule on a periodic preset emits a `UserWarning` once per preset.
