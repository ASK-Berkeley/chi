---
html_theme.sidebar_secondary.remove: true
---

(chi-landing)=
# χ₀

χ₀ (Chi) is a graph-free transformer interatomic potential for molecules, catalysts and materials.

:::{warning}
Early release for visibility. We are happy to work with the community to address any bugs or feature requests.
:::

```bash
uv sync
```

Requires Python 3.13, an NVIDIA GPU and a CUDA 13 driver ([](get-started/install.md)). Released checkpoints: [](get-started/models-presets.md).

## How to use χ₀

| Scenario | Recommended path |
|---|---|
| Chemistry and level of theory covered by a released preset | Run the released model with the built-in MD engine ([](#in-distribution)). |
| Covered by a preset, but the teacher model is too slow for your system | Distill a smaller student onto your structure with on-policy MD ([](training/on-policy-distillation.md)). |
| New chemistry or level of theory with a small labeled dataset | Fine-tune a released model with LoRA ([](#outside-training-set)). |

(in-distribution)=
## Your system is in the training distribution

When a released preset already covers your chemistry and level of theory, select a model and preset ([](get-started/models-presets.md)) and run dynamics directly through `nvalchemi.dynamics`:

```python
import torch
from ase.build import molecule
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import NVTLangevin

from chi.inference.potential import ChiPotential
from chi.inference.toolkit import ChiToolkitModel

potential = ChiPotential.from_checkpoint("model.safetensors", preset="omol")
model = ChiToolkitModel(potential)

atoms = molecule("CH3CH2OH")  # non-periodic, neutral singlet
data = AtomicData.from_atoms(atoms)
data.use_default_masses()
data.use_default_velocities()
batch = Batch.from_data_list([data], device=potential.device)

with torch.no_grad():
    NVTLangevin(model, dt=1.0, temperature=300.0, friction=0.01).run(batch, n_steps=1000)  # fs, K, 1/fs
    print(model(batch)["energy"])  # eV
```

If the full model is too slow at your target system size, specialize a smaller student with [on-policy distillation](training/on-policy-distillation.md) (`scripts/specialize_student.py`), where the student runs MD from your structure and trains on frames labeled by the teacher.

For periodic systems, relaxation, NVE, and NPT, see [](get-started/quickstart.md), [](simulations/md.md), and [](simulations/relaxation.md).

(outside-training-set)=
## Your system is outside the training set

To adapt a released model to new chemistry or a new level of theory from a small Zarr dataset, fine-tune with LoRA:

```bash
python scripts/cut_release_slot.py <release>/model.safetensors omol <out>/omol_slot.safetensors \
    --root-name local_omol_lora --configs configs/chi \
    --train-store /path/to/train.zarr --val-store /path/to/val.zarr
python -m chi.trainers.toolkit.main -c configs/chi/local_omol_lora.yaml cluster=<name>
python scripts/export_finetune_variant.py --adapter <run>/checkpoints/iter_0003000 \
    --out omol_lora.safetensors --name myomol --onto-release <release>/model.safetensors \
    --cut-preset omol --variant omol_lora --theory omega_b97m_v --preset omol-lora
```

See [](training/lora.md) for options, [](training/lora-r2scan.md) for a complete MatPES r2SCAN walkthrough, [](training/new-theory.md) to add a new head slot, and [](training/full-finetune.md) for full-network fine-tuning.

```{toctree}
:hidden:

get-started/index
simulations/index
training/index
configuration/index
data/index
development
citation
```
