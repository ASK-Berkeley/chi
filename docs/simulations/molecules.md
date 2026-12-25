# Molecules and periodic structures

## Charge and spin

Use `pbc` all `False` with a molecular preset (`omol`, `omol_nodisp`, or `opoly`). Systems default to a neutral singlet when charge and spin are omitted. Every route takes the spin multiplicity `2S + 1` (`1` = singlet, `2` = doublet, integer `>= 1`).

| Interface | Charge (`e`) | Spin multiplicity |
|---|---|---|
| `ChiCalculator` (ASE) | `atoms.info["charge"]` | `atoms.info["spin"]` |
| `ChiToolkitModel` | `data.charge` (copied by `AtomicData.from_atoms`) | `data.spin = torch.tensor([[multiplicity]])` |
| `SystemInput` | `charge` | `multiplicity` |

- Presets trained only on neutral singlets raise `PresetError` if given nonzero charge or `multiplicity != 1`.
- Evaluating a non-periodic molecule on a periodic preset emits a `UserWarning` once.

```bash
python examples/relax.py --checkpoint model.safetensors --system ethanol
```

## Periodic cells on molecular presets

Molecular presets (`omol`, `omol_nodisp`, `opoly`) use dense attention heads and raise `DensePeriodicRefused` on periodic inputs unless `dense_periodic="image_sum"` is enabled:

```python
potential = ChiPotential.from_checkpoint("model.safetensors", preset="omol", dense_periodic="image_sum")
```

- `dense_periodic` accepts `"plain"` (default in released checkpoints) or `"image_sum"` (`None` keeps the checkpoint's setting).
- `dense_periodic="image_sum"` works in both precision classes.
- Only one periodic structure can be evaluated per call; batching multiple periodic structures raises `PeriodicDenseRouteRefused` (`periodic_dense_one_system`).
- Exceeding the dense periodic route's row or memory limits raises `PeriodicDenseRouteRefused` (carrying `.code`; see [](errors.md)), and cells above `131,072` atoms raise `LargeSystemRefused` (`periodic_molecular`).
- Domain decomposition does not support periodic dense evaluations ([](multi-gpu.md)).
