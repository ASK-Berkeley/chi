# Precision classes

Models run in one of two numerical precision classes (`src/chi/inference/potential.py`):

| | Default (`high_precision=False`) | `high_precision=True` |
|---|---|---|
| Recommended for | single points, high-throughput screening, NVT / NPT MD | tight geometry relaxation, energy-conserving (NVE) MD, finite differences |
| Numerics | bf16 | fp32 (`six_term` kernels) |

Released checkpoints record `high_precision=False` as their default. Pass `high_precision=True` when loading to override it (`None` keeps the checkpoint's setting):

```python
potential = ChiPotential.from_checkpoint("model.safetensors", preset="omat-pbe", high_precision=True)
```
