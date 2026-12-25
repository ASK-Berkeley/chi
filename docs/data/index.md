# Data

`src/chi/data/` reads sharded Zarr stores, mixes datasets by expansion ratio, stages epoch batch indices in node-local memory, and bin-packs structures into fixed-shape `ChiBatch` microbatches.

```{toctree}
:maxdepth: 1

format
configs
mixture
sampler
packing
keys
errors
```
