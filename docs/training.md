# Training

Training reads Zarr datasets. A run needs two paths, the dataset root (`cluster.data_path_full`) and a directory for
checkpoints and caches (`cluster.run_dir`). Set them in a cluster file: copy `configs/chi/cluster/example.yaml` to
`configs/chi/cluster/<name>.yaml`, fill the two paths, and select it with `cluster=<name>` on the command line. Or pass them as
overrides:

```bash
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster.data_path_full=/path/to/zarr/datasets cluster.run_dir=/path/to/runs
```

Without them a run stops at start-up and names both keys. (`configs/chi/cluster/local*.yaml` is git-ignored.)

The datasets the configs name are listed in `configs/chi/data/catalog`. Every config field can be overridden on the command
line (Hydra syntax).

| Config (`configs/chi/`) | Run |
|---|---|
| `commonchem.yaml` | pre-training, direct heads (forces and stress are outputs of the network) |
| `commonchem_gradft.yaml`, `commonchem_gradft_high_precision.yaml` | gradient fine-tuning (forces and stress are derivatives of the energy): a first phase in the default class, a second in the high-precision class |
| `commonchem_distill_*.yaml` | distillation of a teacher into smaller students |
| `commonchem_water_distill.yaml` | a student trained on stored teacher labels (water) |

Data-path tuning is configuration too (defaults in `configs/chi/cluster/example.yaml` and `configs/chi/data/mixture/*.yaml`):

| Key | Default | Effect |
|---|---|---|
| `cluster.sampler_index_root` | `/dev/shm/sampler_index` | where the node-local copy of the sampler index is staged (use local NVMe when `/dev/shm` is small) |
| `data.packing.require_staged_index` | `false` | `true`: stop when the staged sampler index is unavailable instead of every rank building it inline (host RAM) |
| `data.loader.zarr_threads` | `4` | decode / IO threads of the Zarr reader |
| `data.loader.zarr_max_open_files` | `256` | shard file descriptors the Zarr reader keeps open per array |
| `data.loader.stream_wait_log_interval` | `0` | log the mean / max data-stream wait every N batches (rank 0); `0` = off |

## Pre-training

One GPU, a small model, 10 steps:

```bash
# the cluster file with your two paths, see above
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster=<name> \
    model.hidden_size=768 model.intermediate_size=3072 model.num_hidden_layers=6 \
    model.num_attention_heads=8 'model.head_group_sizes=[4,4]' \
    data.packing.max_atoms_per_rank=700 data.packing.max_atoms_per_pack=350 \
    training.schedule.train_samples=null training.schedule.train_iters=10 \
    training.optimizer.lr_warmup_samples=0 training.optimizer.lr_decay_samples=null \
    training.optimizer.lr_warmup_iters=2 training.optimizer.lr_decay_iters=10 \
    training.logging.wandb.enabled=false
```

Without the model, schedule and packing overrides it trains the full 1.66B-parameter model, which needs several GPUs
(`torchrun --nproc-per-node=8 -m chi.trainers.toolkit.main ...`). A run stops on one schedule knob: `commonchem.yaml` counts samples
(`training.schedule.train_samples`), so a command that sets `training.schedule.train_iters` also passes
`training.schedule.train_samples=null`, as above; setting both is refused when the config loads. Resume with
`training.checkpoint.load=<checkpoint dir>`.

On several GPUs the data-parallel replicas agree to fp32 rounding, not bitwise: the device-gated optimizer step (the spike
skipper's gate applied on the GPU) is compiled, and its result can differ in the last bits between GPUs. A checkpoint holds rank 0's state, and a resumed run continues from it on every rank.

## Gradient fine-tuning

A gradient run starts from a direct model. Convert its checkpoint first; `--verify` checks that the two models give the same
energy:

```bash
python scripts/graft_direct_to_gradient.py --direct direct.safetensors --out gradient.safetensors --verify
# the cluster file with your two paths, see above
python -m chi.trainers.toolkit.main -c configs/chi/commonchem_gradft.yaml cluster=<name> \
    training.hooks.init_from_checkpoint=gradient.safetensors \
    data.packing.max_atoms_per_rank=700 data.packing.max_atoms_per_pack=350 \
    training.schedule.train_iters=3 training.logging.wandb.enabled=false
```

`training.hooks.init_from_checkpoint` takes a checkpoint built for the same root: the graft of a direct model trained with it. A
checkpoint of another construction (a released model, other datasets or head slots) is refused with `ConstructionMismatch`,
which names both sides.

The graft keeps the direct model's size. `commonchem_gradft_high_precision.yaml` is the second phase, in the high-precision class; its header says how it continues
the first. Pre-training and the first gradient phase run in the default class.

## A new level of theory

`training.finetune` adds a new output slot to a finished model and trains it with the backbone frozen. The new slot's
datasets, their energy statistics and their per-element references are set under `training.finetune.new_slot`
(`training.finetune.fit_refs` fits the references by least squares). The keys are documented in
`configs/chi/training/default.yaml` and in `src/chi/config/finetune.py`.

## LoRA fine-tuning of a released model

A released model is fine-tuned through its preset's slot: `scripts/cut_release_slot.py` writes the 1-slot base; the full
training roots do not load a release. With `--root-name local_<name>` it also writes the 1-slot root and its supervision group
into `configs/chi` (they compose with its groups); `local_*` roots are git-ignored. Train with `training.finetune.lora`, then
export the adapter-only checkpoint with `scripts/export_finetune_variant.py` (`--merged`: one standalone file with the adapter folded in;
`--onto-release`: the full release plus one variant preset). `--name` is required: the export gets its own `model_id`, never the
release's. A served fine-tune carries the run's EMA weights by default (`--weights ema`); `--weights raw` exports the optimizer's
last weights instead, which is what the training network holds. `--weights ema` refuses a run that kept no EMA. The export prints
which weights it wrote. A slot whose per-atom energy output passes the head's clamp stops training: zero gradient, flat
finite losses. Use the recipe's learning rates.

A new-slot fine-tune trained without `training.finetune.lora` (the backbone frozen, only the new slot's head and embedding
rows trained) exports with the same command, `scripts/export_finetune_variant.py --adapter <run>/iter_N --out <file>
--name <name> --variant <variant> --theory <theory>`. It writes a head-only variant: the base's weights unchanged plus the
new slot's rows, no adapter tensors. `--merged` and `--onto-release` fold an adapter, so they refuse a run without one and
name the plain export instead. A fine-tune whose result no export tool writes is refused when the config loads: a trainable
backbone (`training.finetune.freeze_backbone: false`), `training.finetune.new_slot.into` without `training.finetune.lora`,
and unknown `training.finetune` keys; the error names the alternative.

## Distillation

`commonchem_distill_*.yaml` train one or several students against a frozen teacher (`teacher_path` in the root, default `./teacher_export`; override it with
`training.hooks.distill.teacher_path=...`, a native checkpoint): the students' final hidden states are matched to the teacher's and, with `teacher_targets: forces_stress`, their
forces and stress too. Several students in one run share one teacher pass per step.

## Training routes

`model.routes` selects which optimized implementations a training run uses. An unknown key or value is refused when the
config loads. Defaults (`configs/chi/model/1.5B_list_gated.yaml`):

| key | values | default |
|---|---|---|
| `fused_list_attention` | `"off"`, `auto`, `kernel` | `auto` (gradient heads on a GPU always run the kernel) |
| `double_backward` | `"off"`, `auto`, `kernel`, `reference` | `auto` (gradient heads only) |
| `fused_image_lists` | `"off"`, `auto`, `kernel` | `auto` (the periodic image lists of each step; `"off"` builds them in torch) |
| `fused_norms`, `fused_swiglu`, `fast_weight_gradient` | `"off"`, `auto`, `kernel` | `"off"` |
| `bf16_backbone` | `true`, `false` | `false`; `commonchem.yaml` sets `true` (default class only; the high-precision class refuses it) |
| `compiled_force_vjp` | `true`, `false` | `false` (gradient heads only) |
| `force_vjp_cuda_graph`, `direct_step_cuda_graph` | `true`, `false` | `true` |

The two CUDA-graph routes also own torch.compile: there is no separate compile switch, and `direct_step_cuda_graph=false`
(direct heads) or `compiled_force_vjp=false` (gradient heads) runs the step eagerly.

`auto` uses the optimized implementation where it applies and reports where it does not; `kernel` refuses instead. Quote
`"off"` in YAML: a bare `off` reads as `false`.

## Megatron-Core trainer

The Megatron-Core trainer (pre-training at scale) needs the `mcore` extra; see [mcore.md](mcore.md).
