# The Megatron-Core trainer

`chi.trainers.mcore` trains the Chi network under Megatron-Core: Megatron's data-parallel wrapper, distributed optimizer, distributed
checkpointing (`torch_dist`), pretrain loop, learning-rate schedules and microbatching drive the same network and the same losses
as the toolkit trainer (`chi.trainers.toolkit`).

```bash
# the cluster file with your two paths, see below
torchrun --standalone --nproc-per-node=8 -m chi.trainers.mcore.pretrain -c configs/chi/commonchem.yaml cluster=<name> [hydra overrides]
```

The two site paths are set as for the toolkit trainer (a cluster file or `cluster.data_path_full=... cluster.run_dir=...`, see
[training.md](training.md)).

On a node shared by many processes set `data.packing.require_staged_index=true` so a missing staged sampler index stops the run
instead of every process building the epoch index in host RAM (the keys are listed in [training.md](training.md)).

It needs the `mcore` extra (Megatron-Core at the pinned commit; Transformer Engine for the optimizer, see below).

## Install

`uv sync --extra cu13 --extra mcore` also builds Transformer Engine 2.14 from source (about 10 minutes; set `MAX_JOBS` on small
hosts). The build finds `nvcc` only through `CUDA_HOME`, `PATH` or `/usr/local/cuda`. Without a CUDA 13 toolkit on the host,
the compiler wheels work; from the repository root:

```bash
uv pip install --target cuda13 'nvidia-cuda-nvcc==13.2.*' 'nvidia-cuda-crt==13.2.*' 'nvidia-cuda-cccl==13.2.*' \
    'nvidia-nvvm==13.2.*' 'nvidia-cuda-runtime==13.2.*'
CUDA_HOME=$PWD/cuda13/nvidia/cu13 uv sync --extra cu13 --extra mcore
```

## What runs

`chi.trainers.mcore.model.McoreChiModel` is a `MegatronModule` around `chi.trainers.toolkit.model.ChiTrainModel`, the toolkit trainer's module: the
model package's training network (`build_training_potential`) plus the trainer's per-task losses. There is no second
implementation of the network: the decoder, the list attention, the heads and the losses are the model package's and
`chi.trainers.toolkit`'s, built and prepared in the toolkit trainer's order (`chi.trainers.mcore.model.build_mcore_model`):

1. the network from the run config (construction fields -> `ChiConfig`, run-time options bound at build);
2. `training.hooks.init_from_checkpoint` on a fresh run (a native Chi checkpoint's weights);
3. the training routes of `chi.trainers.toolkit.routes.training_routes` (precision line, fused kernels, double backward, compiled force vjp);
4. under `bf16-backbone-fp32-residual`, the masters of the bf16-stored weights rounded to bf16.

Parameter and checkpoint names are those of `ChiTrainModel` (`potential.<native name>`, the loss coefficients under
`group_losses.*`, a distillation student's projection under `distill_proj.*`), so the optimizer parameter groups, the weight-decay
policy and the checkpoint interchange match the same names in both trainers. `chi.trainers.mcore.model.native_state_dict` turns a Megatron
module state dict into the native names (`ChiModel.potential.load_state_dict`).

Precision: Megatron always runs fp32 (no `--bf16` / `--fp16`). The network keeps fp32 masters; the bf16-backbone policy is the
model package's `Bf16Backbone` training route (bf16 GEMM operands rounded from the masters at use), the same numerics as the
toolkit trainer. `McoreChiModel.bfloat16()` / `.half()` refuse, so no `Float16Module` cast can downcast the fp64 normaliser and
element-reference tables.

Transformer Engine: the async step boundary (the gradient clip and the spike skip decided on the device, no host sync per step) uses
Transformer Engine's `FusedAdam` with `capturable=True`; that is the trainer's only use of Transformer Engine.

Weight decay: under a `training.optimizer.wd_policy` (the shipped roots set one) both trainers decide per parameter name with the
same predicate (`chi.trainers.shared.wd_policy.wd_excluded`). Without one, each trainer keeps its own default: the Megatron trainer applies
Megatron's rule (1-D parameters and biases undecayed), the toolkit trainer also exempts `ChiTrainModel.no_weight_decay()` (so the
embedding tables, decayed under Megatron's rule, are not decayed by the toolkit). Set a policy to train the same parameters with
weight decay in both.

Environment: the model package's CuTe kernels accept only the CuTe DSL release they were gated on (`nvidia-cutlass-dsl` 4.9.0 for
this release) and refuse any other with an error. A Megatron container that ships another DSL release needs the accepted one
first on the path for this trainer.

## Status of the equivalence with the toolkit trainer

Checked on synthetic packed batches at 768 x 6, one GPU, the same initial weights and batches, Megatron's data-parallel wrapper and
distributed optimizer against the toolkit trainer's module under plain torch AdamW:

- the torch reference kernels (`kernel_impl=reference`, fp32): the weights stay bitwise equal through the updates and the losses
  agree to fp64 rounding over 20 steps;
- the kernel line (the fp32 policy and the bf16 backbone): the kernel line is not run-to-run deterministic. After one update the
  number of weights where the Megatron and toolkit trainers differ is of the same order as where two identical runs of one trainer
  differ (that number itself varies several-fold between runs); over 20 steps the Megatron-vs-toolkit loss difference is within
  the run-to-run spread of identical runs.

## What is not supported (compared with the toolkit trainer)

- **Tensor, pipeline, context and expert parallelism.** The network has no tensor- or pipeline-parallel form; the trainer is data
  parallel only, and `training.parallel.*` sizes other than 1 raise. No shipped recipe used them.
- **Transformer Engine's fused linears and norms inside the decoder.** The decoder runs the model package's own kernels (the CuTe
  routes of the training routes), the same ones the toolkit trainer runs.
- **Megatron's per-layer CUDA graphs** (`training.hooks.cuda_graphs`): they capture the layers of a Megatron `TransformerBlock`,
  which the network does not have; `impl` other than `none` raises. The network's own graph routes (`DirectStepCudaGraph`,
  `ForceVjpCudaGraph`) are left out under Megatron for now: they record gradient-producing regions that have not been validated
  against Megatron's bucketed gradient hooks. Under the Megatron trainer the step therefore runs without the direct-step
  CUDA graph.
- **Resuming from a Megatron checkpoint with Megatron layer names.** Such a checkpoint's tensor names and layout (fused QKV with the radial gate folded
  in, Megatron layer names) differ. Convert the run's weights to a native Chi checkpoint and start from it with
  `training.hooks.init_from_checkpoint` (weights only: the optimizer state does not carry over).
- **The train-weighted per-dataset validation loss** (`val/id/*`): it needs a per-sample loss, which the toolkit trainer's losses
  do not expose; the per-task validation losses and metrics are logged.

## Moving a run between the trainers

Switching trainers in the middle of a run (carrying the optimizer and scheduler state across) is not supported yet. Start the
other trainer from a native Chi checkpoint of the run's weights instead, passed as `training.hooks.init_from_checkpoint` (a
Megatron run exports one with `scripts/export_mcore_checkpoint.py`). A full-state converter is
not available yet; a toolkit checkpoint written with ZeRO-1 optimizer slices (`optim_rank*.pt`, an empty `optimizers`
list) resumes only at the world size that wrote it (see the module docstring of `chi.trainers.toolkit.hooks.checkpoint`).
