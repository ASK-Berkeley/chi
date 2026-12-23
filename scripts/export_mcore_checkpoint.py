# SPDX-License-Identifier: Apache-2.0
"""Export a Megatron-Core training checkpoint (``torch_dist``, with its EMA sidecar) to a native Chi checkpoint.

The Megatron module's tensors are the network's under the native names behind the fixed ``potential.`` prefix
(:func:`chi.trainers.mcore.model.native_state_dict`), so the export is a strict copy into ``ChiModel(config).potential``:

1. initialise a single-rank process group and Megatron's parallel state, build the module the run trained
   (:func:`chi.trainers.mcore.model.build_mcore_model`, no ``init_from_checkpoint``);
2. load the ``torch_dist`` checkpoint (skipped with ``--ema-only``);
3. overlay the EMA shadow (``ema/iter_XXXXXXX/rank_00000.pt``, in trainable-parameter order; skipped with ``--raw``);
4. write the native checkpoint (:func:`chi.export.checkpoint.write_native`: a strict copy into ``ChiModel(config).potential``, saved,
   reloaded and checked tensor by tensor); a distillation student's projection goes to ``distill_proj.safetensors`` beside it.

The core (steps 3-4) is shared with the toolkit trainer's exporter (:mod:`chi.export.checkpoint`).

    torchrun --standalone --nproc-per-node=1 scripts/export_mcore_checkpoint.py \\
        --ckpt <run checkpoint dir> --config configs/chi/commonchem.yaml [--iteration N] [--out <file>] [--override k=v ...]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.transformer.transformer_config import TransformerConfig
from torch.distributed.elastic.multiprocessing.errors import record

from chi.config.runconfig import build_resolved_config, make_model_config, set_active_run_config
from chi.export.checkpoint import overlay_ema, write_native
from chi.trainers.mcore.model import build_mcore_model, native_state_dict
from chi.trainers.mcore.training_features import _iter_trainable_params
from chi.trainers.toolkit.model_build import split_model_config


@record  # under torchrun, a failure's traceback goes into the launcher's error summary (not only "error_file: <N/A>")
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True, help="the run's checkpoint dir (iter_XXXXXXX/ and ema/)")
    ap.add_argument("--config", required=True, help="the run's root config")
    ap.add_argument("--iteration", type=int, default=None, help="default: latest_checkpointed_iteration.txt")
    ap.add_argument(
        "--out", default=None, help="native checkpoint file (default: <ckpt>/native_iter_XXXXXXX.safetensors)"
    )
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE", help="Hydra override (repeatable)")
    ap.add_argument("--raw", action="store_true", help="export the raw training weights (no EMA overlay)")
    ap.add_argument(
        "--ema-only", action="store_true", help="no torch_dist load: every trainable tensor comes from the EMA"
    )
    args = ap.parse_args()
    if args.raw and args.ema_only:
        raise SystemExit("--raw and --ema-only exclude each other")

    ckpt = Path(args.ckpt)
    iteration = args.iteration
    if iteration is None:
        iteration = int((ckpt / "latest_checkpointed_iteration.txt").read_text().strip())
    out = Path(args.out) if args.out else ckpt / f"native_iter_{iteration:07d}.safetensors"

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29511")
    torch.distributed.init_process_group("nccl", rank=0, world_size=1)
    torch.cuda.set_device(0)
    parallel_state.initialize_model_parallel()
    device = torch.device("cuda", 0)

    root = Path(args.config).resolve()
    with initialize_config_dir(config_dir=str(root.parent), version_base=None):
        run_cfg = build_resolved_config(compose(config_name=root.stem, overrides=args.override), world_size=1)
    set_active_run_config(run_cfg)
    m = run_cfg.model
    tcfg = TransformerConfig(
        num_layers=int(m.num_hidden_layers),
        hidden_size=int(m.hidden_size),
        num_attention_heads=int(m.num_attention_heads),
        use_cpu_initialization=True,
    )
    model, _ = build_mcore_model(run_cfg, tcfg, device=device, init_from=None)

    if not args.ema_only:
        iter_dir = ckpt / f"iter_{iteration:07d}"
        # a chi.trainers.mcore.pretrain checkpoint is Megatron's full training state ({"model": ..., "optimizer": ..., "args": ...}); request
        # the module under "model", as Megatron's own load does, and take that part (load merges the common state into the result)
        loaded = dist_checkpointing.load({"model": model.sharded_state_dict()}, str(iter_dir))["model"]
        model.load_state_dict(loaded, strict=True)
        print(f"[ckpt] loaded {iter_dir}")
    if not args.raw:
        ema_path = ckpt / "ema" / f"iter_{iteration:07d}" / "rank_00000.pt"
        ema = torch.load(str(ema_path), map_location="cpu", weights_only=False)
        n = overlay_ema(list(_iter_trainable_params(model)), ema["shadow"])
        print(f"[ema] overlaid {n} tensors (decay={ema.get('decay')}, num_updates={ema.get('num_updates')})")

    construction, _, _ = split_model_config(make_model_config(run_cfg, trainer="mcore"))
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    proj = {k[len("distill_proj.") :]: v for k, v in state.items() if k.startswith("distill_proj.")}
    written = write_native(
        construction, native_state_dict(state), out, weights="raw" if args.raw else "ema", distill_proj=proj or None
    )
    print(
        f"[export] native checkpoint {written.path} ({written.tensors} tensors, {written.weights} weights, reload bitwise)"
    )
    if written.distill_proj:
        print(f"[export] distillation projection {written.distill_proj}")
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
