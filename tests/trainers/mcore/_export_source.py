# SPDX-License-Identifier: Apache-2.0
"""Helper of ``test_export_real_checkpoint.py`` (one process, a GPU): the exported native files vs the checkpoint's own tensors.

The source is read WITHOUT Megatron's loader or the exporter: ``torch.distributed.checkpoint``'s ``dcp_to_torch_save`` turns the
``torch_dist`` iteration dir into one flat dict, whose model entries carry the module's state-dict names; the EMA file is the
trainable parameters (in the trainer's order, under every name of a tied one) replaced by the EMA shadow. Prints ``SOURCE_MATCH <label> <n> tensors`` per file and
raises on any difference. argv: <ckpt dir> <iteration> <ema file> <raw file> <hydra override>...
"""

import os
import sys
import tempfile

import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save


def main() -> None:
    ckpt, iteration, ema_file, raw_file, *overrides = sys.argv[1:]
    iteration = int(iteration)
    from hydra import compose, initialize_config_dir
    from megatron.core import parallel_state
    from megatron.core.transformer.transformer_config import TransformerConfig
    from nvalchemi_models.models.chi import ChiModel

    from chi.config.runconfig import build_resolved_config, set_active_run_config
    from chi.trainers.mcore.model import build_mcore_model, native_state_dict
    from chi.trainers.mcore.training_features import _iter_trainable_params

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29533", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0")
    torch.distributed.init_process_group("nccl", rank=0, world_size=1)
    torch.cuda.set_device(0)
    parallel_state.initialize_model_parallel()
    root = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "configs", "chi"
    )
    with initialize_config_dir(config_dir=root, version_base=None):
        run_cfg = build_resolved_config(compose(config_name="commonchem", overrides=overrides), world_size=1)
    set_active_run_config(run_cfg)
    m = run_cfg.model
    tcfg = TransformerConfig(
        num_layers=int(m.num_hidden_layers),
        hidden_size=int(m.hidden_size),
        num_attention_heads=int(m.num_attention_heads),
        use_cpu_initialization=True,
    )
    model, _ = build_mcore_model(run_cfg, tcfg, device=torch.device("cuda", 0), init_from=None)
    # every name of each parameter: a tied module (the embedding envelopes, two names) appears under each in the state dict
    names: dict[int, list[str]] = {}
    for n, p in model.named_parameters(remove_duplicate=False):
        names.setdefault(id(p), []).append(n)
    trainable = [names[id(p)] for p in _iter_trainable_params(model)]

    with tempfile.TemporaryDirectory() as tmp:
        flat_path = os.path.join(tmp, "flat.pt")
        dcp_to_torch_save(os.path.join(ckpt, f"iter_{iteration:07d}"), flat_path)
        flat = torch.load(flat_path, map_location="cpu", weights_only=False)
    keys = [k for k, v in model.state_dict().items() if isinstance(v, torch.Tensor)]
    missing = [k for k in keys if k not in flat]
    if missing:
        raise AssertionError(
            f"{len(missing)} module keys not in the checkpoint's flat dict, e.g. {missing[:4]}; "
            f"its keys e.g. {sorted(flat)[:6]}"
        )
    raw = {k: flat[k] for k in keys}
    shadow = torch.load(os.path.join(ckpt, "ema", f"iter_{iteration:07d}", "rank_00000.pt"), weights_only=False)[
        "shadow"
    ]
    if len(shadow) != len(trainable):
        raise AssertionError(f"EMA shadow {len(shadow)} tensors, {len(trainable)} trainable parameters")
    ema = dict(raw)
    for aliases, s in zip(trainable, shadow, strict=True):
        for name in aliases:
            ema[name] = s.to(dtype=raw[name].dtype)
    for label, path, source in (("ema", ema_file, ema), ("raw", raw_file, raw)):
        expected = native_state_dict(source)
        got = ChiModel.from_checkpoint(path, device="cpu").potential.state_dict()
        if set(got) != set(expected):
            raise AssertionError(
                f"{label}: key sets differ: only file {sorted(set(got) - set(expected))[:4]}, "
                f"only source {sorted(set(expected) - set(got))[:4]}"
            )
        bad = [k for k in expected if got[k].dtype != expected[k].dtype or not torch.equal(got[k], expected[k].cpu())]
        if bad:
            raise AssertionError(f"{label}: {len(bad)} tensors differ from the source state, e.g. {bad[:4]}")
        print(f"SOURCE_MATCH {label} {len(expected)} tensors", flush=True)
    moved = sum(int(not torch.equal(ema[a[0]], raw[a[0]])) for a in trainable)
    print(f"SOURCE_EMA_MOVED {moved} of {len(trainable)} trainable tensors", flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
