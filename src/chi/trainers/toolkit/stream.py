# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Data stream of the toolkit trainer.

``ChiDataStream`` adapts ``chi.data.microbatch.MicrobatchStream`` to the toolkit
path: DP rank/world from ``torch.distributed``, an explicit resume offset, and
batches left on CPU (the ``TrainingStrategy`` owns the device move).
"""

from __future__ import annotations

import logging
import os
from typing import Any

from chi.data.microbatch import MicrobatchStream
from chi.trainers.shared.distributed import get_rank, get_world_size


__all__ = [
    "CappedReiterable",
    "ChiDataStream",
    "data_parallel_info",
]


class CappedReiterable:
    """Re-iterable view of the first ``n`` batches of a dataloader.

    ``full_validation: false`` caps the val pass at ``eval_iters`` batches; the
    toolkit's ``ValidationConfig`` requires a re-iterable, not a bare iterator.
    """

    def __init__(self, loader: Any, n: int) -> None:
        if n < 1:
            raise ValueError(f"n must be >= 1; got {n}")
        self.loader = loader
        self.n = int(n)

    def __iter__(self) -> Any:
        count = 0
        for batch in self.loader:
            if count >= self.n:
                return
            count += 1
            yield batch

    def __len__(self) -> int:
        try:
            return min(self.n, len(self.loader))
        except TypeError:
            return self.n


class CountedReiterable:
    """Re-iterable view of a val dataloader that LOGS what one pass scored on this rank: ``val pass [rank r]: frames=F atoms=A`` (frames = batch slots with
    ``natoms > 0``). The eval-only test pass uses it so the headline number is provably on the whole split: sum the rank lines (a sampler may pad a rank
    with a few duplicate frames, so the total can exceed the split by a handful). Counting never raises."""

    def __init__(self, loader: Any, tag: str = "") -> None:
        self.loader = loader
        self.tag = tag

    def __iter__(self) -> Any:
        frames = atoms = 0
        for batch in self.loader:
            try:
                n = batch.natoms
                frames += int((n > 0).sum())
                atoms += int(n.sum())
            except (
                AttributeError,
                TypeError,
                RuntimeError,
            ):  # diagnostics only: a batch without natoms counts nothing
                logger.debug("CountedReiterable: batch without a usable natoms")
            yield batch
        rank = data_parallel_info()[1]
        logger.info(
            "val pass [rank %d]%s: frames=%d atoms=%d", rank, f" {self.tag}" if self.tag else "", frames, atoms
        )

    def __len__(self) -> int:
        return len(self.loader)


logger = logging.getLogger(__name__)


def data_parallel_info() -> tuple[int, int]:
    """(num_replicas, rank) from ``torch.distributed``; (1, 0) unlaunched.

    Pure data parallelism — no TP/PP, so world size IS the DP size.
    """
    return get_world_size(), get_rank()


def resolved_save_dir(run_cfg: Any) -> str:
    """The toolkit's checkpoint dir: ``training.checkpoint.save``, else ``<run_output_dir>/checkpoints``."""
    from chi.config.runconfig import run_output_dir

    return str(run_cfg.training.checkpoint.get("save") or os.path.join(run_output_dir(run_cfg), "checkpoints"))


class ChiDataStream(MicrobatchStream):
    """Toolkit adapter of the shared ``MicrobatchStream``.

    See ``chi.data.microbatch.MicrobatchStream`` for the stream / resume
    contract; this adapter only injects the toolkit-environment pieces.

    Args:
        run_cfg: Resolved run config (``build_resolved_config`` output).
        split: ``"train"`` | ``"val"`` | ``"test"`` (``"valid"`` alias accepted).
        num_replicas: DP world size; defaults to ``torch.distributed``.
        rank: DP rank; defaults to ``torch.distributed``.
        start_global_batch: Global sampler-batches already consumed (the resume
            offset). Multi-epoch offsets are mapped to (epoch, within-epoch
            offset) by walking per-epoch batch counts.
        toolkit_batches: Yield unpacked toolkit ``Batch`` objects (distillation) instead of packed ``ChiBatch``.
        model_config: Pre-built model fields (``chi.config.runconfig.make_model_config(run_cfg)``) shared with the model (avoids
            re-deriving the heads spec); built from ``run_cfg`` when omitted.
    """

    def __init__(
        self,
        run_cfg: Any,
        *,
        split: str,
        num_replicas: int | None = None,
        rank: int | None = None,
        start_global_batch: int = 0,
        model_config: Any | None = None,
        toolkit_batches: bool = False,
    ) -> None:
        if num_replicas is None or rank is None:
            dp_world, dp_rank = data_parallel_info()
            num_replicas = dp_world if num_replicas is None else num_replicas
            rank = dp_rank if rank is None else rank
        # Cache per-epoch batch counts next to checkpoints so later resumes only
        # price new epochs: under the RESOLVED save dir, the one the checkpoint hook writes to
        # (training.checkpoint.save, else <run dir>/checkpoints).
        counts_cache = f"{resolved_save_dir(run_cfg)}/epoch_batch_counts.json" if split == "train" else None
        super().__init__(
            run_cfg,
            split=split,
            num_replicas=num_replicas,
            rank=rank,
            start_global_batch=start_global_batch,
            epoch_counts_cache=counts_cache,
            model_config=model_config,
            toolkit_batches=toolkit_batches,
        )
        if self._start_global_batch and self.rank == 0:
            logger.info(
                "train data resume: skipping %d global sampler-batches",
                self._start_global_batch,
            )

    def one_epoch_dataloader(self) -> Any:
        """A sized, single-pass dataloader (validation / exact eval)."""
        return self._make_dataloader(self._build_sampler(self.epoch, 0))
