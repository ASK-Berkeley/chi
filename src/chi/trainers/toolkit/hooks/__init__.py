# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The training hooks of the toolkit trainer; :func:`build_hooks` assembles the list a run registers."""

from chi.trainers.toolkit.hooks.build import build_hooks, uses_gradient_accumulation
from chi.trainers.toolkit.hooks.checkpoint import CheckpointHook, latest_checkpoint_step, restore_strategy_state
from chi.trainers.toolkit.hooks.compile_cache import (
    CompileCacheHook,
    compile_cache_key,
    compile_cache_payload,
    compile_cache_summary,
    stage_compile_cache,
)
from chi.trainers.toolkit.hooks.ddp import ChiDDPHook
from chi.trainers.toolkit.hooks.ema_hook import EMAUpdateHook, LocalShardEMAHook, wrap_validation_fn_with_ema
from chi.trainers.toolkit.hooks.jsonl_hook import JsonlStepHook
from chi.trainers.toolkit.hooks.profile import TraceHook
from chi.trainers.toolkit.hooks.update import (
    ConsoleLogHook,
    FirstStepGradCheckHook,
    GradAccumulationHook,
    GradClipHook,
    GradLossSpikeSkipHook,
    SpikeSkipper,
)
from chi.trainers.toolkit.hooks.vallog import EarlyStopDone, ValLogHook
from chi.trainers.toolkit.hooks.walltime import StepSaver, WallTimeSaveDone, WallTimeSaveHook
from chi.trainers.toolkit.hooks.wandb import WandbHook, reduced_means


__all__ = [
    "ChiDDPHook",
    "CheckpointHook",
    "CompileCacheHook",
    "ConsoleLogHook",
    "EMAUpdateHook",
    "EarlyStopDone",
    "FirstStepGradCheckHook",
    "GradAccumulationHook",
    "GradClipHook",
    "GradLossSpikeSkipHook",
    "JsonlStepHook",
    "LocalShardEMAHook",
    "SpikeSkipper",
    "StepSaver",
    "TraceHook",
    "ValLogHook",
    "WallTimeSaveDone",
    "WallTimeSaveHook",
    "WandbHook",
    "build_hooks",
    "compile_cache_key",
    "compile_cache_payload",
    "compile_cache_summary",
    "latest_checkpoint_step",
    "reduced_means",
    "restore_strategy_state",
    "stage_compile_cache",
    "uses_gradient_accumulation",
    "wrap_validation_fn_with_ema",
]
