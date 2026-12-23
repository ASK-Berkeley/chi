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
"""The torch range chi trains on, checked at both training entry points (``chi.trainers.toolkit.main``, ``chi.trainers.mcore.pretrain``)."""

from __future__ import annotations


SUPPORTED_TORCH = ((2, 15), (2, 16))  # [low, high): the range the compiled training routes are tested on


def check_torch_version(version: str) -> None:
    """Refuse a torch outside the supported range: below 2.15 the compiled step cannot trace the bf16 backbone's fp32-gradient
    linear and silently runs those layers eagerly (several times slower); 2.16 removed ``torch.jit.script``, which a dependency
    calls at import. Inference does not check."""
    found = tuple(int(p) for p in version.split("+")[0].split(".")[:2])
    (lo, hi) = SUPPORTED_TORCH
    if not lo <= found < hi:
        raise RuntimeError(
            f"chi training needs torch >= {lo[0]}.{lo[1]}, < {hi[0]}.{hi[1]} (found {version}); install the locked environment "
            "(README, Install)."
        )
