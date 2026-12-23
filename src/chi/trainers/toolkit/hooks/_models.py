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

"""Which module of a toolkit ``models`` mapping is the trained one, and the parameter-name prefix of its network."""

from __future__ import annotations

from typing import Any


__all__ = ["POTENTIAL_PREFIX", "TRAINED_MODEL_KEYS", "strip_potential_prefix", "trained_model"]

TRAINED_MODEL_KEYS = ("main", "student")
# ``ChiTrainModel`` holds its network as ``.potential``, so its parameter / state-dict names start with this.
POTENTIAL_PREFIX = "potential."


def trained_model(models: Any, key: str | None = None) -> Any:
    """The trained module of ``models`` (``key`` first when given, else ``"main"``, else ``"student"``); ``None`` when
    ``models`` is not a mapping or holds neither."""
    if not isinstance(models, dict):
        return None
    for k in ((key,) if key else ()) + TRAINED_MODEL_KEYS:
        if k in models:
            return models[k]
    return None


def strip_potential_prefix(name: str) -> str:
    """``potential.model.layers.0...`` -> ``model.layers.0...``: the network-relative name every name-matching helper
    (precision roles, module buckets) is written against. Names without the prefix pass through."""
    return name.removeprefix(POTENTIAL_PREFIX)
