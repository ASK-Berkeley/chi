# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Workarounds for nvalchemi-toolkit behaviours Chi depends on.

Each entry names the toolkit version it was written against so it can be
retested (and deleted) on a bump. The toolkit requirement lives in
``pyproject.toml`` (``dependencies``).
"""

from __future__ import annotations

from typing import Any

import torch


__all__ = ["attach_node_property"]


def attach_node_property(data: Any, name: str, value: torch.Tensor) -> None:
    """Attach a per-atom field so it survives ``Batch.from_data_list`` UNCONDITIONALLY.

    HARDENING, not a bug fix — read this before concluding any run was affected.
    A bare ``add_node_property`` survives or is dropped depending on what happens
    to the same ``AtomicData`` *afterwards*, and the production path happens to do
    the right thing. This helper removes that dependence.

    Against nvalchemi-toolkit ``0.2.0-rc`` (pydantic 2.12.5):

    - ``Batch.from_data_list`` discovers WHICH keys to collate from
      ``data_list[0].model_dump(exclude_none=True)``, and classifies each
      discovered key's level from ``__node_keys__``.
    - ``add_node_property`` registers ``name`` in ``__node_keys__`` but writes the
      value with ``object.__setattr__`` (``atomic_data.py``, deliberately
      bypassing validation), so it lands in ``__dict__`` and NOT in
      ``__pydantic_extra__`` — invisible to ``model_dump``. The key is never
      discovered and the field is dropped entirely (not misclassified: dropped).
    - Any later pydantic-VALIDATED ``setattr`` on the same object triggers
      ``validate_assignment``, which migrates the stray ``__dict__`` entry into
      ``__pydantic_extra__`` — retroactively rescuing it.

    Measured (bool node property, through ``pack_batch``)::

        add_node_property only                    -> dropped
        add_node_property then add_system_property -> survives, values intact
        add_system_property then add_node_property -> dropped

    ``MultiToolkitDataset.__getitem__`` attaches node properties and then
    ALWAYS calls ``add_system_property("dataset_id", ...)``, so the production
    path has always been in the middle case and ``fixed`` has always arrived
    intact (confirmed against real oc20_id data: 389/572 fixed atoms, matching
    disk). What was genuinely broken was a test fixture that attached after its
    trailing ``add_system_property``.

    Doing the validated ``setattr`` here makes correctness independent of what a
    caller does next.

    CAVEATS:
    - Cost: the ``setattr`` re-enters the validation path ``add_node_property``
      deliberately skips (roughly +50% on ``AtomicData`` construction per
      attached property). Absorbed by dataloader workers; measure before adding
      this to a hot loop.
    - Float dtypes: for a float property whose dtype differs from
      ``positions.dtype``, the toolkit's fp-consistency hook re-casts into
      ``__dict__``, leaving copies in both stores. Collation reads the attribute,
      so batch values stay correct, but prefer bool/int properties. The only
      production user (``fixed``) is bool.
    """
    data.add_node_property(name, value)
    # The validated setattr: migrates the value into __pydantic_extra__ so
    # model_dump (and hence from_data_list's key discovery) can see it.
    # __node_keys__, already set above, is what then classifies it as node-level.
    setattr(data, name, value)
