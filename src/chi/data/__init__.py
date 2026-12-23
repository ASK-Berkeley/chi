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

"""Public data helpers for the ALCHEMI toolkit migration."""

from __future__ import annotations

from .adapters import (
    adapt_input,
    dataset_id_to_name,
    dataset_key_to_id_from_config,
    max_atoms_in_toolkit_batch,
    toolkit_output_names,
    toolkit_target_field_map,
)
from .batch import ChiBatch
from .batch_sampler import (
    ToolkitBatchSampler,
    collate_toolkit_atom_budget_samples,
    make_toolkit_atom_budget_dataloader,
    megatron_data_parallel_sampler_kwargs,
)
from .microbatch import MicrobatchStream, collate_samples
from .multi_dataset import MultiToolkitDataset, compute_sampling_ratios
from .packing import pack_batch, scatter_packed_nodes
from .reader_factory import is_zarr_src, make_reader
from .toolkit_compat import attach_node_property
from .transforms import rotation_transform
from .zarr_reader import ZarrReader


__all__ = [
    "ZarrReader",
    "MicrobatchStream",
    "ChiBatch",
    "MultiToolkitDataset",
    "ToolkitBatchSampler",
    "collate_samples",
    "collate_toolkit_atom_budget_samples",
    "compute_sampling_ratios",
    "adapt_input",
    "attach_node_property",
    "dataset_id_to_name",
    "dataset_key_to_id_from_config",
    "is_zarr_src",
    "make_reader",
    "make_toolkit_atom_budget_dataloader",
    "max_atoms_in_toolkit_batch",
    "megatron_data_parallel_sampler_kwargs",
    "pack_batch",
    "rotation_transform",
    "scatter_packed_nodes",
    "toolkit_output_names",
    "toolkit_target_field_map",
]
