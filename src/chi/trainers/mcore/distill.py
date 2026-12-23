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

"""Alias of :mod:`chi.distill.distill`, the distillation core shared by the Megatron and the toolkit
trainers. Every public AND private name is re-exported (``import *`` plus the underscore helpers)."""

from chi.distill import distill as _shared
from chi.distill.distill import *  # noqa: F401,F403
from chi.distill.distill import __all__  # noqa: F401


globals().update({k: v for k, v in vars(_shared).items() if not k.startswith("__")})
