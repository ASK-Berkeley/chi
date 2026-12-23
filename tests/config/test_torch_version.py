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
"""Both training entry points refuse a torch outside the supported range before any work starts."""

import pytest
import torch

from chi.config.torch_support import check_torch_version


@pytest.mark.parametrize("version", ["2.15.0+cu132", "2.15.1", "2.15.0a0+git1234"])
def test_supported_torch_accepted(version: str) -> None:
    check_torch_version(version)


@pytest.mark.parametrize("version", ["2.12.0a0+nv26.04", "2.14.1+cu130", "2.16.0", "3.0.0"])
def test_unsupported_torch_refused(version: str) -> None:
    with pytest.raises(RuntimeError, match=r"torch >= 2\.15, < 2\.16 \(found "):
        check_torch_version(version)


def test_installed_torch_supported() -> None:
    check_torch_version(torch.__version__)
