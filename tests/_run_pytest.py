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

"""Run pytest from a plain ``python <script>`` entry point.

Useful when a runner executes a script path rather than ``python -m pytest``::

    python tests/_run_pytest.py tests/model -x -q

CPU runs take the torch reference geometry automatically (``preprocess.geometry_kernels``).
Exits with pytest's return code; fails with a clear message if pytest is absent.
"""

from __future__ import annotations

import os
import sys


def main(argv: list[str]) -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        import pytest
    except ImportError:
        print(
            "pytest is not installed in this environment; "
            "install dev dependencies (e.g. `uv sync`) before running the test suite.",
            file=sys.stderr,
        )
        return 2
    return int(pytest.main(argv))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
