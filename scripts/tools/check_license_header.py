# SPDX-License-Identifier: Apache-2.0
"""Check the file headers: one of the two accepted forms.

* the NVIDIA header (files that were in the repository before this one): ``NVIDIA_LINE`` directly followed by ``LICENSE_LINE``, or
* the plain header (files added later): ``LICENSE_LINE`` alone.

Every ``.py`` / ``.yaml`` / ``.yml`` / ``.sh`` file (empty files excepted) carries one of them in its first lines. A checker cannot know a
file's age, so both forms pass; what fails is a missing license line, or an NVIDIA copyright line that is not exactly the NVIDIA header
(a different year or wording, or not directly followed by the license line). NOTICE and ``.licenses/`` are third-party notice files and skipped;
third-party attribution lines (SPDX snippets) are not touched.

    python scripts/tools/check_license_header.py [FILE ...]      # default: every tracked file
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


HEADER_LINES = 12
REQUIRED_SUFFIXES = {".py", ".yaml", ".yml", ".sh"}
EXEMPT = ("NOTICE", ".licenses/")
NVIDIA_LINE = "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved."
LICENSE_LINE = "# SPDX-License-Identifier: Apache-2.0"
_COPYRIGHT_NVIDIA = re.compile(r"^\W*(SPDX-FileCopyrightText:\s*)?Copyright\s*(\(c\)|©)?.*\bNVIDIA\b", re.IGNORECASE)


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], check=True, capture_output=True, text=True).stdout
    return out.splitlines()


def check_file(path: str) -> list[str]:
    """The problems of one file's header (empty list: fine)."""
    if path.startswith(EXEMPT):
        return []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    head = text.splitlines()[:HEADER_LINES]
    problems = []
    for i, line in enumerate(head):
        if not _COPYRIGHT_NVIDIA.search(line):
            continue
        if line.strip() != NVIDIA_LINE or head[i + 1 : i + 2] != [LICENSE_LINE]:
            problems.append(
                f"{path}:{i + 1}: NVIDIA copyright line is not the NVIDIA header (the line, then '{LICENSE_LINE}')"
            )
    if text.strip() and Path(path).suffix in REQUIRED_SUFFIXES and LICENSE_LINE not in (line.strip() for line in head):
        problems.append(f"{path}: missing '{LICENSE_LINE}' in the first {HEADER_LINES} lines")
    return problems


def main(argv: list[str]) -> int:
    problems = [p for f in (argv or tracked_files()) for p in check_file(f)]
    for p in problems:
        print(p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
