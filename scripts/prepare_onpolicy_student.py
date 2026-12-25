# SPDX-License-Identifier: Apache-2.0
"""A released model's preset as the student of on-policy distillation (``chi.distill.student_root``).

    python scripts/prepare_onpolicy_student.py <release>/model.safetensors omol <out_dir> [--name local_student] [--configs configs/chi]

Writes ``<out_dir>/<preset>_slot.safetensors`` (the 1-slot student) and ``<configs>/<name>.yaml`` (its training root, which
``configs/chi/onpolicy_distill.yaml`` builds on). Train it with ``training.hooks.init_from_checkpoint=<out_dir>/<preset>_slot.safetensors``.
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    from chi.distill.student_root import STUDENT_CONFIG

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("release_file")
    ap.add_argument("preset")
    ap.add_argument("out_dir")
    ap.add_argument("--name", default=STUDENT_CONFIG)
    ap.add_argument("--configs", default="configs/chi")
    a = ap.parse_args(argv)
    from nvalchemi_models.models.chi._presets import PresetError

    from chi.distill.student_root import write_student_root
    from chi.export.release_slot import SlotCutError

    try:
        info = write_student_root(a.release_file, a.preset, a.out_dir, name=a.name, configs=a.configs)
    except (SlotCutError, PresetError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
