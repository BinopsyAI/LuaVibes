#!/usr/bin/env python3
"""Run luavibes inside one of the built Python environments."""

from __future__ import annotations

import argparse
import subprocess
import sys

from build_targets import python_command, python_env
from targets import TARGETS


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
    p.add_argument("--arch", required=True, choices=TARGETS)
    options, cli = p.parse_known_args()
    t = TARGETS[options.arch]
    if not (t.runtime / "bin/python3").is_file():
        p.error(f"first run python tools/build_targets.py --arch {t.name}")
    proc = subprocess.run(
        [*python_command(t), "-m", "luavibes", *cli], env=python_env(t), check=False
    )
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
