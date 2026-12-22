#!/usr/bin/env python3
"""Regenerate the small redistributable ABI corpus from verified test sources."""

from __future__ import annotations

import hashlib
import json

from targets import ARTIFACTS, RELEASES, TARGETS
from validate import FIXTURES, execute, signature, trusted


def main() -> None:
    _, source = trusted()["numeric"]
    directory = FIXTURES / "chunks"
    directory.mkdir(exist_ok=True)
    records = {}
    for t in TARGETS.values():
        for v in RELEASES:
            compiler = [*t.runner, str(ARTIFACTS / t.name / v / "luac")]
            for strip in (False, True):
                name = f"{t.name}-{v}-{'strip' if strip else 'debug'}.luac"
                cmd = [*compiler, *(["-s"] if strip else []), "-o", "-", "-"]
                data = execute(cmd, source)[0]
                (directory / name).write_bytes(data)
                text = execute([*compiler, "-l", "-l", "-p", "-"], data)[0]
                records[name] = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "signature": hashlib.sha256(signature(text).encode()).hexdigest(),
                    "endian": t.endian,
                    "bits": t.bits,
                    "strip": strip,
                    "version": v,
                }
    (directory / "manifest.json").write_text(json.dumps(records, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
