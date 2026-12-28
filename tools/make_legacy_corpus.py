#!/usr/bin/env python3
"""Rebuild the small, portable stack-VM and Lua 5.0 disassembly corpus."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from build_legacy import matches
from check_legacy import compare_listing, compile_source, examples, modes
from targets import ROOT, TARGETS

from luavibes import listing, load

CASES = [
    ("2.4", "x86", "debug", "sample"),
    ("2.5", "armv7", "plain", "record"),
    ("3.0", "ppc64", "debug", "while"),
    ("3.1", "x86", "debug", "sample"),
    ("3.1", "aarch64", "plain", "literal"),
    ("3.2.1", "riscv64", "debug", "varargs"),
    ("3.2.2", "mips64", "native", "sample"),
    ("4.0", "x86", "strip", "generic"),
    ("4.0.1", "ppc64", "debug", "literal"),
    ("4.0.1", "x86_64", "debug", "closure"),
    ("5.0", "armv7", "debug", "while_6_0"),
    ("5.0", "armv7", "strip", "while_6_0"),
    ("5.0.1", "riscv64", "debug", "holes"),
    ("5.0.2", "aarch64", "debug", "generic_capture"),
    ("5.0.2", "x86", "strip", "generic_capture"),
    ("5.0.3", "ppc64", "debug", "capture"),
    ("5.0.3", "x86_64", "strip", "capture"),
    ("5.0.3", "mips64", "strip", "open"),
]


def write_corpus(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for version, name, mode, sample in CASES:
        target = TARGETS[name]
        if not matches(version, target):
            raise ValueError(f"build {name} {version} first")
        data, ref = compile_source(
            version, target, dict(examples(version))[sample], modes(version)[mode]
        )
        chunk = load(data)
        count = compare_listing(version, listing(chunk), ref, stripped=mode == "strip")
        filename = f"{name}-{version}-{mode}.luac"
        if filename in manifest:
            raise ValueError(f"duplicate case name {filename}")
        (dest / filename).write_bytes(data)
        manifest[filename] = dict(
            sha256=hashlib.sha256(data).hexdigest(),
            version=chunk.version,
            instructions=count,
            source=sample,
            compiler=version,
            producer=name,
            mode=mode,
        )
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    write_corpus(ROOT / "tests/fixtures/legacy")
