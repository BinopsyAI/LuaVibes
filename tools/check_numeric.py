#!/usr/bin/env python3
"""Exercise 32-bit Lua number layouts on little- and big-endian Linux builds."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from build_numeric import build, directory
from targets import ARTIFACTS, CACHE, RELEASES, TARGETS, Target
from validate import execute, save_report, signature, source_hashes, trusted
from validation_worker import process

from luavibes import load


def check(t: Target, version: str, source: bytes) -> int:
    release = RELEASES[version][0]
    build(release, t)
    src = directory(release, t)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        lua = [*t.runner, str(src / "lua"), "-"]
        compiler = [*t.runner, str(src / "luac")]
        expected = execute(lua, source)
        for strip in (False, True):
            options = [*compiler, *(["-s"] if strip else []), "-o", "-", "-"]
            data = execute(options, source)[0]
            header = load(data).header
            if header.number_size != 4 or (version >= "5.3" and header.integer_size != 4):
                raise ValueError(f"wrong numeric configuration: {header}")
            path = Path(tmp) / "test.luac"
            path.write_bytes(data)
            listing = execute([*compiler, "-l", "-l", "-p", "-"], data)[0]
            _, output = process(path, version, signature(listing), strip, t.endian, t.bits)
            back = execute(options, output.encode())[0]
            if execute(lua, back) != expected:
                raise ValueError(f"{t.name} {version}: numeric round trip failed")
    print(f"{t.name} {version} float32 debug and stripped passed", flush=True)
    return 2


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all", action="store_true", help="test all seven Linux targets")
    args = p.parse_args()
    revision = source_hashes()
    fixtures = trusted()
    results = {}
    for target in tuple(TARGETS) if args.all else ("armv7", "ppc64"):
        for version in RELEASES:
            source = fixtures["numeric"][1]
            if version >= "5.3":
                source += b"\nprint(0x80000000,0x7fffffff,-16777217,16777217,math.type(5.0))\n"
            results[f"{target}-{version}"] = check(TARGETS[target], version, source)
    report = ARTIFACTS / "validation/numeric.json"
    save_report(report, {"results": results}, revision)


if __name__ == "__main__":
    main()
