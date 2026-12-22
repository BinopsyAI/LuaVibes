#!/usr/bin/env python3
"""Compile, disassemble and recover each file in five official Lua test suites.

The suites are inputs to luac only. No test suite code is executed.
"""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

from targets import ARTIFACTS, fetch
from validate import execute, save_report, signature, source_hashes
from validation_worker import process

SUITES = {
    "5.1": (
        "lua5.1-tests.tar.gz",
        "49e4ca6561f82ea605908c5041ab5fad66ed9930fa0686675bd51b02767f18ad",
    ),
    "5.2": (
        "lua-5.2.2-tests.tar.gz",
        "07c1071c66d9cb4dc80200ed430fc21ebbbccf1f55148b87eb0b9522932e4eb6",
    ),
    "5.3": (
        "lua-5.3.4-tests.tar.gz",
        "b80771238271c72565e5a1183292ef31bd7166414cd0d43a8eb79845fa7f599f",
    ),
    "5.4": (
        "lua-5.4.9-tests.tar.gz",
        "7d971845f545ffc09fbb3128a86b2c6524161c70d0fdf0154a16e8c00c343fca",
    ),
    "5.5": (
        "lua-5.5.1-tests.tar.gz",
        "da07b543872dc0bb2ff12aabd0c248578d78df3eb6b67efdc537a46d455c7f31",
    ),
}


def check(version: str, name: str, data: bytes, stripped: bool, out: Path) -> dict[str, object]:
    compiler = str(ARTIFACTS / "x86_64" / version / "luac")
    label = f"{version}/{name}/" + ("stripped" if stripped else "debug")
    result: dict[str, object] = {"name": label}
    stage = "compile"
    try:
        raw = execute([compiler, *(["-s"] if stripped else []), "-o", "-", "-"], data)[0]
        out.with_suffix(".luac").write_bytes(raw)
        stage = "listing"
        listing = signature(execute([compiler, "-p", "-l", "-l", "-"], raw)[0])
        result["instructions"] = len(listing.splitlines())
        stage = "recover"
        _, output = process(out.with_suffix(".luac"), version, listing, stripped, "little", 64)
        out.with_suffix(".lua").write_text(output)
        stage = "recompile"
        execute([compiler, "-p", "-"], output.encode())
        result["status"] = "passed"
    except Exception as exc:
        result.update(status=stage, reason=str(exc)[-310:])
        print(label, stage, str(exc)[-160:], flush=True)
    return result


def main() -> None:
    revision = source_hashes()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    results = []
    for version, (filename, expected) in SUITES.items():
        path = fetch("https://www.lua.org/tests/" + filename, expected, args.offline)
        out = ARTIFACTS / "validation" / "upstream" / version
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(path) as t:
            for idx, record in enumerate(t):
                if not record.isfile() or not record.name.endswith(".lua"):
                    continue
                member = t.extractfile(record)
                if member is None:
                    raise ValueError("missing test data")
                data = member.read()
                if data.startswith(b"\x1b"):
                    raise ValueError("expected a source file")
                name = Path(record.name).name
                for strip in [False, True]:
                    results.append(
                        check(
                            version,
                            name,
                            data,
                            strip,
                            out / f"{idx}-{name}-{'strip' if strip else 'debug'}.out",
                        )
                    )
        print("compiled suite", filename, flush=True)
    failures = [r for r in results if r["status"] != "passed"]
    summary = {"total": len(results), "failed": len(failures), "results": results}
    save_report(ARTIFACTS / "validation/upstream.json", summary, revision)
    print("cases", len(results), "failures", len(failures))
    if failures or not results:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
