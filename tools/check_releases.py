#!/usr/bin/env python3
"""Build each pinned upstream patch release and check its own compiler and VM."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import tempfile
from pathlib import Path

from targets import ARTIFACTS, CACHE, TARGETS, TOOLS, digest, fetch, run_logged, unpack
from validate import execute, save_report, signature, source_hashes, trusted

from luavibes import decompile, load
from luavibes.disassembler.operands import operands
from luavibes.opcodes import instructions

OUT = CACHE / "patch-releases"


def compiler(release: str, sha: str, offline: bool) -> Path:
    t = TARGETS["x86_64"]
    archive = fetch(f"https://www.lua.org/ftp/lua-{release}.tar.gz", sha, offline)
    dest = OUT / release
    dest.mkdir(exist_ok=True, parents=True)
    receipt = dest / "receipt.json"
    if receipt.is_file():
        prior = json.loads(receipt.read_text())
        if prior["archive"] == sha and all(
            (dest / f).exists() and digest(dest / f) == prior[f] for f in ("lua", "luac")
        ):
            return dest
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        unpack(archive, Path(tmp))
        src = Path(tmp) / f"lua-{release}" / "src"
        flags = "-O1 -std=gnu99 -DLUA_USE_POSIX"
        cmd = [
            "make",
            "-j2",
            "all",
            f"CC={t.tool('gcc')}",
            f"AR={t.tool('ar')} rcsD",
            f"RANLIB={t.tool('ranlib')} -D",
            f"CFLAGS={flags}",
            "MYLDFLAGS=-static",
            "LDFLAGS=-static",
        ]
        run_logged(cmd, src, dest / "build.log", env={**os.environ, "SOURCE_DATE_EPOCH": "0"})
        manifest = {"archive": sha, "flags": flags}
        for file in ("lua", "luac"):
            t.check_elf(src / file)
            if release.encode() not in b"".join(execute([str(src / file), "-v"])):
                raise RuntimeError(f"unexpected {file} version for {release}")
            shutil.copy2(src / file, dest / file)
            manifest[file] = digest(dest / file)
        receipt.write_text(json.dumps(manifest, indent=2) + "\n")
    return dest


def check(release: str, sha: str, offline: bool, cases: dict[str, tuple[str, bytes]]) -> dict:
    version = release[:3]
    exe = compiler(release, sha, offline)
    luac = str(exe / "luac")
    # The fixtures here are reviewed, not arbitrary input chunks. Distinguish
    # an error already raised by the original VM from a decompiler regression.
    lua = [
        str(exe / "lua"),
        "-e",
        'local f=assert((loadstring or load)(io.read("*a"),"=check"));'
        'local ok,e=pcall(f);if not ok then io.stderr:write("\\0ERROR\\0",tostring(e)) end',
    ]
    total = rows = normalized = 0
    reference_errors = []
    failures = []
    for name, (minimum, src) in cases.items():
        if version < minimum:
            continue
        for strip in (False, True):
            total += 1
            stage = "compile"
            try:
                args = [luac, *(["-s"] if strip else []), "-o", "-", "-"]
                binary = execute(args, src)[0]
                stage = "parse"
                ch = load(binary)
                if ch.version != version or ch.length != len(binary) or ch.stripped != strip:
                    raise ValueError("header or boundary mismatch")
                stage = "list"
                data = signature(execute([luac, "-l", "-l", "-p", "-"], binary)[0])
                actual = [
                    f"{i.pc + 1} {p.lines[i.pc] if p.lines else 0} {i.name} {operands(i)}".rstrip()
                    for _, p in ch.main.walk()
                    for i in instructions(p, version)
                ]
                rows += len(actual)
                expected = data.splitlines()
                if release in ("5.4.0", "5.4.1", "5.4.2", "5.4.3"):
                    # Those luac releases did not display the k bit for these
                    # two instructions. The raw word and LuaVibes listing keep it.
                    for index, row in enumerate(actual):
                        if row.endswith("k") and row.split()[2] in ("RETURN", "TAILCALL"):
                            actual[index] = row[:-1]
                            normalized += 1
                if expected != actual:
                    at = next(
                        (
                            n
                            for n, (a, b) in enumerate(zip(expected, actual, strict=False))
                            if a != b
                        ),
                        min(len(expected), len(actual)),
                    )
                    raise ValueError(f"row {at}: {actual[at : at + 1]} vs {expected[at : at + 1]}")
                stage = "decompile"
                text = decompile(ch).encode()
                stage = "recompile"
                rebuilt = execute(args, text)[0]
                stage = "execute"
                before = execute(lua, binary)
                after = execute(lua, rebuilt)
                if before != after:
                    raise ValueError("runtime status or output mismatch")
                if b"\x00ERROR\x00" in before[1]:
                    reference_errors.append(
                        dict(
                            name=name,
                            strip=strip,
                            message=before[1]
                            .split(b"\x00ERROR\x00", 1)[1]
                            .decode("utf8", "replace"),
                        )
                    )
            except Exception as exc:
                failures.append(dict(name=name, strip=strip, stage=stage, reason=str(exc)[-225:]))
    print(release, total, "cases", rows, "instructions", len(failures), "failed", flush=True)
    results = dict(
        release=release,
        cases=total,
        instructions=rows,
        errors=failures,
        k_suffixes_not_printed_by_luac=normalized,
        matching_reference_errors=reference_errors,
    )
    (exe / "checks.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def main() -> None:
    revision = source_hashes()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    releases = json.loads((TOOLS / "official.json").read_text())
    cases = trusted()
    TARGETS["x86_64"].install(args.offline)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {
            rel: pool.submit(check, rel, sha, args.offline, cases) for rel, sha in releases.items()
        }
        results = []
        for rel, job in jobs.items():
            try:
                results.append(job.result())
            except Exception as exc:
                print(rel, str(exc)[-260:], flush=True)
                results.append(dict(release=rel, cases=0, instructions=0, errors=[str(exc)[-260:]]))
    errors = sum(len(item["errors"]) for item in results)
    out = ARTIFACTS / "validation/releases.json"
    save_report(
        out,
        dict(results=results, failures=errors, comparisons=sum(i["cases"] for i in results)),
        revision,
    )
    if errors or len(releases) != 30:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
