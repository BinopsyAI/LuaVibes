#!/usr/bin/env python3
"""Build pinned historical Lua reference compilers for generated examples."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

from targets import CACHE, TARGETS, TOOLS, Target, digest, fetch, staged_tree

LEGACY: dict[str, str] = json.loads((TOOLS / "legacy.json").read_text())
DEST = CACHE / "legacy"


def sources(archive: Path, root: Path) -> None:
    # Early distributions include unrelated symlinks outside the source tree.
    with tarfile.open(archive) as stream:
        for member in stream:
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            if len(parts) < 3 or parts[1] not in ("src", "include", "clients") or ".." in parts:
                continue
            path = root.joinpath(*parts[1:])
            if path.suffix not in (".c", ".h"):
                continue
            data = stream.extractfile(member)
            if data is None:
                raise ValueError(f"missing {member.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data.read())


def builds(all_targets: bool) -> list[tuple[str, Target]]:
    rows = []
    for version in LEGACY:
        # 2.4 encodes pointers in a fixed four-byte union.
        host = "x86" if version == "2.4" else "x86_64"
        for target in TARGETS.values():
            if not all_targets and target.name != host:
                continue
            if version == "2.4" and target.bits != 32:
                continue
            rows.append((version, target))
    return rows


def tools_for(version: str) -> tuple[str, ...]:
    # The original 3.2 compiler is excluded from generated comparisons.
    return ("luac",) if version == "3.2" else ("luac", "lua")


def matches(version: str, t: Target) -> bool:
    dest = DEST / t.name / version
    try:
        doc = json.loads((dest / "build.json").read_text())
        return (
            doc["source"] == LEGACY[version]
            and doc["builder"] == digest(Path(__file__))
            and doc["target"] == t.name
            and all(digest(dest / n) == doc["sha256"][n] for n in tools_for(version))
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def build(version: str, t: Target, archive: Path, force: bool) -> None:
    if not force and matches(version, t):
        return
    if digest(archive) != LEGACY[version]:
        raise ValueError(f"bad source hash for Lua {version}")
    dest = DEST / t.name / version
    with staged_tree(dest) as out, tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        root = Path(tmp)
        sources(archive, root)
        out.mkdir()
        flags = [
            t.tool("gcc"),
            *t.flags.split(),
            "-std=gnu89",
            "-fcommon",
            "-fno-strict-aliasing",
            "-O1",
            "-static",
            "-Iinclude",
            "-Isrc",
            "-ffunction-sections",
            "-fdata-sections",
            "-Wl,--gc-sections",
        ]
        # The portable 3.1 double writer assumes two 32-bit longs. Use the
        # documented native representation on LP64 instead.
        if version == "3.1" and t.bits == 64:
            flags += ["-DID_NUMBER=ID_NATIVE"]
        if version == "2.4":
            flags += ["-include", "string.h", "-include", "stdlib.h"]
        core = sorted(
            p.relative_to(root) for p in (root / "src").glob("*.c") if p.name != "ltests.c"
        )
        if version.startswith("5.0"):
            flags += ["-DLUA_OPNAMES"]
            core += sorted(p.relative_to(root) for p in (root / "src/lib").glob("*.c"))
        with (out / "build.log").open("wb") as log:
            for part in tools_for(version):
                base = root / ("clients" if version < "3.1" and part == "lua" else "src")
                options = flags.copy()
                files = sorted(
                    p.relative_to(root) for p in (base / part).glob("*.c") if p.name != "stubs.c"
                )
                if part == "lua" and version < "5.0":
                    files.extend(sorted(p.relative_to(root) for p in (base / "lib").glob("*.c")))
                    options.append("-DPOSIX" if version == "2.4" else "-D_POSIX_SOURCE")
                    if version == "2.4":
                        # Modern libc makes stdin/stdout nonconstant. Move only
                        # these I/O initializers to the test interpreter's open call.
                        lib = base / "lib/iolib.c"
                        text = lib.read_bytes().replace(b"*in=stdin, *out=stdout;", b"*in, *out;")
                        init = b"void iolib_open (void)\n{"
                        lib.write_bytes(text.replace(init, init + b"\n  in=stdin; out=stdout;"))
                command: list[str | Path] = [*options, *core, *files, "-lm", "-o", out / part]
                result = subprocess.run(
                    command, cwd=root, stdout=log, stderr=subprocess.STDOUT, timeout=150
                )
                if result.returncode:
                    raise RuntimeError(
                        f"{t.name} Lua {version} {part}\n"
                        + (out / "build.log").read_text(errors="replace")[-1500:]
                    )
                t.check_elf(out / part)
        record = {
            "source": LEGACY[version],
            "builder": digest(Path(__file__)),
            "target": t.name,
            "sha256": {n: digest(out / n) for n in tools_for(version)},
        }
        (out / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{t.name} Lua {version} built", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="include all compatible Linux builds")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("-j", "--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    selected = builds(args.all)
    for name in sorted({t.name for _, t in selected}):
        TARGETS[name].install(args.offline)
    archives = {
        v: fetch(f"https://www.lua.org/ftp/lua-{v}.tar.gz", sha, args.offline)
        for v, sha in LEGACY.items()
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as workers:
        jobs = [workers.submit(build, v, t, archives[v], args.force) for v, t in selected]
        for job in jobs:
            job.result()
    print(f"Validated {len(selected)} compiler builds")


if __name__ == "__main__":
    main()
