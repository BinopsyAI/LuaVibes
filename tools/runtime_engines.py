#!/usr/bin/env python3
"""Prepare verified, static x86-64 Lua interpreters for the runtime guest."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

import build_lua
from build_dialects import HISTORICAL, LNUM, NATIVE_JIT
from targets import (
    ARTIFACTS,
    CACHE,
    RELEASES,
    TARGETS,
    TOOLS,
    digest,
    fetch,
    run_logged,
    staged_tree,
    sums,
    unpack,
)

TARGET = TARGETS["x86_64"]
OUT = CACHE / "runtime7" / "engines"
STOCK = {f"lua{version.replace('.', '')}": version for version in RELEASES}
WIRE_VARIANTS = ("lua51-st32", "lnum32-float")
PUC = (*LNUM, *WIRE_VARIANTS)
DIALECTS = (*PUC, *NATIVE_JIT, *HISTORICAL)
PROFILES = (*STOCK, *DIALECTS)

# Lua 5.1.5 wire-only edits, limited to the size field of strings. The existing
# OpenWrt patch also changes byte-swapping behavior, which this profile excludes.
ST32_EDITS = {
    "ldump.c": (
        ("#include <stddef.h>", "#include <stddef.h>\n#include <stdint.h>"),
        ('#include "lobject.h"', '#include "ldebug.h"\n#include "lobject.h"'),
        ("size_t size=0;", "uint32_t size=0;"),
        (
            "size_t size=s->tsv.len+1;",
            "uint32_t size;\n"
            "  if (s->tsv.len >= UINT32_MAX)\n"
            '   luaG_runerror(D->L,"string too long for 32-bit chunk");\n'
            "  size=s->tsv.len+1;",
        ),
    ),
    "lundump.c": (
        ("#define lundump_c", "#include <stdint.h>\n\n#define lundump_c"),
        (" size_t size;\n LoadVar(S,size);", " uint32_t size;\n LoadVar(S,size);"),
        ("*h++=(char)sizeof(size_t);", "*h++=(char)sizeof(uint32_t);"),
    ),
}


def check_static(path: Path) -> None:
    TARGET.check_elf(path)
    header = subprocess.check_output(
        ["readelf", "-W", "-l", "-d", path], env={"PATH": os.defpath, "LC_ALL": "C"}, text=True
    )
    if (
        not re.search(r"^Elf file type is (?:EXEC|DYN)\b", header, re.MULTILINE)
        or not re.search(r"^Entry point 0x0*[1-9a-f][0-9a-f]*$", header, re.MULTILINE)
        or any(line.split()[:1] == ["INTERP"] for line in header.splitlines())
        or "(NEEDED)" in header
        or not os.access(path, os.X_OK)
    ):
        raise ValueError(f"expected a static executable at {path}")


def stock_engine(version: str, toolchain_sha: str, executable: str = "lua") -> Path:
    directory = ARTIFACTS / TARGET.name / version
    path = directory / executable
    release, checksum = RELEASES[version]
    receipt = json.loads((directory / "build.json").read_text())
    expected = {
        "target": asdict(TARGET),
        "release": release,
        "archive_sha256": checksum,
        "toolchain_sha512": toolchain_sha,
        "ldflags": "-static",
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError(f"unexpected stock Lua build metadata at {directory}")
    if receipt.get("sha256", {}).get(path.name) != digest(path):
        raise ValueError(f"checksum mismatch for {path}")
    check_static(path)
    return path


def dialect_recipe(profile: str) -> tuple[dict[str, tuple[str, str]], str]:
    pins = json.loads((TOOLS / "dialects.json").read_text())
    if profile in PUC:
        release, checksum = RELEASES["5.1"]
        inputs = {"lua": (f"https://www.lua.org/ftp/lua-{release}.tar.gz", checksum)}
        flags = "-O2 -std=gnu99 -DLUA_USE_POSIX"
        if profile != "lua51-st32":
            inputs.update(
                (name, (pins[name]["url"], pins[name]["sha256"]))
                for name in sorted(pins)
                if name.endswith(".patch")
            )
            flags += " -DLNUM_INT64" if profile == "lnum64" else " -DLNUM_INT32"
            if profile == "lnum32-float":
                flags += " -DLNUM_FLOAT"
        return inputs, f"{flags} {TARGET.flags}"

    if profile in HISTORICAL:
        writer, fr2 = HISTORICAL[profile]
        url = "https://codeload.github.com/LuaJIT/LuaJIT/tar.gz/" + writer.revision
        return {"luajit": (url, writer.sha256)}, writer.flags(fr2)

    pin = pins["luajit-v2.0" if profile == "luajit-v2.0" else "luajit-v2.1"]
    flags = "-DLUAJIT_DISABLE_GC64" if profile == "luajit-fr1" else ""
    return {"luajit": (pin["url"], pin["sha256"])}, flags


def dialect_path(profile: str) -> Path:
    return OUT / profile / ("lua" if profile in PUC else "luajit")


def dialect_metadata(
    profile: str, inputs: dict[str, tuple[str, str]], flags: str, toolchain_sha: str
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "recipe_version": 1,
        "profile": profile,
        "flags": flags,
        "target": asdict(TARGET),
        "toolchain_sha512": toolchain_sha,
        "inputs": {name: checksum for name, (_, checksum) in inputs.items()},
    }
    if profile == "lua51-st32":
        metadata["wire_edits_sha256"] = hashlib.sha256(json.dumps(ST32_EDITS).encode()).hexdigest()
    return metadata


def check_dialect(path: Path, metadata: dict[str, object]) -> None:
    manifest = path.with_name("build.json")
    receipt = json.loads(manifest.read_text())
    expected = dict(metadata, sha256=digest(path))
    if metadata["profile"] in WIRE_VARIANTS:
        compiler = path.with_name("luac")
        expected["luac_sha256"] = digest(compiler)
    if receipt != expected:
        raise ValueError(f"checksum or build metadata mismatch for {path}")
    check_static(path)
    if metadata["profile"] in WIRE_VARIANTS:
        check_static(path.with_name("luac"))


def change_string_wire_size(src: Path) -> None:
    for filename, edits in ST32_EDITS.items():
        path = src / filename
        source = path.read_text()
        for before, after in edits:
            if source.count(before) != 1:
                raise ValueError(f"unexpected Lua 5.1 source at {path}")
            source = source.replace(before, after)
        path.write_text(source)


def build_dialect(
    profile: str, inputs: dict[str, Path], flags: str, prefix: str, jobs: int, work: Path
) -> Path:
    env = {
        "PATH": os.defpath,
        "LC_ALL": "C",
        "HOME": str(work),
        "GIT_CEILING_DIRECTORIES": str(work),
        "GIT_CONFIG_NOSYSTEM": "1",
        "SOURCE_DATE_EPOCH": "0",
    }
    log = OUT / f"{profile}.log"
    log.unlink(missing_ok=True)
    command = ["make", f"-j{jobs}"]
    if profile in PUC:
        unpack(inputs["lua"], work)
        src = work / f"lua-{RELEASES['5.1'][0]}" / "src"
        if profile == "lua51-st32":
            change_string_wire_size(src)
        for name, patch in inputs.items():
            if name.endswith(".patch"):
                run_logged(["patch", "--batch", "-p1", "-i", str(patch)], src.parent, log, env=env)
        exe = "lua"
        command.extend(
            [
                "all" if profile in WIRE_VARIANTS else exe,
                f"CC={prefix}gcc",
                f"AR={prefix}ar rcsD",
                f"RANLIB={prefix}ranlib -D",
                f"CFLAGS={flags}",
                "MYLDFLAGS=-static",
            ]
        )
    else:
        unpack(inputs["luajit"], work)
        src = next(work.glob("LuaJIT-*/src"))
        exe = "luajit"
        command.extend(
            [
                "BUILDMODE=static",
                "TARGET_SYS=Linux",
                f"HOST_CC={prefix}gcc -static",
                f"CROSS={prefix}",
                f"TARGET_CFLAGS={TARGET.flags}",
                f"XCFLAGS={flags}",
                "TARGET_LDFLAGS=-static",
            ]
        )
    run_logged(command, src, log, env=env)
    check_static(src / exe)
    return src / exe


def dialect_engines(
    profiles: list[str], toolchain_filename: str, toolchain_sha: str, jobs: int
) -> dict[str, Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    engines: dict[str, Path] = {}
    with (OUT / ".lock").open("a") as lock, tempfile.TemporaryDirectory(dir=OUT) as temp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        work = Path(temp)
        toolchain = work / TARGET.directory.name
        prefix = str(toolchain / "bin" / f"{TARGET.triple}-")
        for profile in profiles:
            inputs, flags = dialect_recipe(profile)
            expected = dialect_metadata(profile, inputs, flags, toolchain_sha)
            path = dialect_path(profile)
            try:
                check_dialect(path, expected)
            except (FileNotFoundError, ValueError):
                pass
            else:
                engines[profile] = path
                continue

            sources = {name: fetch(url, checksum, True) for name, (url, checksum) in inputs.items()}
            if not toolchain.is_dir():
                archive = fetch(f"https://musl.cc/{toolchain_filename}", toolchain_sha, True)
                unpack(archive, work)
            source_dir = work / profile
            source_dir.mkdir()
            built = build_dialect(profile, sources, flags, prefix, jobs, source_dir)
            with staged_tree(path.parent) as staged:
                staged.mkdir()
                shutil.copy2(built, staged / path.name)
                receipt = dict(expected, sha256=digest(staged / path.name))
                if profile in WIRE_VARIANTS:
                    compiler = built.with_name("luac")
                    check_static(compiler)
                    shutil.copy2(compiler, staged / "luac")
                    receipt["luac_sha256"] = digest(staged / "luac")
                (staged / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
            engines[profile] = path
    return engines


def engine_path(profile: str) -> Path:
    """Verify an existing interpreter without accessing source archives or building."""
    if profile not in PROFILES:
        raise ValueError(f"unknown runtime profile: {profile}")
    checksum = sums("SHA512SUMS")[TARGET.directory.name + ".tgz"]
    if profile in STOCK:
        return stock_engine(STOCK[profile], checksum)
    inputs, flags = dialect_recipe(profile)
    path = dialect_path(profile)
    check_dialect(path, dialect_metadata(profile, inputs, flags, checksum))
    return path


def compiler_path(profile: str) -> Path:
    """Verify the existing static compiler for a stock or 5.1 wire profile."""
    if profile in STOCK:
        checksum = sums("SHA512SUMS")[TARGET.directory.name + ".tgz"]
        return stock_engine(STOCK[profile], checksum, "luac")
    if profile in WIRE_VARIANTS:
        return engine_path(profile).with_name("luac")
    raise ValueError(f"no static luac configured for {profile}")


def prepare_engines(
    profiles: Iterable[str], *, jobs: int = 2, offline: bool = True
) -> dict[str, Path]:
    """Prepare static interpreters. Download pinned inputs only on explicit request."""
    names = list(dict.fromkeys(profiles))
    unknown = set(names).difference(PROFILES)
    if unknown:
        raise ValueError("unknown runtime profiles: " + ", ".join(sorted(unknown)))
    if jobs < 1:
        raise ValueError("expected positive job count")
    filename = TARGET.directory.name + ".tgz"
    checksum = sums("SHA512SUMS")[filename]
    dialects = [name for name in names if name in DIALECTS]
    stock: dict[str, Path] = {}
    with redirect_stdout(sys.stderr):
        for name in names:
            if name not in STOCK:
                continue
            version = STOCK[name]
            if not (ARTIFACTS / TARGET.name / version / "build.json").is_file():
                TARGET.install(offline)
                release, pin = RELEASES[version]
                archive = fetch(f"https://www.lua.org/ftp/lua-{release}.tar.gz", pin, offline)
                build_lua.build(TARGET, version, archive, jobs, False)
            stock[name] = stock_engine(version, checksum)
        if not offline and dialects:
            fetch(f"https://musl.cc/{filename}", checksum, False)
            for profile in dialects:
                inputs, _ = dialect_recipe(profile)
                for url, pin in inputs.values():
                    fetch(url, pin, False)
    engines = stock | (dialect_engines(dialects, filename, checksum, jobs) if dialects else {})
    return {name: engines[name] for name in names}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", choices=PROFILES, nargs="+")
    parser.add_argument("-j", "--jobs", type=int, default=2)
    parser.add_argument("--fetch", action="store_true", help="download missing pinned build inputs")
    args = parser.parse_args()
    paths = prepare_engines(args.profiles, jobs=args.jobs, offline=not args.fetch)
    print(json.dumps({name: str(path) for name, path in paths.items()}, indent=2))


if __name__ == "__main__":
    main()
