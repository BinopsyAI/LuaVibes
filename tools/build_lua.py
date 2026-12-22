#!/usr/bin/env python3
"""Build static Lua executables and deterministic libraries for Linux."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

from targets import (
    ARTIFACTS,
    CACHE,
    RELEASES,
    TOOLS,
    Target,
    arguments,
    digest,
    fetch,
    run_logged,
    sums,
    unpack,
)


def build(target: Target, version: str, archive: Path, jobs: int, force: bool) -> None:
    release, checksum = RELEASES[version]
    output = ARTIFACTS / target.name / version
    manifest = output / "build.json"
    cc = target.tool("gcc")
    flags = f"-O2 -std=gnu99 -DLUA_USE_POSIX {target.flags}"
    compat = {"5.2": "ALL", "5.3": "5_2", "5.4": "5_3"}
    if version in compat:
        flags += " -DLUA_COMPAT_" + compat[version]
    metadata = {
        "target": asdict(target),
        "release": release,
        "archive_sha256": checksum,
        "toolchain_sha512": sums("SHA512SUMS")[target.directory.name + ".tgz"],
        "compiler": subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
        "cflags": flags,
        "ldflags": "-static",
        "arflags": "rcsD",
    }
    files = ("lua", "luac", "liblua.a", "lua.h", "lauxlib.h", "lualib.h", "luaconf.h")
    if not force and manifest.is_file():
        previous = json.loads(manifest.read_text())
        hashes = previous.pop("sha256")
        if metadata == previous and all(
            (output / f).exists() and digest(output / f) == hashes.get(f) for f in files
        ):
            print(f"{target.name} Lua {release} verified", flush=True)
            return
    print(f"Building {target.name} Lua {release}", flush=True)
    log = CACHE / f"{target.name}-lua-{version}.log"
    log.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        unpack(archive, Path(tmp))
        src = Path(tmp) / f"lua-{release}" / "src"
        run_logged(
            [
                "make",
                f"-j{jobs}",
                "all",
                f"CC={cc}",
                f"CFLAGS={flags}",
                f"AR={target.tool('ar')} rcsD",
                f"RANLIB={target.tool('ranlib')} -D",
                "MYLDFLAGS=-static",
            ],
            src,
            log,
            env={**os.environ, "SOURCE_DATE_EPOCH": "0"},
        )
        for name in ("lua", "luac"):
            target.check_elf(src / name)
            check = subprocess.run(
                [*target.runner, src / name, "-v"], capture_output=True, check=True, timeout=15
            )
            if release.encode() not in check.stdout + check.stderr:
                raise RuntimeError(f"unexpected {name} version: {check}")
        # Link a separate client so the archive and matching headers are usable.
        probe = src / "probe.c"
        probe.write_text(
            '#include "lauxlib.h"\nint main(void){lua_State *L=luaL_newstate();'
            "if(!L) return 1; lua_pushinteger(L,42); int r=lua_tointeger(L,-1)!=42;"
            "lua_close(L); return r;}\n"
        )
        run_logged(
            [cc, *flags.split(), "probe.c", "liblua.a", "-static", "-lm", "-o", "probe"], src, log
        )
        subprocess.run([*target.runner, src / "probe"], check=True, timeout=15)
        output.mkdir(parents=True, exist_ok=True)
        for name in files:
            shutil.copy2(src / name, output / name)
        # lua.h carries the upstream Lua license.
        shutil.copy2(TOOLS / "MUSL-COPYRIGHT", output / "MUSL-COPYRIGHT")
        metadata["sha256"] = {name: digest(output / name) for name in files}
        manifest.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def main() -> None:
    args = arguments(argparse.ArgumentParser(description=__doc__))
    for target in args.targets:
        target.install(args.offline)
        for version in args.versions:
            release, checksum = RELEASES[version]
            archive = fetch(f"https://www.lua.org/ftp/lua-{release}.tar.gz", checksum, args.offline)
            build(target, version, archive, args.jobs, args.force)


if __name__ == "__main__":
    main()
