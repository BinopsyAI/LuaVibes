#!/usr/bin/env python3
"""Rebuild matching OpenWrt LNUM and LuaJIT compilers from pinned upstream sources."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from targets import CACHE, RELEASES, TARGETS, TOOLS, digest, fetch, run_logged, unpack

OUT = CACHE / "dialects"
NATIVE_JIT = ("luajit-v2.0", "luajit-v2.1", "luajit-fr1")
CROSS_JIT = {f"jit-{name}": TARGETS[name] for name in ("x86", "armv7", "aarch64", "mips64")}
JIT = (*NATIVE_JIT, *CROSS_JIT)
LNUM = ("lnum32", "lnum64")


def build(name: str, inputs: dict[str, Path], jobs: int, force: bool) -> None:
    target = OUT / name
    abi = CROSS_JIT.get(name)
    log = OUT / f"{name}.log"
    receipt = target / "build.json"
    compiler = "luajit" if name in JIT else "luac"
    fingerprints = {k: digest(p) for k, p in inputs.items()}
    if not force and receipt.is_file():
        previous = json.loads(receipt.read_text())
        if previous.get("inputs") == fingerprints and all(
            (target / f).is_file() and digest(target / f) == h for f, h in previous["files"].items()
        ):
            print(name, "verified")
            return
    print("Building", name, flush=True)
    log.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        work = Path(td)
        env = {
            **os.environ,
            "HOME": td,
            "GIT_CEILING_DIRECTORIES": td,
            "GIT_CONFIG_NOSYSTEM": "1",
            "SOURCE_DATE_EPOCH": "0",
        }
        files: tuple[str, ...]
        if name in JIT:
            release = "luajit-v2.0" if name == "luajit-v2.0" else "luajit-v2.1"
            unpack(inputs[release], work)
            src = next(work.glob("LuaJIT-*/src"))
            flags = "-DLUAJIT_DISABLE_GC64" if name == "luajit-fr1" else ""
            cmd = ["make", f"-j{jobs}", "BUILDMODE=static", f"XCFLAGS={flags}"]
            if abi:
                # buildvm must run on the host at the target word size.
                host = TARGETS["x86"].tool("gcc") + " -static" if abi.bits == 32 else "gcc"
                flags = abi.flags
                cmd.extend(
                    [
                        "TARGET_SYS=Linux",
                        "HOST_CC=" + host,
                        "CROSS=" + abi.tool(""),
                        "TARGET_LDFLAGS=-static",
                        "TARGET_CFLAGS=" + flags,
                    ]
                )
            files = ("luajit", "jit/bc.lua", "jit/vmdef.lua", "lj_bc.h")
        else:
            unpack(inputs["lua-5.1"], work)
            src = work / "lua-5.1.5/src"
            for filename, patch in inputs.items():
                if filename.endswith(".patch"):
                    run_logged(
                        ["patch", "--batch", "-p1", "-i", str(patch)], src.parent, log, env=env
                    )
            flags = f"-O2 -std=gnu99 -DLUA_USE_POSIX -DLNUM_INT{name[-2:]}"
            cmd = ["make", f"-j{jobs}", "all", f"CFLAGS={flags}"]
            files = ("lua", "luac")
        run_logged(cmd, src, log, env=env)
        if abi:
            abi.check_elf(src / compiler)
        version = (
            subprocess.run(
                [*(abi.runner if abi else []), src / compiler, "-v"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=10,
                env=env,
            )
            .stdout.decode()
            .strip()
        )
        target.mkdir(exist_ok=True)
        for f in files:
            (target / f).parent.mkdir(exist_ok=True)
            shutil.copy2(src / f, target / f)
        record = {
            "version": version,
            "flags": flags,
            "inputs": fingerprints,
            "files": {f: digest(target / f) for f in files},
        }
        receipt.write_text(json.dumps(record, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--cross", action="store_true", help="Also build x86, ARMv7, AArch64 and MIPS64 LuaJIT"
    )
    parser.add_argument("-j", "--jobs", type=int, default=min(os.cpu_count() or 1, 6))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("expected positive job count")
    pins = json.loads((TOOLS / "dialects.json").read_text())
    inputs = {k: fetch(v["url"], v["sha256"], args.offline) for k, v in pins.items()}
    release, sha = RELEASES["5.1"]
    inputs["lua-5.1"] = fetch(f"https://www.lua.org/ftp/lua-{release}.tar.gz", sha, args.offline)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in (*LNUM, *(JIT if args.cross else NATIVE_JIT)):
        if name in CROSS_JIT:
            CROSS_JIT[name].install(args.offline)
        build(name, inputs, args.jobs, args.force)


if __name__ == "__main__":
    main()
