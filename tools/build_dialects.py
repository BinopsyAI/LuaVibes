#!/usr/bin/env python3
"""Rebuild matching OpenWrt LNUM and LuaJIT compilers from pinned upstream sources."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from targets import CACHE, RELEASES, ROOT, TARGETS, TOOLS, digest, fetch, run_logged, unpack

sys.path.insert(0, str(ROOT / "src"))
from luavibes.jit.profiles import HISTORY

OUT = CACHE / "dialects"
NATIVE_JIT = ("luajit-v2.0", "luajit-v2.1", "luajit-fr1")
CROSS_JIT = {f"jit-{name}": TARGETS[name] for name in ("x86", "armv7", "aarch64", "mips64")}
JIT = (*NATIVE_JIT, *CROSS_JIT)
LNUM = ("lnum32", "lnum64")
HISTORICAL = {w.variant(fr2): (w, fr2) for w in HISTORY for fr2 in w.frame_modes}


def build(name: str, inputs: dict[str, Path], jobs: int, force: bool) -> None:
    target = OUT / name
    abi = CROSS_JIT.get(name)
    log = OUT / f"{name}.log"
    receipt = target / "build.json"
    historical = HISTORICAL.get(name)
    compiler = "luajit" if name in JIT or name in HISTORICAL else "luac"
    fingerprints = {k: digest(p) for k, p in inputs.items()}
    if not force and receipt.is_file():
        previous = json.loads(receipt.read_text())
        if (
            previous.get("inputs") == fingerprints
            and compiler in previous.get("files", {})
            and (not historical or historical[0].matches(previous, historical[1]))
            and all(
                (target / f).is_file() and digest(target / f) == h
                for f, h in previous["files"].items()
            )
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
        if compiler == "luajit":
            if historical:
                writer, fr2 = historical
                release = writer.name
                flags = writer.flags(fr2)
            else:
                release = "luajit-v2.0" if name == "luajit-v2.0" else "luajit-v2.1"
                flags = "-DLUAJIT_DISABLE_GC64" if name == "luajit-fr1" else ""
            unpack(inputs[release], work)
            src = next(work.glob("LuaJIT-*/src"))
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
        if historical:
            # Ask the writer for its dump header. The frame flag is a
            # property of the built VM, independent of the version text.
            probe = subprocess.run(
                [src / compiler, "-joff", "-e", "io.write(string.dump(function() end, true))"],
                check=True,
                capture_output=True,
                timeout=10,
                env=env,
            ).stdout
            prefix = b"\x1bLJ" + bytes([writer.dump_revision])
            if not probe.startswith(prefix) or len(probe) < 5 or bool(probe[4] & 8) != fr2:
                raise ValueError(f"unexpected LuaJIT frame mode for {name}")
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
        if historical and not historical[0].matches(record, historical[1]):
            raise ValueError(f"unexpected reference writer build for {name}")
        receipt.write_text(json.dumps(record, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--jit-history",
        action="store_true",
        help="also build pinned LuaJIT 2.0 and 2.1 historical reference writers",
    )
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
    if args.jit_history:
        for name, (writer, _) in HISTORICAL.items():
            url = "https://codeload.github.com/LuaJIT/LuaJIT/tar.gz/" + writer.revision
            archive = fetch(url, writer.sha256, args.offline)
            build(name, {writer.name: archive}, args.jobs, args.force)


if __name__ == "__main__":
    main()
