#!/usr/bin/env python3
"""Exercise 32-bit Lua number layouts on little- and big-endian Linux builds."""

from __future__ import annotations

import tempfile
from pathlib import Path

from targets import ARTIFACTS, CACHE, RELEASES, TARGETS, Target, fetch, run_logged, unpack
from validate import execute, save_report, signature, source_hashes, trusted
from validation_worker import process

from luadec import load


def configure(header: Path, version: str) -> str:
    """Adjust only a temporary copy of the distribution's numeric configuration."""
    if version in ("5.3", "5.5"):
        return "-DLUA_32BITS"
    text = header.read_text()
    if version == "5.4":
        text = text.replace("#define LUA_32BITS\t0", "#define LUA_32BITS\t1")
    else:
        text = text.replace("#define LUA_NUMBER_DOUBLE", "#define LUA_NUMBER_FLOAT")
        text = text.replace("#define LUA_NUMBER\tdouble", "#define LUA_NUMBER\tfloat")
        text = text.replace('"%lf"', '"%f"')
    header.write_text(text)
    return ""


def check(t: Target, version: str, source: bytes) -> int:
    release, sha = RELEASES[version]
    archive = fetch(f"https://www.lua.org/ftp/lua-{release}.tar.gz", sha, offline=True)
    log = CACHE / f"numeric-{t.name}-{version}.log"
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        unpack(archive, Path(tmp))
        src = Path(tmp) / f"lua-{release}" / "src"
        additional = configure(src / "luaconf.h", version)
        flags = f"-O1 -std=gnu99 -DLUA_USE_POSIX {t.flags} {additional}"
        run_logged(
            [
                "make",
                "-j4",
                "all",
                f"CC={t.tool('gcc')}",
                f"CFLAGS={flags}",
                f"AR={t.tool('ar')} rcsD",
                f"RANLIB={t.tool('ranlib')} -D",
                "MYLDFLAGS=-static",
            ],
            src,
            log,
        )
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
    revision = source_hashes()
    fixtures = trusted()
    results = {}
    for target in ("armv7", "ppc64"):
        for version in RELEASES:
            source = fixtures["numeric"][1]
            if version >= "5.3":
                source += b"\nprint(0x80000000,0x7fffffff,-16777217,16777217,math.type(5.0))\n"
            results[f"{target}-{version}"] = check(TARGETS[target], version, source)
    report = ARTIFACTS / "validation/numeric.json"
    save_report(report, {"results": results}, revision)


if __name__ == "__main__":
    main()
