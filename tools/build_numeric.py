#!/usr/bin/env python3
"""Build pinned PUC-Lua compilers with 32-bit numeric storage."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

from targets import (
    CACHE,
    RELEASES,
    TARGETS,
    TOOLS,
    Target,
    digest,
    fetch,
    run_logged,
    staged_tree,
    sums,
    unpack,
)

DEST = CACHE / "numeric"
PINNED: dict[str, str] = json.loads((TOOLS / "official.json").read_text())


def directory(release: str, target: Target) -> Path:
    if release == RELEASES[release[:3]][0]:
        return DEST / target.name / release[:3]
    return DEST / "patch" / target.name / release


def configure(header: Path, version: str) -> str:
    """Change the documented number options in a temporary source tree only."""
    if version in ("5.3", "5.5"):
        return "-DLUA_32BITS"
    text = header.read_text()
    if version == "5.4":
        if "/* #define LUA_32BITS */" in text:
            return "-DLUA_32BITS"
        text = text.replace("#define LUA_32BITS\t0", "#define LUA_32BITS\t1")
    else:
        text = text.replace("#define LUA_NUMBER_DOUBLE", "#define LUA_NUMBER_FLOAT")
        text = text.replace("#define LUA_NUMBER\tdouble", "#define LUA_NUMBER\tfloat")
        text = text.replace('"%lf"', '"%f"')
    header.write_text(text)
    return ""


def variants(all_targets: bool) -> Iterator[tuple[str, Target]]:
    # Include the intermediate patch releases on the native build host.
    for release in PINNED:
        yield release, TARGETS["x86_64"]
    if all_targets:
        for t in TARGETS.values():
            if t.name != "x86_64":
                for release, _ in RELEASES.values():
                    yield release, t


def metadata(release: str, t: Target) -> dict[str, str]:
    return dict(
        release=release,
        source=PINNED[release],
        builder=digest(Path(__file__)),
        target=t.name,
        toolchain=sums("SHA512SUMS")[t.directory.name + ".tgz"],
    )


def matches(release: str, t: Target) -> bool:
    folder = directory(release, t)
    try:
        receipt = json.loads((folder / "build.json").read_text())
        return all(receipt[k] == v for k, v in metadata(release, t).items()) and all(
            digest(folder / f) == receipt["sha256"][f] for f in ("lua", "luac")
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def build(release: str, t: Target, *, offline: bool = True, force: bool = False) -> None:
    if not force and matches(release, t):
        return
    archive = fetch(f"https://www.lua.org/ftp/lua-{release}.tar.gz", PINNED[release], offline)
    folder = directory(release, t)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp, staged_tree(folder) as out:
        unpack(archive, Path(tmp))
        src = Path(tmp) / f"lua-{release}" / "src"
        extra = configure(src / "luaconf.h", release[:3])
        flags = f"-O1 -std=gnu99 -DLUA_USE_POSIX {t.flags} {extra}".strip()
        out.mkdir()
        run_logged(
            [
                "make",
                "all",
                f"CC={t.tool('gcc')}",
                f"CFLAGS={flags}",
                f"AR={t.tool('ar')} rcsD",
                f"RANLIB={t.tool('ranlib')} -D",
                "MYLDFLAGS=-static",
                "LDFLAGS=-static",
            ],
            src,
            out / "build.log",
            env={**os.environ, "SOURCE_DATE_EPOCH": "0"},
        )
        for name in ("lua", "luac"):
            t.check_elf(src / name)
            shutil.copy2(src / name, out / name)
        # The official headers differ across patch releases. Check the
        # emitted widths rather than relying only on a macro substitution.
        raw = subprocess.run(
            [*t.runner, out / "luac", "-o", "-", "-"],
            input=b"return 42.0",
            capture_output=True,
            timeout=20,
            check=True,
            cwd=tmp,
        ).stdout
        from luavibes import load

        h = load(raw).header
        if (
            h.version != release[:3]
            or h.endian != t.endian
            or h.number_size != 4
            or h.integral
            or (h.version >= "5.3" and h.integer_size != 4)
        ):
            raise ValueError(f"unexpected numeric header for {t.name} Lua {release}")
        stamp = metadata(release, t) | dict(
            flags=flags, sha256={f: digest(out / f) for f in ("lua", "luac")}
        )
        (out / "build.json").write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n")


def main() -> None:
    import sys

    from targets import ROOT

    sys.path.insert(0, str(ROOT / "src"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--all", action="store_true", help="also build every cross target")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("-j", "--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    tasks = list(variants(args.all))

    def prepare(task: tuple[str, Target]) -> None:
        release, t = task
        build(release, t, offline=args.offline, force=args.force)
        print(t.name, release, "float32 ready", flush=True)

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(prepare, tasks))
    print(len(tasks), "verified numeric builds")


if __name__ == "__main__":
    main()
