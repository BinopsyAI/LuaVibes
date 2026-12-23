#!/usr/bin/env python3
"""Make self-contained Linux test environments with static CPython and pytest."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from targets import (
    CACHE,
    ROOT,
    TOOLS,
    Target,
    arguments,
    digest,
    fetch,
    run_logged,
    staged_tree,
    sums,
    unpack,
)

PYTHON = "3.12.10"
PY_SHA = "07ab697474595e06f06647417d3c7fa97ded07afc1a7e4454c5639919b46eaea"
BASE = ["--without-ensurepip", "--disable-test-modules"]


def python_command(target: Target) -> list[str]:
    return [*target.runner, str(target.runtime / "bin/python3"), "-B", "-s"]


def python_env(target: Target) -> dict[str, str]:
    env = os.environ.copy()
    for name in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        env.pop(name, None)
    return {
        **env,
        "PYTHONHOME": str(target.runtime),
        "PYTHONPATH": str(ROOT / "src"),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONHASHSEED": "0",
    }


def native(offline: bool, jobs: int) -> tuple[Path, Path]:
    archive = fetch(
        f"https://www.python.org/ftp/python/{PYTHON}/Python-{PYTHON}.tar.xz", PY_SHA, offline
    )
    src = archive.parent / f"Python-{PYTHON}"
    if not (src / "configure").exists():
        unpack(archive, archive.parent)
    build = CACHE / "native-python"
    build.mkdir(exist_ok=True)
    log = CACHE / "native.log"
    if not (build / "pybuilddir.txt").is_file():
        run_logged([str(src / "configure"), *BASE, "CFLAGS=-O1 -g0 -std=gnu11"], build, log)
        run_logged(["make", f"-j{jobs}"], build, log)
    return src, build / "python"


def wheels(offline: bool) -> list[Path]:
    result = []
    for filename, sha in sums("wheels.sha256").items():
        name = filename.split("-")[0]
        url = f"https://files.pythonhosted.org/packages/py3/{name[0]}/{name}/{filename}"
        result.append(fetch(url, sha, offline))
    return result


def build(
    target: Target, src: Path, host: Path, packages: list[Path], jobs: int, force: bool
) -> None:
    print(f"Preparing {target.name} Python {PYTHON}", flush=True)
    exe = target.runtime / "bin/python3"
    manifest = target.runtime / "build.json"
    flags = "-O2 -g0 " + target.flags
    # The RV64 toolchain otherwise requests dynamic relocations in a read-only segment.
    ldflags = "-static -no-pie -Wl,--no-relax" if target.name == "riscv64" else "-static"
    meta = {
        "version": PYTHON,
        "source_sha256": PY_SHA,
        "wheels": sums("wheels.sha256"),
        "toolchain": target.triple,
        "compiler": subprocess.check_output(
            [target.tool("gcc"), "--version"], text=True
        ).splitlines()[0],
        "toolchain_sha512": sums("SHA512SUMS")[target.directory.name + ".tgz"],
        "bits": target.bits,
        "endian": target.endian,
        "flags": flags,
        "source_prefix": f"Python-{PYTHON}",
        "relative_vpath": True,
        "link": ldflags,
    }
    if (
        not force
        and manifest.is_file()
        and exe.is_file()
        and json.loads(manifest.read_text()) == dict(meta, sha256=digest(exe))
    ):
        probe_runtime(target, target.runtime)
        return
    # Never overlay a new interpreter on a previous target's object files
    # or installed packages. Test the replacement before swapping it in.
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp, staged_tree(target.runtime) as out:
        directory = Path(tmp)
        exe = out / "bin/python3"
        log = CACHE / f"python-{target.name}.log"
        log.unlink(missing_ok=True)
        env = {
            **os.environ,
            "CC": target.tool("gcc"),
            "AR": target.tool("ar"),
            "RANLIB": target.tool("ranlib"),
            "READELF": target.tool("readelf"),
            # __FILE__ in the shipped interpreter should name the
            # upstream source, independent of the checkout location.
            "CFLAGS": flags + f" -ffile-prefix-map={src}=Python-{PYTHON}",
            "LDFLAGS": ldflags,
            "MODULE_BUILDTYPE": "static",
            "ac_cv_file__dev_ptmx": "yes",
            "ac_cv_file__dev_ptc": "no",
            "ac_cv_buggy_getaddrinfo": "no",
            "PKG_CONFIG": "false",
            "SOURCE_DATE_EPOCH": "0",
        }
        build_triple = subprocess.check_output([src / "config.guess"], text=True).strip()
        run_logged(
            [
                str(src / "configure"),
                *BASE,
                "--with-pkg-config=no",
                f"--build={build_triple}",
                f"--host={target.triple}",
                f"--with-build-python={host}",
                "--prefix=/usr",
            ],
            directory,
            log,
            env=env,
        )
        # getpath.c also embeds VPATH as a string literal, outside the
        # compiler's __FILE__ prefix replacement.
        vpath = os.path.relpath(src, directory)
        run_logged(["make", f"-j{jobs}", f"VPATH={vpath}", "python"], directory, log, env=env)
        exe.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(directory / "python", exe)
        if os.fsencode(ROOT) in exe.read_bytes():
            raise ValueError("target interpreter still contains the absolute project directory")
        stdlib = out / "lib/python3.12"
        shutil.copytree(
            src / "Lib",
            stdlib,
            ignore=shutil.ignore_patterns(
                "test", "tests", "__pycache__", "idlelib", "ensurepip", "tkinter", "turtledemo"
            ),
        )
        (stdlib / "lib-dynload").mkdir(exist_ok=True)
        shutil.copy2(src / "LICENSE", out / "LICENSE")
        for wheel in packages:
            with zipfile.ZipFile(wheel) as z:
                z.extractall(stdlib / "site-packages")
        # Cache bytecode with the matching build interpreter to reduce QEMU startup cost.
        run_logged(
            [
                str(host),
                "-m",
                "compileall",
                "-q",
                "-s",
                str(out),
                "-p",
                str(target.runtime.relative_to(ROOT)),
                str(stdlib),
            ],
            directory,
            log,
        )
        shutil.copy2(TOOLS / "MUSL-COPYRIGHT", out / "MUSL-COPYRIGHT")
        probe_runtime(target, out)
        (out / "build.json").write_text(
            json.dumps(dict(meta, sha256=digest(exe)), indent=2, sort_keys=True) + "\n"
        )


def probe_runtime(target: Target, out: Path) -> None:
    exe = out / "bin/python3"
    target.check_elf(exe)
    probe = subprocess.check_output(
        [
            *target.runner,
            str(exe),
            "-B",
            "-s",
            "-c",
            "import struct,sys,pytest,hashlib,json; print(sys.version.split()[0],"
            "struct.calcsize('P')*8,sys.byteorder,pytest.__version__)",
        ],
        env={**python_env(target), "PYTHONHOME": str(out)},
        text=True,
        timeout=180,
    ).strip()
    print(f"{target.name} {probe}", flush=True)
    if probe != f"{PYTHON} {target.bits} {target.endian} 8.3.5":
        raise RuntimeError(f"unexpected Python ABI: {probe}")


def main() -> None:
    args = arguments(argparse.ArgumentParser(description=__doc__), python_only=True)
    src, host = native(args.offline, args.jobs)
    packages = wheels(args.offline)
    for target in args.targets:
        target.install(args.offline)
        build(target, src, host, packages, args.jobs, args.force)


if __name__ == "__main__":
    main()
