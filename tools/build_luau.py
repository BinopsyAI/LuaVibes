#!/usr/bin/env python3
"""Build compiler-only Luau listing references from ten verified upstream snapshots."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from targets import CACHE, ROOT, TOOLS, digest, fetch, staged_tree

sys.path.insert(0, str(ROOT / "src"))
from luavibes.luau.profiles import PROFILES

PINS: dict[str, dict[str, str]] = json.loads((TOOLS / "luau.json").read_text())
DEST = CACHE / "luau"
BEHAVIOR = ROOT / "tools/luau_behavior.cpp"
TEST_VM = DEST / "test-vm"
DRIVER = ROOT / "tools/luau_fixture.cpp"
LIBRARIES = ("Common", "Ast", "Compiler", "Bytecode")


def matches(tag: str, *, runtime: bool = False) -> bool:
    folder = TEST_VM if runtime else DEST / tag
    driver = BEHAVIOR if runtime else DRIVER
    program = "runtime" if runtime else "compile"
    try:
        stamp = json.loads((folder / "build.json").read_text())
        return (
            stamp["source"] == PINS[tag]
            and stamp["driver"] == digest(driver)
            and stamp["builder"] == digest(Path(__file__))
            and stamp["binary"] == digest(folder / program)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def build(tag: str, offline: bool, force: bool, *, runtime: bool = False) -> None:
    if not force and matches(tag, runtime=runtime):
        return
    pin = PINS[tag]
    rev = pin["revision"]
    archive = fetch("https://codeload.github.com/luau-lang/luau/zip/" + rev, pin["sha256"], offline)
    libs = (*LIBRARIES, "VM") if runtime else LIBRARIES
    program = "runtime" if runtime else "compile"
    driver = BEHAVIOR if runtime else DRIVER
    with (
        staged_tree(TEST_VM if runtime else DEST / tag) as out,
        tempfile.TemporaryDirectory(dir=CACHE) as tmp,
    ):
        root = Path(tmp)
        with ZipFile(archive) as z:
            if z.comment.decode("ascii") != rev:
                raise ValueError(f"Luau revision mismatch for {tag}")
            for entry in z.infolist():
                name = entry.filename.partition("/")[2]
                parts = Path(name).parts
                if not parts or parts[0] not in libs or ".." in parts:
                    continue
                if name.endswith((".cpp", ".h", ".hpp", ".inl")):
                    p = root / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(z.read(entry))
        files = [
            p.relative_to(root)
            for lib in libs
            for p in sorted((root / lib / "src").glob("*.cpp"))
            if p.name != "PrettyPrinter.cpp" and not (p.name == "lcode.cpp" and lib == "Compiler")
        ]
        out.mkdir()
        cmd: list[str | Path] = [
            "g++",
            "-std=c++17",
            "-DNDEBUG",
            "-O0",
            "-fno-strict-aliasing",
            "-ffunction-sections",
            "-fdata-sections",
            "-Wl,--gc-sections",
            "-include",
            "cstdint",
            "-include",
            "stdexcept",
            *(f"-I{lib}/include" for lib in libs),
            *files,
            driver,
            "-lm",
            "-o",
            out / program,
        ]
        result = subprocess.run(cmd, cwd=root, timeout=600, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf8", "replace")[-2000:])
        if runtime:
            test = subprocess.run(
                [out / program],
                input=b"print(6*7)",
                cwd=root,
                check=True,
                capture_output=True,
                timeout=10,
            )
            if test.stdout != b"42\n":
                raise RuntimeError("unexpected Luau VM result")
        for version, (name, flag) in PROFILES.items():
            if runtime or tag != name:
                continue
            probe = subprocess.run(
                [out / "compile", "1", "2", "0", *([flag] if flag else [])],
                input=b"return 42\n",
                cwd=root,
                check=True,
                capture_output=True,
                timeout=10,
            )
            if probe.stdout[:1] != bytes([version]) or b"RETURN" not in probe.stderr:
                raise ValueError(f"wrong output from Luau {tag}, expected {version}")
        stamp = {
            "source": pin,
            "driver": digest(driver),
            "builder": digest(Path(__file__)),
            "binary": digest(out / program),
        }
        (out / "build.json").write_text(json.dumps(stamp, indent=2) + "\n")
    print(f"Luau {tag} {program} ready", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    p.add_argument(
        "--test-vm", action="store_true", help="also build the text-only behavior test harness"
    )
    p.add_argument("--force", action="store_true")
    p.add_argument("-j", "--jobs", type=int, default=3)
    args = p.parse_args()
    if args.jobs < 1:
        p.error("jobs must be positive")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [pool.submit(build, tag, args.offline, args.force) for tag in PINS]
        if args.test_vm:
            tasks.append(pool.submit(build, "0.751", args.offline, args.force, runtime=True))
        for task in tasks:
            task.result()
    print(f"Verified {len(PINS)} Luau compilers for {len(PROFILES)} revisions")


if __name__ == "__main__":
    main()
