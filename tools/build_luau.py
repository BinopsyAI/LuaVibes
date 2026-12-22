#!/usr/bin/env python3
"""Build compiler-only Luau listing references from ten verified upstream snapshots."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

from targets import CACHE, ROOT, TOOLS, digest, fetch, staged_tree

PINS: dict[str, dict[str, str]] = json.loads((TOOLS / "luau.json").read_text())
DEST = CACHE / "luau"
DRIVER = ROOT / "tools/luau_fixture.cpp"
LIBRARIES = ("Common", "Ast", "Compiler", "Bytecode")
# Flags below are upstream compile-time format switches for intermediate versions.
PROFILES = {
    1: ("0.510", ""),
    2: ("0.530", ""),
    3: ("0.580", ""),
    4: ("0.610", ""),
    5: ("0.640", ""),
    6: ("0.700", ""),
    7: ("0.724", "LuauCompileDuptableConstantPack2"),
    8: ("0.724", "LuauIntegerType2"),
    9: ("0.730", ""),
    10: ("0.724", "DebugLuauUserDefinedClasses"),
    11: ("0.724", "LuauEmitCallFeedback"),
    12: ("0.730", "LuauBytecodeCostModel"),
    13: ("0.744", ""),
    14: ("0.751", ""),
    100: ("0.751", "DebugLuauUserDefinedClasses"),
}


def matches(tag: str) -> bool:
    folder = DEST / tag
    try:
        stamp = json.loads((folder / "build.json").read_text())
        return (
            stamp["source"] == PINS[tag]
            and stamp["driver"] == digest(DRIVER)
            and stamp["builder"] == digest(Path(__file__))
            and stamp["binary"] == digest(folder / "compile")
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def build(tag: str, offline: bool, force: bool) -> None:
    if not force and matches(tag):
        return
    pin = PINS[tag]
    rev = pin["revision"]
    archive = fetch("https://codeload.github.com/luau-lang/luau/zip/" + rev, pin["sha256"], offline)
    with staged_tree(DEST / tag) as out, tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        root = Path(tmp)
        with ZipFile(archive) as z:
            if z.comment.decode("ascii") != rev:
                raise ValueError(f"Luau revision mismatch for {tag}")
            for entry in z.infolist():
                name = entry.filename.partition("/")[2]
                parts = Path(name).parts
                if not parts or parts[0] not in LIBRARIES or ".." in parts:
                    continue
                if name.endswith((".cpp", ".h", ".hpp", ".inl")):
                    p = root / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(z.read(entry))
        files = [
            p.relative_to(root)
            for lib in LIBRARIES
            for p in sorted((root / lib / "src").glob("*.cpp"))
            if p.name not in ("lcode.cpp", "PrettyPrinter.cpp")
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
            *(f"-I{lib}/include" for lib in LIBRARIES),
            *files,
            DRIVER,
            "-lm",
            "-o",
            out / "compile",
        ]
        result = subprocess.run(cmd, cwd=root, timeout=600, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf8", "replace")[-2000:])
        for version, (name, flag) in PROFILES.items():
            if tag != name:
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
            "driver": digest(DRIVER),
            "builder": digest(Path(__file__)),
            "binary": digest(out / "compile"),
        }
        (out / "build.json").write_text(json.dumps(stamp, indent=2) + "\n")
    print(f"Luau {tag} ready", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("-j", "--jobs", type=int, default=3)
    args = p.parse_args()
    if args.jobs < 1:
        p.error("jobs must be positive")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [pool.submit(build, tag, args.offline, args.force) for tag in PINS]
        for task in tasks:
            task.result()
    print(f"Verified {len(PINS)} Luau compilers for {len(PROFILES)} revisions")


if __name__ == "__main__":
    main()
