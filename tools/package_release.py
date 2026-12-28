#!/usr/bin/env python3
"""Check the release matrix and package verified Linux artifacts and reports."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tarfile
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from research_catalog import inventory, render
from targets import ARTIFACTS, RELEASES, ROOT, TARGETS, digest
from validate import check_installation, runtime_digest, runtime_files, source_hashes, trusted

from luavibes import __version__, pattern_browser

DIST = ROOT / "dist"
PREFIX = f"luavibes-{__version__}"
REPORT = ARTIFACTS / "validation/all/report.json"


def check_report() -> None:
    report = json.loads(REPORT.read_text())
    if report["status"] != "passed" or report["source_sha256"] != source_hashes():
        raise ValueError("need a passing tools/validate.py --all report for this revision")
    cases = trusted()
    counts = {v: 2 * sum(minimum <= v for minimum, _ in cases.values()) for v in RELEASES}
    expected = {(a, b, v): counts[v] for a in TARGETS for b in TARGETS for v in RELEASES}
    actual = {
        (c["consumer"], c["producer"], c["version"]): c["cases"] for c in report["combinations"]
    }
    if (
        expected != actual
        or len(report["combinations"]) != len(expected)
        or report["producer_consumer_versions"] != len(expected)
        or report["native_or_qemu"] != len(TARGETS) * len(RELEASES)
        or report["trusted_sources"] != len(cases)
        or report["releases"] != {v: pin[0] for v, pin in RELEASES.items()}
        or report["targets"] != dict.fromkeys(TARGETS, sum(counts.values()))
        or report["consumer_checks"] != sum(expected.values())
        or report.get("source_map_checks") != sum(expected.values())
        or report["runtime_checks"] != len(TARGETS) * sum(counts.values())
        or report["opcodes"] != dict(zip(RELEASES, [38, 40, 47, 83, 85], strict=True))
    ):
        raise ValueError("incomplete release matrix")
    tests = report["target_tests"]
    if set(tests) != set(TARGETS) or len(set(tests.values())) != 1 or min(tests.values()) < 1:
        raise ValueError("missing or inconsistent target tests")
    for t in TARGETS.values():
        check_installation(t, list(RELEASES))
        if report.get("runtime_sha256", {}).get(t.name) != runtime_digest(t, list(RELEASES)):
            raise ValueError(f"runtime changed since validation: {t.name}")


def entries(python: bool) -> Iterator[Path]:
    for t in TARGETS.values():
        yield from runtime_files(t, list(RELEASES), python=python)


def pack(name: str, python: bool) -> Path:
    destination = DIST / f"{PREFIX}-linux-{name}.tar.xz"
    tmp = destination.with_suffix(".tmp")
    with tarfile.open(tmp, mode="w:xz", preset=3) as archive:
        for path in entries(python):
            info = archive.gettarinfo(str(path), str(path.relative_to(ROOT)))
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            info.mode = 0o755 if path.is_dir() or info.mode & 0o111 else 0o644
            if info.isfile():
                with path.open("rb") as stream:
                    archive.addfile(info, stream)
            else:
                archive.addfile(info)
    tmp.replace(destination)
    return destination


def bundle(products: list[Path]) -> Path:
    """Combine standalone downloads, license notices and an offline quick start."""
    guide = f"""LuaVibes {__version__} for Linux

The portable Python package requires Python 3.11 or later. Verify the
contents in this directory and install the wheel with these commands.

    sha256sum -c SHA256SUMS
    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --no-deps ./luavibes-{__version__}-py3-none-any.whl
    luavibes --help

For the sources, sample chunks, documentation and test tools, unpack the
source distribution. Run the example disassembly from that directory.

    tar -xzf luavibes-{__version__}.tar.gz
    cd luavibes-{__version__}
    luavibes -d tests/fixtures/chunks/ppc64-5.5-debug.luac

    luavibes --html tests/fixtures/chunks/ppc64-5.5-debug.luac -o example.html
    luavibes --luau --dec tests/fixtures/luau/v14-shared.luac
    luavibes --functions tests/fixtures/legacy/ppc64-5.0.3-debug.luac
    luavibes --patterns tests/fixtures/chunks/ppc64-5.5-debug.luac
    luavibes --pattern-catalog gt.calls --pattern-profile "Lua 5.4"

Open example.html in a browser for the offline explorer. See docs/inspection.md
for graphs, references, symbol export and function selection. See docs/patterns.md
for compiler evidence and alternative source forms, docs/assembly.md
for byte-preserving listings and docs/versions.md for historical and Luau formats.
Open {PREFIX}-patterns.html to compare compiler configurations and source forms.
Open {PREFIX}-research.html to search the project survey offline. Its external
links lead to source hosts when selected. The reference archives and private
inputs are excluded from this distribution.

The optional Linux bundles add 35 builds of Lua and seven Python test
environments. Extract them from inside the source directory.

    tar -xJf ../luavibes-{__version__}-linux-lua.tar.xz
    tar -xJf ../luavibes-{__version__}-linux-python.tar.xz

Foreign binaries require the corresponding QEMU user-mode executables.
GCC cross toolchains and the upstream download cache are not redistributed
in this bundle. See docs/build.md for acquiring and verifying them.

To map generated lines and check reconstruction against the trusted
native Lua compiler, set LUAVIBES_COMPILER_ROOT to the extracted source
directory containing artifacts, then run a compile-only check.

    export LUAVIBES_COMPILER_ROOT="$PWD"
    luavibes tests/fixtures/chunks/ppc64-5.5-strip.luac --verify --source-map -o checked.lua

This writes checked.lua and checked.lua.map.json. See docs/recovery.md
for symbol imports, strict mode, comparison levels and diagnostic limits.

The JSON files record the tests. The matrix report identifies
the tested Python implementation by source file digests. Optional LuaJIT
and LNUM compiler builds are described in docs/dialects.md. See LICENSE,
NOTICE and the individual target license files for distribution terms.
"""
    extra = {
        "START-HERE.txt": guide.encode(),
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        "NOTICE": (ROOT / "NOTICE").read_bytes(),
    }
    hashes = {f.name: digest(f) for f in products}
    hashes.update({name: hashlib.sha256(blob).hexdigest() for name, blob in extra.items()})
    extra["SHA256SUMS"] = "".join(f"{h}  {name}\n" for name, h in sorted(hashes.items())).encode()
    output = DIST / f"{PREFIX}-linux-release.zip"
    tmp = output.with_suffix(".tmp")
    with ZipFile(tmp, "w") as archive:
        for name, blob in sorted(extra.items()):
            archive.writestr(ZipInfo(f"{PREFIX}-release/{name}"), blob)
        for path in sorted(products):
            info = ZipInfo(f"{PREFIX}-release/{path.name}")
            with path.open("rb") as source, archive.open(info, "w") as destination:
                shutil.copyfileobj(source, destination)
    with ZipFile(tmp) as archive:
        for name, h in hashes.items():
            with archive.open(f"{PREFIX}-release/{name}") as entry:
                actual = hashlib.sha256()
                while part := entry.read(1 << 20):
                    actual.update(part)
                if actual.hexdigest() != h:
                    raise ValueError(f"archive verification failed for {name}")
    tmp.replace(output)
    output.with_suffix(".zip.sha256").write_text(f"{digest(output)}  {output.name}\n")
    return output


def check_packages(wheel: Path, sdist: Path, revision: dict[str, str]) -> None:
    """Match both distributions against the tested sources and their documentation."""
    modules = {
        name.removeprefix("src/"): h for name, h in revision.items() if name.startswith("src/")
    }
    with ZipFile(wheel) as package:
        names = package.namelist()
        actual = {name for name in names if name.startswith("luavibes/") and not name.endswith("/")}
        if actual != set(modules) or len(names) != len(set(names)):
            raise ValueError("unexpected or missing wheel modules")
        for name, expected in modules.items():
            if hashlib.sha256(package.read(name)).hexdigest() != expected:
                raise ValueError(f"outdated wheel: {name}")
    required = revision.copy()
    for name in ("LICENSE", "NOTICE", "README.md", "docs/research/catalog.json"):
        required[name] = digest(ROOT / name)
    for doc in (ROOT / "docs").rglob("*.md"):
        required[str(doc.relative_to(ROOT))] = digest(doc)
    with tarfile.open(sdist) as source:
        files = {entry.name: entry for entry in source if entry.isfile()}
        actual = {
            name.removeprefix(f"{PREFIX}/src/")
            for name in files
            if name.startswith(f"{PREFIX}/src/luavibes/")
        }
        if actual != set(modules):
            raise ValueError("unexpected or missing source distribution modules")
        for name, expected in required.items():
            member = files.get(f"{PREFIX}/{name}")
            if member is None:
                raise ValueError(f"missing from sdist: {name}")
            item = source.extractfile(member)
            if item is None or hashlib.sha256(item.read()).hexdigest() != expected:
                raise ValueError(f"outdated sdist: {name}")


def main() -> None:
    check_report()
    revision = source_hashes()
    wheel = DIST / f"{PREFIX}-py3-none-any.whl"
    sdist = DIST / f"{PREFIX}.tar.gz"
    if not wheel.is_file() or not sdist.is_file():
        sys.exit("run python -m build first")
    check_packages(wheel, sdist, revision)
    library = DIST / f"{PREFIX}-research.html"
    library.write_text(render(inventory()), encoding="utf-8")
    patterns = DIST / f"{PREFIX}-patterns.html"
    patterns.write_text(pattern_browser() + "\n", encoding="utf-8")
    products = [wheel, sdist, pack("lua", False), pack("python", True), library, patterns]
    samples = DIST / f"{PREFIX}-edge-cases.zip"
    if samples.exists():
        if samples.with_suffix(".zip.sha256").read_text().split()[0] != digest(samples):
            raise ValueError("edge-case archive checksum mismatch")
        with ZipFile(samples) as examples:
            if json.loads(examples.read("edge-cases/revision.json")) != revision:
                raise ValueError("outdated edge-case archive")
        products.append(samples)
    for label, report in (
        ("matrix", REPORT),
        ("patterns", ARTIFACTS / "validation/patterns.json"),
        ("releases", ARTIFACTS / "validation/releases.json"),
        ("upstream", ARTIFACTS / "validation/upstream.json"),
        ("dialects", ARTIFACTS / "validation/dialects.json"),
        ("wheel", ARTIFACTS / "validation/wheel.json"),
        ("references", ARTIFACTS / "validation/references.json"),
        ("numeric", ARTIFACTS / "validation/numeric.json"),
        ("large", ARTIFACTS / "validation/large.json"),
        ("stress", ARTIFACTS / "validation/stress.json"),
        ("recovery", ARTIFACTS / "validation/recovery.json"),
        ("legacy", ARTIFACTS / "validation/legacy.json"),
        ("legacy-sources", ARTIFACTS / "validation/legacy-sources.json"),
        ("luau", ARTIFACTS / "validation/luau.json"),
        ("community", ARTIFACTS / "validation/community.json"),
        ("inspection", ARTIFACTS / "validation/inspection.json"),
        ("luau-behavior", ARTIFACTS / "validation/luau-behavior.json"),
    ):
        if report.exists():
            receipt = json.loads(report.read_text())
            if label == "wheel":
                if receipt.get("sha256") != digest(wheel):
                    continue
            elif receipt.get("source_sha256") != revision:
                if label == "matrix":
                    raise ValueError("matrix changed during packaging")
                print(f"Skipping outdated report {label}", file=sys.stderr)
                continue
            if (
                receipt.get("errors")
                or receipt.get("failed")
                or receipt.get("failures")
                or receipt.get("status", "passed") != "passed"
            ):
                raise ValueError(f"failed validation report: {label}")
            saved = DIST / f"{PREFIX}-{label}.json"
            shutil.copyfile(report, saved)
            products.append(saved)
    check_report()
    if revision != source_hashes():
        raise ValueError("sources changed during packaging")
    products.append(bundle(products))
    checksums = "".join(f"{digest(f)}  {f.name}\n" for f in sorted(products))
    (DIST / "SHA256SUMS").write_text(checksums)
    print(checksums, end="")


if __name__ == "__main__":
    main()
