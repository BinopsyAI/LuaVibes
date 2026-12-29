#!/usr/bin/env python3
"""Compare real luac listings, target Python analyses and trusted runtime outputs."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

from build_targets import PYTHON, python_command, python_env
from targets import ARTIFACTS, RELEASES, ROOT, SOURCES, Target, arguments, digest, sums

sys.path.insert(0, str(ROOT / "src"))
from extended import extended_constant

from luavibes.opcodes import TABLES

FIXTURES = ROOT / "tests/fixtures"
WORKER = ROOT / "tools/validation_worker.py"
ROW = re.compile(rb"^[ \t]*(\d+)\t\[(-|\d+)\]\t([A-Z0-9_]+)[ \t]*([^\n;]*)", re.M)


def signature(listing: bytes) -> str:
    rows = [
        f"{int(pc)} {int(ln) if ln != b'-' else 0} {op.decode()} {args.decode().strip()}".rstrip()
        for pc, ln, op, args in ROW.findall(listing)
    ]
    if not rows:
        raise ValueError("empty luac listing")
    return "\n".join(rows)


def check_opcodes(version: str) -> int:
    release, sha = RELEASES[version]
    source = SOURCES / f"lua-{release}.tar.gz"
    if digest(source) != sha:
        raise ValueError(f"bad upstream checksum: {source}")
    with tarfile.open(source) as archive:
        stream = archive.extractfile(f"lua-{release}/src/lopcodes.c")
        if stream is None:
            raise ValueError("missing upstream opcode table")
        ops = re.findall(r"i(\w+)\)\s*/\* OP_(\w+)", stream.read().decode())
    if not ops or TABLES[version].entries != {i: (n, mode) for i, (mode, n) in enumerate(ops)}:
        raise ValueError(f"opcode table differs from Lua {release}")
    return len(ops)


def trusted() -> dict[str, tuple[str, bytes]]:
    result = {}
    manifest = json.loads((FIXTURES / "trusted.json").read_text())
    if not manifest:
        raise ValueError("empty trusted fixture set")
    for name, expected in manifest.items():
        path = (FIXTURES / name).resolve()
        if not path.is_relative_to(FIXTURES) or path.suffix != ".lua" or path.stem in result:
            raise ValueError(f"invalid fixture {name}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected["sha256"] or data.startswith(b"\x1b"):
            raise ValueError(f"unreviewed fixture {name}")
        result[path.stem] = (expected["minimum"], data)
    return result


def execute(
    cmd: list[str],
    data: bytes = b"",
    *,
    python: Target | None = None,
    seconds: int = 10,
    diagnostic: str = "",
) -> tuple[bytes, bytes]:
    """Limit CPU time, address space, output size, core files and wall time."""
    # 32-bit user-mode QEMU reserves up to 4 GiB of host virtual address space.
    limit = ["prlimit", f"--cpu={seconds}", "--as=8589934592", "--fsize=33554432", "--core=0", "--"]
    env = python_env(python) if python else {"PATH": os.environ["PATH"], "LC_ALL": "C"}
    with (
        tempfile.TemporaryDirectory() as tmp,
        tempfile.TemporaryFile() as out,
        tempfile.TemporaryFile() as err,
    ):
        proc = subprocess.run(
            [*limit, *cmd],
            input=data,
            stdout=out,
            stderr=err,
            cwd=tmp,
            timeout=seconds + 15,
            env=env,
        )
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
    if proc.returncode:
        raise RuntimeError(
            f"{diagnostic} command {cmd} exited {proc.returncode}\n"
            + stdout[-1200:].decode(errors="replace")
            + stderr[-2500:].decode(errors="replace")
        )
    return stdout, stderr


def runtime_files(t: Target, versions: list[str], *, python: bool) -> Iterator[Path]:
    """Use the same file set for matrix validation and release packaging."""
    roots = [t.runtime] if python else [ARTIFACTS / t.name / v for v in versions]
    for root in roots:
        if not root.is_dir() or root.is_symlink():
            raise ValueError(f"expected runtime directory: {root}")
        for path in sorted(root.rglob("*")):
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError(f"unexpected file in runtime: {path}")
            yield path


def runtime_digest(t: Target, versions: list[str]) -> str:
    """Pin data files, library modules and executable modes as well as binaries."""
    revision = hashlib.sha256()
    for python in (False, True):
        for path in runtime_files(t, versions, python=python):
            revision.update(path.relative_to(ARTIFACTS).as_posix().encode() + b"\0")
            if path.is_dir():
                revision.update(b"D")
            else:
                revision.update(b"X" if path.stat().st_mode & 0o111 else b"F")
                revision.update(bytes.fromhex(digest(path)))
    return revision.hexdigest()


def check_installation(t: Target, versions: list[str]) -> None:
    if t.runner and not shutil.which(t.qemu):
        raise FileNotFoundError(t.qemu)
    cc = Path(t.tool("gcc"))
    if not cc.is_file():
        raise FileNotFoundError(cc)
    exe = t.runtime / "bin/python3"
    t.check_elf(exe)
    metadata = json.loads((t.runtime / "build.json").read_text())
    if (
        digest(exe) != metadata["sha256"]
        or metadata["version"] != PYTHON
        or metadata["toolchain"] != t.triple
    ):
        raise RuntimeError(f"{t.name} Python checksum or ABI mismatch")
    compiler = subprocess.check_output([cc, "--version"], text=True).splitlines()[0]
    pinned = sums("SHA512SUMS")[t.directory.name + ".tgz"]
    if compiler != metadata["compiler"] or pinned != metadata["toolchain_sha512"]:
        raise RuntimeError(f"{t.name} toolchain does not match Python build")
    for v in versions:
        base = ARTIFACTS / t.name / v
        build = json.loads((base / "build.json").read_text())
        if (build["release"], build["archive_sha256"]) != RELEASES[v]:
            raise RuntimeError(f"{base} is not the pinned release")
        if compiler != build["compiler"] or pinned != build["toolchain_sha512"]:
            raise RuntimeError(f"{t.name} toolchain does not match {base} build")
        for name in ("lua", "luac", "liblua.a", "lua.h", "luaconf.h", "lualib.h", "lauxlib.h"):
            if digest(base / name) != build["sha256"][name]:
                raise RuntimeError(f"{base / name} checksum mismatch")
            if name in ("lua", "luac"):
                t.check_elf(base / name)
                check = execute([*t.runner, str(base / name), "-v"])
                if RELEASES[v][0].encode() not in b"".join(check):
                    raise RuntimeError(f"{base / name} version mismatch")


def target_tests(t: Target) -> int:
    paths = [ROOT / "tests/unit", ROOT / "tests/integration"]
    cmd = [
        *python_command(t),
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-k",
        "not test_module_entrypoint",
        *(str(path) for path in paths),
    ]
    out, _ = execute(cmd, python=t, seconds=900, diagnostic=t.name)
    match = re.search(rb"(\d+) passed", out)
    if (
        not match
        or not re.search(rb"\b1 deselected\b", out)
        or re.search(rb"\b\d+ (?:skipped|xfailed|xpassed)\b", out)
    ):
        raise RuntimeError(f"{t.name}: incomplete target tests {out[-1500:]!r}")
    # Run the subprocess smoke test here so QEMU is explicit even when the
    # host has no binfmt handler for a foreign sys.executable.
    cli, err = execute(
        [*python_command(t), "-m", "luavibes", "-d", str(FIXTURES / "chunks/x86-5.3-strip.luac")],
        python=t,
        seconds=120,
        diagnostic=t.name,
    )
    if b"LOADK" not in cli or err:
        raise RuntimeError(f"{t.name}: module entry point failed")
    passed = int(match[1]) + 1
    print(f"{t.name}: {passed} target tests passed", flush=True)
    return passed


def source_hashes() -> dict[str, str]:
    """Inputs defining the implementation, test harness and checked-in examples."""
    files = [
        p
        for directory in ("src/luavibes", "tests", "tools")
        for p in (ROOT / directory).rglob("*.py")
    ]
    files.extend(p for p in FIXTURES.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    files.extend(
        ROOT / name
        for name in (
            "docs/research/catalog.json",
            "docs/research/catalog.html.in",
            "src/luavibes/py.typed",
            "src/luavibes/patterns/browser.html",
            "src/luavibes/patterns/browser.css",
            "src/luavibes/patterns/browser.js",
            "src/luavibes/patterns/catalog.json",
            "src/luavibes/patterns/programs.json",
            "src/luavibes/patterns/rules.json",
            "src/luavibes/inspection/explorer.html",
            "src/luavibes/inspection/explorer.css",
            "src/luavibes/inspection/explorer.js",
            "pyproject.toml",
            "MANIFEST.in",
            "toolchains/SHA512SUMS",
            "toolchains/wheels.sha256",
            "toolchains/official.json",
            "toolchains/legacy.json",
            "toolchains/luau.json",
            "toolchains/community.json",
            "tools/luau_fixture.cpp",
            "tools/luau_behavior.cpp",
            "tools/runtime_init.c",
            "tools/runtime_guest.lua",
            "toolchains/references.json",
            "toolchains/dialects.json",
            "toolchains/MUSL-COPYRIGHT",
        )
    )
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def save_report(path: Path, data: dict, revision: dict[str, str]) -> None:
    """Never label a run spanning two revisions as evidence for the newer one."""
    if revision != source_hashes():
        raise RuntimeError("implementation, tests or fixtures changed during validation")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps({**data, "source_sha256": revision}, indent=2) + "\n")


def prepare(t: Target, versions: list[str], cases: dict[str, tuple[str, bytes]], root: Path) -> int:
    check_installation(t, versions)
    out = root / t.name
    manifest = {}
    for v in versions:
        seen: set[str] = set()
        compiler = [*t.runner, str(ARTIFACTS / t.name / v / "luac")]
        lua = [*t.runner, str(ARTIFACTS / t.name / v / "lua"), "-"]
        (out / v).mkdir(parents=True, exist_ok=True)
        for name, (minimum, data) in cases.items():
            if minimum > v:
                continue
            description = f"{t.name} Lua {v} {name}"
            original = execute(lua, data, diagnostic=description)
            for strip in (False, True):
                key = f"{v}/{name}.{'strip' if strip else 'debug'}.luac"
                binary = execute(
                    [*compiler, *(["-s"] if strip else []), "-o", "-", "-"],
                    data,
                    diagnostic=description,
                )[0]
                if name == "extended_constants" and v != "5.1":
                    binary = extended_constant(binary)
                listing = execute(
                    [*compiler, "-p", "-l", "-l", "-"], binary, diagnostic=description
                )[0]
                seen.update(n.decode() for _, _, n, _ in ROW.findall(listing))
                (out / key).write_bytes(binary)
                manifest[key] = dict(
                    version=v, listing=signature(listing), strip=strip, endian=t.endian, bits=t.bits
                )
                (out / key).with_suffix(".stdout").write_bytes(original[0])
                (out / key).with_suffix(".stderr").write_bytes(original[1])
        required = {name for name, _ in TABLES[v].entries.values()}
        if seen != required:
            raise ValueError(
                f"{t.name} Lua {v} opcode coverage mismatch: {sorted(seen ^ required)}"
            )
        print(f"{t.name} Lua {v} compiled and listed all {len(seen)} opcodes", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest))
    return len(manifest)


def consume(consumer: Target, producer: Target, root: Path) -> dict:
    cmd = [*python_command(consumer), str(WORKER), str(root), consumer.name, producer.name]
    raw, _ = execute(cmd, python=consumer, seconds=1800)
    report = json.loads(raw)
    if (report["python"], report["bits"], report["endian"]) != (
        PYTHON,
        consumer.bits,
        consumer.endian,
    ):
        raise RuntimeError(f"{consumer.name} Python ABI mismatch")
    return report["results"]


def compare_runtime(t: Target, root: Path, results: dict) -> None:
    for key, (_, source_hash, map_hash) in results.items():
        if len(map_hash) != 64:
            raise RuntimeError(f"missing source map digest for {key}")
        chunk = root / t.name / key
        v = chunk.parent.name
        source = chunk.with_suffix(".lua").read_bytes()
        if hashlib.sha256(source).hexdigest() != source_hash:
            raise RuntimeError(f"recovered source checksum mismatch for {chunk}")
        compiler = [*t.runner, str(ARTIFACTS / t.name / v / "luac"), "-o", "-", "-"]
        binary = execute(compiler, source, diagnostic=str(chunk))[0]
        lua = [*t.runner, str(ARTIFACTS / t.name / v / "lua"), "-"]
        output = execute(lua, binary, diagnostic=str(chunk))
        expected = tuple(chunk.with_suffix(ext).read_bytes() for ext in (".stdout", ".stderr"))
        if output != expected:
            raise RuntimeError(
                f"{chunk}: output differs\n{str(output)[:500]}\nvs {str(expected)[:500]}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cross-architecture",
        action="store_true",
        help="run the producer/consumer product (also enabled by --all)",
    )
    args = arguments(parser, validation=True)
    cross = args.all or args.cross_architecture
    targets: list[Target] = args.targets
    versions: list[str] = args.versions
    start = time.monotonic()
    revision = source_hashes()
    cases = trusted()
    coverage = {v: check_opcodes(v) for v in versions}
    label = "all" if args.all else ("cross-" if cross else "") + "-".join(t.name for t in targets)
    root = ARTIFACTS / "validation" / label
    root.mkdir(parents=True, exist_ok=True)
    report = root / "report.json"
    report.write_text(json.dumps({"status": "running"}))

    def capture_error(kind, value, tb):
        report.write_text(json.dumps({"status": "failed", "error": str(value)}, indent=2) + "\n")
        sys.__excepthook__(kind, value, tb)

    sys.excepthook = capture_error
    runtimes = {t.name: runtime_digest(t, versions) for t in targets}
    print(
        f"Validating {len(cases)} trusted sources and {sum(coverage.values())} opcode definitions",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        counts = dict(
            zip(
                (t.name for t in targets),
                pool.map(lambda t: prepare(t, versions, cases, root), targets),
                strict=True,
            )
        )
        expected = 2 * sum(minimum <= v for v in versions for minimum, _ in cases.values())
        if any(n != expected or n == 0 for n in counts.values()):
            raise RuntimeError(f"incomplete fixture sets: {counts}")

        unit = {t.name: n for t, n in zip(targets, pool.map(target_tests, targets), strict=True)}
        if len(set(unit.values())) != 1:
            raise RuntimeError(f"different test counts across targets: {unit}")

        def local(t: Target) -> dict:
            results = consume(t, t, root)
            if len(results) != expected:
                raise RuntimeError(f"{t.name}: incomplete target results")
            compare_runtime(t, root, results)
            print(f"{t.name}: {len(results)} runtime comparisons passed", flush=True)
            return results

        baselines = {
            t.name: results for t, results in zip(targets, pool.map(local, targets), strict=True)
        }
        pairs = [(t, t) for t in targets]
        if cross:

            def verify(pair: tuple[Target, Target]) -> None:
                consumer, producer = pair
                actual = consume(consumer, producer, root)
                reference = baselines[producer.name]
                if actual != reference:
                    bad = next(
                        k
                        for k in actual.keys() | reference.keys()
                        if actual.get(k) != reference.get(k)
                    )
                    raise RuntimeError(f"{producer.name} -> {consumer.name} differs on {bad}")
                print(f"{producer.name} -> {consumer.name}: {len(actual)} matches", flush=True)

            foreign = [
                (targets[(i + j) % len(targets)], producer)
                for j in range(1, len(targets))
                for i, producer in enumerate(targets)
            ]
            list(pool.map(verify, foreign))
            pairs.extend(foreign)
    if source_hashes() != revision:
        raise RuntimeError("implementation, tests or fixtures changed during validation")
    if runtimes != {t.name: runtime_digest(t, versions) for t in targets}:
        raise RuntimeError("target runtime changed during validation")
    combinations = [
        dict(
            producer=p.name,
            consumer=c.name,
            version=v,
            cases=2 * sum(minimum <= v for minimum, _ in cases.values()),
        )
        for c, p in pairs
        for v in versions
    ]
    summary = dict(
        status="passed",
        native_or_qemu=len(targets) * len(versions),
        producer_consumer_versions=len(combinations),
        runtime_checks=sum(counts.values()),
        consumer_checks=len(pairs) * expected,
        source_map_checks=len(pairs) * expected,
        opcodes=coverage,
        target_tests=unit,
        trusted_sources=len(cases),
        releases={v: RELEASES[v][0] for v in versions},
        source_sha256=revision,
        runtime_sha256=runtimes,
        python=PYTHON,
        targets=counts,
        seconds=round(time.monotonic() - start, 2),
        combinations=combinations,
    )
    report.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Passed {len(combinations)} producer/consumer/version combinations, "
        f"{summary['runtime_checks']} runtime comparisons and {summary['consumer_checks']} analyses"
    )
    print(report)


if __name__ == "__main__":
    main()
