#!/usr/bin/env python3
"""Check generated source, PC origins, debug imports and compile-only verification."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from targets import ARTIFACTS, RELEASES, ROOT
from validate import FIXTURES, save_report, source_hashes, trusted

from luavibes import (
    Chunk,
    ReconstructionError,
    apply_symbols,
    decompile,
    listing,
    load,
    reconstruct,
    symbol_map,
    verify,
)


def check_map(c: Chunk, annotated: bool) -> tuple[int, int]:
    result = reconstruct(c, annotate=annotated)
    doc = result.source_map
    if not doc or result.source != decompile(c, annotate=annotated):
        raise ValueError("mapping changed the source")
    if doc["source_sha256"] != hashlib.sha256((result.source + "\n").encode()).hexdigest():
        raise ValueError("source hash mismatch")
    if len(doc["lines"]) != len(result.source.split("\n")):
        raise ValueError("missing generated line")
    by_path = {p["path"]: p["instructions"] for p in listing(c)["functions"]}
    annotations = set()
    for n, row in enumerate(doc["lines"], 1):
        if n != row["generated_line"]:
            raise ValueError("wrong generated line")
        function = row["function"]
        instructions = by_path[function]
        pc = row["pc"]
        if pc is None:
            if row["offset"] is not None or row["source_line"] is not None:
                raise ValueError("invented source location")
            continue
        if not 1 <= row["start_pc"] <= pc <= row["end_pc"] <= len(instructions):
            raise ValueError("invalid native instruction span")
        op = instructions[pc - 1]
        if op["offset"] != row["offset"] or (op["line"] or None) != row["source_line"]:
            raise ValueError(f"wrong native instruction at {function} pc {pc}")
        if row["kind"] == "annotation":
            annotations.add((function, pc))
    expected = sum(len(v) for v in by_path.values()) if annotated else 0
    if len(annotations) != expected:
        raise ValueError("annotation coverage mismatch")
    return len(doc["lines"]), len(annotations)


def check(path: Path) -> Counter[str]:
    data = path.read_bytes()
    c = load(data)
    if c.offset + c.length != len(data) or c.sha256 != hashlib.sha256(data[c.offset :]).hexdigest():
        raise ValueError("input identity mismatch")
    counts = Counter(inputs=1)
    for annotated in (False, True):
        total, annotations = check_map(c, annotated)
        counts.update(maps=1, lines=total, annotations=annotations)
    result = reconstruct(c, source_map=False)
    report = verify(c, result)
    if not report.passed:
        raise ValueError(f"{report.status}: {report.message}")
    counts[report.status] += 1
    warnings = any(x.severity == "warning" for x in result.diagnostics)
    try:
        result.require_strict()
    except ReconstructionError:
        if not warnings:
            raise
        counts["strict_refused"] += 1
    else:
        if warnings:
            raise ValueError("unreported strict risk")
        counts["strict_accepted"] += 1

    if path.name.endswith("-strip.luac"):
        donor = load(path.with_name(path.name.removesuffix("-strip.luac") + "-debug.luac"))
        wire = json.loads(json.dumps(symbol_map(c, donor)))
        for ref in (donor, wire):
            new = apply_symbols(c, ref)
            if not c.stripped or not new.symbols or decompile(new) != decompile(donor):
                raise ValueError("debug names or original state changed")
            if not verify(new, reconstruct(new, source_map=False)).passed:
                raise ValueError("assisted compilation mismatch")
            counts["symbol_imports"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dialects", action="store_true", help="include LuaJIT, LNUM and compact layouts"
    )
    parser.add_argument(
        "--matrix", action="store_true", help="also check the full x86-64 fixture manifest"
    )
    parser.add_argument("-j", "--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    revision = source_hashes()
    files = []
    for kind in ("chunks", "dialects") if args.dialects else ("chunks",):
        folder = FIXTURES / kind
        expected = json.loads((folder / "manifest.json").read_text())
        if not expected:
            raise ValueError("empty fixture inventory")
        for key, value in expected.items():
            path = folder / key
            if (
                path.parent != folder
                or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != value["sha256"]
            ):
                raise ValueError(f"invalid fixture {key}")
            files.append(path)
    if args.matrix:
        folder = ARTIFACTS / "validation/all/x86_64"
        seeds = trusted()
        wanted = {
            f"{v}/{name}.{tag}.luac"
            for v in RELEASES
            for name, (minimum, _) in seeds.items()
            if minimum <= v
            for tag in ("debug", "strip")
        }
        if set(json.loads((folder / "manifest.json").read_text())) != wanted:
            raise ValueError("run tools/validate.py --all before checking the matrix")
        files.extend(folder / key for key in sorted(wanted))

    def one(path: Path) -> tuple[Counter[str], str | None]:
        try:
            return check(path), None
        except Exception as e:
            return Counter(), f"{type(e).__name__}: {str(e)[:200]}"

    stats: Counter[str] = Counter()
    failures = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for path, (counts, problem) in zip(files, pool.map(one, files), strict=True):
            if problem is not None:
                failures.append(dict(file=str(path.relative_to(ROOT)), error=problem))
                print(path.name, problem, flush=True)
            stats.update(counts)
    passed = (
        not failures
        and stats["inputs"] == len(files)
        and stats["exact"] + stats["structural"] == len(files)
    )
    summary: dict[str, Any] = dict(
        status="passed" if passed else "failed",
        expected=len(files),
        results=dict(stats),
        failures=failures,
    )
    save_report(ARTIFACTS / "validation/recovery.json", summary, revision)
    print(dict(stats), "failures", len(failures))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
