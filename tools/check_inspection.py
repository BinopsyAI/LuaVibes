#!/usr/bin/env python3
"""Compare inspection output across CPUs, reassemble raw chunks, and verify exported functions."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from collections import Counter
from pathlib import Path
from typing import Any

from build_targets import PYTHON, python_command
from inspection_worker import digest, run
from targets import ARTIFACTS, RELEASES, ROOT, TARGETS
from validate import FIXTURES, execute, save_report, source_hashes, trusted

from luavibes import (
    assemble,
    assembly,
    difference,
    listing,
    load,
    load_luau,
    reconstruct,
    verify,
)
from luavibes.comparison import changes
from luavibes.inspection.selection import selected
from luavibes.luau import LuauChunk
from luavibes.stack.lower import lower as lower_stack
from luavibes.verify import _compile, _program

WORKER = ROOT / "tools/inspection_worker.py"


def fixture_paths() -> list[Path]:
    items = []
    for folder in ("chunks", "dialects", "legacy", "luau"):
        base = FIXTURES / folder
        records = json.loads((base / "manifest.json").read_bytes())
        if set(records) != {p.name for p in base.glob("*.luac")}:
            raise ValueError(f"unindexed {folder} fixtures")
        for name, info in sorted(records.items()):
            path = base / name
            if path.parent != base or digest(path.read_bytes()) != info["sha256"]:
                raise ValueError(f"invalid fixture {name}")
            items.append(path)
    items.append(FIXTURES / "bytecode/shopcommon.luac")
    return items


def produced(arch: str) -> list[Path]:
    root = ARTIFACTS / "validation/all" / arch
    cases = trusted()
    expected = {
        f"{v}/{name}.{tag}.luac"
        for v in RELEASES
        for name, (minimum, _) in cases.items()
        if minimum <= v
        for tag in ("debug", "strip")
    }
    if set(json.loads((root / "manifest.json").read_bytes())) != expected:
        raise ValueError(f"incomplete producer {arch}, run tools/validate.py --all first")
    return [root / n for n in sorted(expected)]


def producer(arch: str) -> int:
    files = produced(arch)
    for path in files:
        data = path.read_bytes()
        if assemble(assembly(b"offset" + data + b"padding", 6)) != data:
            raise ValueError(f"wrong reassembled bytes from {arch} {path.name}")
    return len(files)


def target(arch: str, payload: bytes) -> dict[str, Any]:
    t = TARGETS[arch]
    raw, _ = execute([*python_command(t), str(WORKER)], payload, python=t, seconds=5400)
    info = json.loads(raw)
    if (info.pop("bits"), info.pop("endian"), info.pop("version")) != (t.bits, t.endian, PYTHON):
        raise ValueError(f"wrong Python ABI for {arch}")
    print(f"Inspected {len(info['receipts'])} inputs on {arch}", flush=True)
    return info


def export(path: Path) -> Counter[str]:
    c = (load_luau if path.parent.name == "luau" else load)(path)
    counts: Counter[str] = Counter()
    if c.inspection_only:
        return counts
    for name, p in c.main.walk():
        if name == "main":
            continue
        rows = listing(c, function=name, children=False, raw=True)["functions"]
        if len(rows) != 1 or rows[0]["path"] != name or len(rows[0]["instructions"]) != len(p.code):
            raise ValueError(f"selection mismatch for {path} {name}")
        child = reconstruct(c, function=name, annotate=True)
        expected = {key for key, _ in selected(c, name)}
        if not child.source_map or any(
            row["function"] not in expected for row in child.source_map["lines"]
        ):
            raise ValueError("an exported source map names an unrelated function")
        result = verify(c, child)
        if not result.passed:
            raise ValueError(f"{path.name} {name}: {result.message}")
        counts[result.status] += 1
        counts["exported"] += 1
        if child.captures:
            counts["factories"] += 1
    hinted = reconstruct(c, infer_names=True)
    baseline = reconstruct(c, source_map=False)
    if baseline.source != hinted.source:
        compiler = _program(c, None)
        chunks = [
            _compile(
                compiler,
                (x.source + "\n").encode(),
                c.is_jit,
                10,
                c if isinstance(c, LuauChunk) else None,
                stack=c if c.is_stack else None,
            )
            for x in (baseline, hinted)
        ]
        if not difference(*chunks)["decoded_equal"]:
            # Lua 3.2 interns some source identifiers in the executable
            # pool. Renaming a local can move K indices, so verify the
            # complete resolved operations and map/list operands as well.
            if c.version != "3.2":
                raise ValueError(f"label changed executable fields for {path.name}")
            left, right = (lower_stack(k) for k in chunks)
            for (x, p1), (y, p2) in zip(left.main.walk(), right.main.walk(), strict=True):
                if (
                    x != y
                    or changes(p1, p2)
                    or p1.map_keys != p2.map_keys
                    or p1.list_offsets != p2.list_offsets
                    or p1.unreachable_children != p2.unreachable_children
                ):
                    raise ValueError(f"label changed resolved Lua 3.2 fields for {path.name}")
            counts["resolved_label_comparisons"] += 1
        counts["label_comparisons"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="include the architecture matrix and compiler checks"
    )
    parser.add_argument(
        "--portable",
        action="store_true",
        help="run just the checked-in corpus on all target Pythons",
    )
    parser.add_argument("-j", "--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.jobs < 1 or (args.all and args.portable):
        parser.error("select one positive job count and scope")
    revision = source_hashes()
    files = fixture_paths()
    if args.all:
        files.extend(produced("x86_64"))
    entries = [
        (str(p), digest(p.read_bytes()), p.parent.name, p.is_relative_to(FIXTURES)) for p in files
    ]
    job = {"inputs": entries}
    payload = json.dumps(job).encode()
    reference = run(job)
    checks = {}
    totals: Counter[str] = Counter()
    output = "inspection-local.json"
    if args.all or args.portable:
        output = "inspection.json" if args.all else "inspection-portable.json"
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(TARGETS)) as workers:
            tasks = {arch: workers.submit(target, arch, payload) for arch in TARGETS}
            if args.all:
                with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as builders:
                    totals["producer_round_trips"] = sum(builders.map(producer, TARGETS))
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
                    for row in pool.map(export, files):
                        totals.update(row)
            for arch, task in tasks.items():
                actual = task.result()
                if actual != reference:
                    delta = next(
                        (
                            k
                            for k, v in reference["receipts"].items()
                            if actual["receipts"].get(k) != v
                        ),
                        "totals",
                    )
                    raise ValueError(f"{arch} differs on {delta}")
                checks[arch] = len(actual["receipts"])
    if not files or reference["stats"]["inputs"] != len(files):
        raise ValueError("missing inspection output")
    identity = digest(
        {
            str(Path(path).relative_to(ROOT)): receipt
            for path, receipt in reference["receipts"].items()
        }
    )
    summary = dict(
        status="passed",
        view_sha256=identity,
        stats=reference["stats"],
        targets=checks,
        comparisons=dict(totals),
    )
    save_report(ARTIFACTS / "validation" / output, summary, revision)
    print(summary)


if __name__ == "__main__":
    main()
