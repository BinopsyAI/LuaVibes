#!/usr/bin/env python3
"""Compare source recovery with rules off and on, then run isolated local text examples."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import build_dialects
import build_legacy
import build_luau
import check_releases
from check_legacy import modes
from pattern_cases import FIXTURES, behaviors, independent, snapshots
from pattern_compilers import Compiler, compilers
from targets import ARTIFACTS, RELEASES, TARGETS, digest
from validate import execute, save_report, source_hashes

from luadec import Chunk, Reconstruction, compare_chunks, compiler_patterns, reconstruct
from luadec.patterns.policy import policy
from luadec.patterns.signatures import profile


def cross() -> Iterator[Compiler]:
    for release, target in build_legacy.builds(True):
        if release == "3.2" or target.name == ("x86" if release == "2.4" else "x86_64"):
            continue
        for mode in modes(release):
            yield Compiler("legacy", release, mode, target.name)
    for mode in ("debug", "strip"):
        for arch in TARGETS:
            for release, _ in RELEASES.values():
                yield Compiler("target", release, mode, arch)
        for name, target in build_dialects.CROSS_JIT.items():
            yield Compiler("luajit", name, mode, target.name)


def runtime(c: Compiler) -> list[str]:
    """Invoke only the interpreter from this build's verified receipt."""
    target = TARGETS[c.arch]
    if c.family == "luau":
        if not build_luau.matches("0.751", runtime=True):
            raise ValueError("build the separate Luau 0.751 test interpreter")
        return [str(build_luau.TEST_VM / "runtime")]
    if c.family == "legacy":
        return [*target.runner, str(build_legacy.DEST / c.arch / c.release / "lua"), "-"]
    if c.family == "luajit":
        return [*target.runner, str(build_dialects.OUT / c.release / "luajit"), "-joff", "-"]
    if c.family == "puc":
        base = check_releases.OUT / c.release
        sha = json.loads((base / "receipt.json").read_text())["lua"]
    elif c.family == "lnum":
        base = build_dialects.OUT / c.release
        sha = json.loads((base / "build.json").read_text())["files"]["lua"]
    else:
        base = ARTIFACTS / c.arch / c.version
        sha = json.loads((base / "build.json").read_text())["sha256"]["lua"]
    if digest(base / "lua") != sha:
        raise ValueError(f"unverified interpreter {c.name}")
    return [*target.runner, str(base / "lua"), "-"]


def grade(c: Compiler, chunk: Chunk, result: Reconstruction) -> str:
    rebuilt = c.compile(result.source)
    return compare_chunks(
        chunk,
        rebuilt,
        generated_functions=result.generated_functions,
        rebuilt_paths=result.rebuilt_paths,
    ).status


def compare(c: Compiler, chunk: Chunk, name: str, counts: Counter[str]) -> None:
    counts["cases"] += 1
    if chunk.inspection_only or name == "luau.class":
        view = compiler_patterns(chunk)
        if not view["functions"] or any(f["decisions"] for f in view["functions"]):
            raise ValueError("expected native inspection only")
        counts["inspection_only"] += 1
        return
    original = reconstruct(chunk, use_patterns=False, source_map=False)
    recovered = reconstruct(chunk)
    if original.pattern_evidence:
        raise ValueError("disabled rules contributed to source")
    before = grade(c, chunk, original)
    after = before if original.source == recovered.source else grade(c, chunk, recovered)
    if after not in ("structural", "exact") or (before == "exact" and after != "exact"):
        raise ValueError(f"round trip {before} -> {after}")
    counts["compared"] += 1
    counts["before_" + before] += 1
    counts["after_" + after] += 1
    counts["gained_exact"] += int(before != "exact" and after == "exact")
    counts["changed"] += int(original.source != recovered.source)
    if recovered.pattern_evidence:
        if not recovered.source_map or "pattern_evidence" not in recovered.source_map:
            raise ValueError("missing decision evidence")
        frames = dict(chunk.main.walk())
        for event in recovered.pattern_evidence:
            if not 1 <= event.first <= event.pc <= event.last <= len(frames[event.function].code):
                raise ValueError("incorrect native evidence coordinates")
            counts.update(event.actions)


def run(item: tuple[Compiler, bool]) -> dict[str, Any]:
    c, training = item
    c.provenance()
    report: dict[str, Any] = dict(
        compiler=c.name,
        profile="",
        independent=Counter(),
        behavior=Counter(),
        training=Counter(),
        failures=[],
    )
    seen = profile(c.compile("OUT = 17"))
    if seen not in policy()["profiles"]:
        raise ValueError(f"missing profile {seen}")
    report["profile"] = seen
    corpus = list(c.examples())
    known = {p.source for p in corpus}
    for name, source in independent(c):
        if source in known:
            raise ValueError(f"training overlap {name}")
        try:
            compare(c, c.compile(source), name, report["independent"])
        except Exception as exc:
            report["failures"].append(f"independent {name} {str(exc)[:300]}")
    if training:
        for p in corpus:
            try:
                compare(c, c.compile(p.source), p.name, report["training"])
            except Exception as exc:
                report["failures"].append(f"training {p.name} {str(exc)[:300]}")
    if c.revision != 100:
        command = runtime(c)
        for name, source in behaviors(c):
            try:
                if source in known:
                    raise ValueError("behavior program in training corpus")
                chunk = c.compile(source)
                result = reconstruct(chunk, source_map=False)
                # Both texts originate in pattern_cases.behaviors(). Never
                # run an input chunk or an outside source on this path.
                reference = execute(command, source.encode())
                if (
                    not reference[0]
                    or reference[1]
                    or execute(command, result.source.encode()) != reference
                ):
                    raise ValueError("runtime trace differs")
                report["behavior"]["passed"] += 1
                report["behavior"]["decisions"] += len(result.pattern_evidence)
            except Exception as exc:
                report["failures"].append(f"behavior {name} {str(exc)[:300]}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j", "--jobs", type=int, default=5)
    parser.add_argument("--all", action="store_true", help="also check the cross-compiled ABIs")
    parser.add_argument(
        "--training", action="store_true", help="also recompile all mining examples"
    )
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "validation/patterns.json")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    revision = source_hashes()
    host = {c.name: c for c in compilers()}
    if snapshots(host) != FIXTURES.read_bytes():
        raise ValueError("reference fixtures differ from verified compilers")
    tasks = [(c, args.training) for c in host.values()]
    if args.all:
        tasks.extend((c, False) for c in cross())
    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        records = []
        for item in pool.map(run, tasks):
            records.append(item)
            if item["failures"]:
                print(item["compiler"], item["failures"][:3], flush=True)
            elif len(records) % 25 == 0:
                print(len(records), "compiler configurations checked", flush=True)
    observed = {row["profile"] for row in records}
    if observed != set(policy()["profiles"]):
        raise ValueError("some supported compiler profiles were not exercised")
    stats = {}
    for suite in ("independent", "behavior", "training"):
        totals: Counter[str] = Counter()
        for row in records:
            totals.update(row[suite])
        stats[suite] = dict(totals)
        print(suite, stats[suite])
    failed = sum(len(row["failures"]) for row in records)
    save_report(
        args.output,
        dict(
            profiles=len(observed),
            configurations=len(records),
            failures=failed,
            results=stats,
            all_targets=args.all,
            records=records,
            luau_runtime="0.751",
        ),
        revision,
    )
    if failed:
        raise SystemExit(f"{failed} compiler pattern checks failed")
    if not stats["independent"].get("gained_exact"):
        raise SystemExit("no independent improvement")


if __name__ == "__main__":
    main()
