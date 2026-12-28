#!/usr/bin/env python3
"""Compare pinned community language fixtures. Only compile text, never call a program."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from zipfile import ZipFile

from check_luau import compile_program
from targets import ARTIFACTS, CACHE, RELEASES, TOOLS, fetch
from validate import execute, save_report, signature, source_hashes

from luavibes import (
    assemble,
    assembly,
    compare_chunks,
    control_flow,
    load,
    reconstruct,
)
from luavibes.binary.extractor import validate_references
from luavibes.disassembler.operands import operands
from luavibes.opcodes import instructions

PINS = json.loads((TOOLS / "community.json").read_text())
CONFORMANCE = set(
    """attrib basic calls closure constructs events ifelseexpr iter literals locals
 math move strings tables vararg""".split()
)
EXCLUDED = re.compile(
    r"crash|exploit|malware|obfusc|crypt|decryp|anti_|malformed|loader|armor|inject|stress|invalid|surplus|excess_iterator",
    re.I,
)


@dataclass(frozen=True)
class Example:
    project: str
    path: str
    digest: str
    dialect: str
    text: bytes


def fingerprint(rows: list[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(rows)) + "\n").encode()).hexdigest()


def examples(offline: bool) -> Iterator[Example]:
    seen = set()
    for pin in PINS:
        project = pin["name"]
        archive = fetch(pin["url"], pin["sha256"], offline)
        batch = []
        with ZipFile(archive) as z:
            if z.comment.decode("ascii") != pin["revision"]:
                raise ValueError(f"wrong archive revision for {project}")
            for m in z.infolist():
                path = m.filename.partition("/")[2]
                if (
                    not path.startswith(tuple(pin["paths"]))
                    or not path.endswith((".lua", ".luau"))
                    or m.file_size > 200000
                    or m.external_attr >> 28 == 10
                    or EXCLUDED.search(path)
                ):
                    continue
                if (
                    project == "luau-lang/luau"
                    and path.rsplit("/", 1)[-1].rsplit(".", 1)[0] not in CONFORMANCE
                ):
                    continue
                raw = z.read(m)
                if (
                    not raw.strip()
                    or raw.startswith((b"\x1b", b"#!"))
                    or b"\0" in raw
                    or b"\x1b" in raw
                ):
                    continue
                h = hashlib.sha256(raw).hexdigest()
                dialect = (
                    "luau"
                    if "luau" in path or project == "luau-lang/luau"
                    else "jit"
                    if "luajit" in path or "luajit" in project
                    else "lua"
                )
                if (dialect, h) in seen:
                    continue
                seen.add((dialect, h))
                batch.append(Example(project, path, h, dialect, raw))
        sig = fingerprint([r.digest + " " + r.dialect + " " + r.path for r in batch])
        if len(batch) != pin["samples"] or sig != pin["selection_sha256"]:
            raise ValueError(f"source selection changed for {project}")
        yield from batch


def profiles(case: Example) -> list[str]:
    if case.dialect != "lua":
        return [case.dialect]
    match = re.search(r"(?:/|_lua)(5[1-5])_", case.path)
    return ["5." + match[1][1]] if match else list(RELEASES)


def compile_only(profile: str, text: bytes, strip: bool) -> bytes:
    # Look past a UTF-8 BOM only to check for binary input. Hand the
    # original bytes to each compiler so its text acceptance is observable.
    start = text.removeprefix(b"\xef\xbb\xbf").lstrip()
    if start.startswith((b"\x1b", b"#!")) or b"\0" in text:
        raise ValueError("expected source text")
    if profile == "luau":
        return compile_program(14, text, (1, 0 if strip else 2, 0))[0]
    if profile == "jit":
        # Compile and serialize. The loaded function is never called.
        driver = (
            'local s=io.read("*a");assert(s:byte(1)~=27);'
            'local f=assert(loadstring(s,"=case"));io.write(string.dump(f,'
            + str(strip).lower()
            + "))"
        )
        return execute([str(CACHE / "dialects/luajit-v2.1/luajit"), "-joff", "-e", driver], text)[0]
    compiler = str(ARTIFACTS / "x86_64" / profile / "luac")
    return execute([compiler, *(["-s"] if strip else []), "-o", "-", "-"], text)[0]


def check(case: Example) -> tuple[Counter[str], list[str]]:
    counts: Counter[str] = Counter()
    declined = []
    for profile in profiles(case):
        for strip in (False, True):
            try:
                data = compile_only(profile, case.text, strip)
            except RuntimeError as exc:
                # The complete rejected set is pinned. A tool failure or
                # disappearance of a previously accepted input must fail.
                if profile in RELEASES and str(exc).splitlines()[0].endswith("exited 1"):
                    declined.append(f"{case.digest} {profile} {strip}")
                    continue
                raise
            kind = "luau" if profile == "luau" else None
            c = load(data, version=kind)
            validate_references(c)
            counts["instructions"] += sum(len(p.code) for _, p in c.main.walk())
            counts["functions"] += sum(1 for _ in c.main.walk())
            if c.length != len(data) or assemble(assembly(data, version=kind)) != data:
                raise ValueError("lossless listing differs")
            if profile in RELEASES:
                cmd = [str(ARTIFACTS / "x86_64" / profile / "luac"), "-p", "-l", "-l", "-"]
                # Only this compiler's own fresh output goes to its printer.
                reference = signature(execute(cmd, data)[0])
                decoded = []
                for _, p in c.main.walk():
                    hide = False
                    for i in instructions(p, profile):
                        if not hide:
                            line = p.lines[i.pc] if p.lines and p.lines[i.pc] > 0 else 0
                            decoded.append(f"{i.pc + 1} {line} {i.name} {operands(i)}".rstrip())
                        hide = not i.modern and i.name == "SETLIST" and i.c == 0
                if "\n".join(decoded) != reference:
                    raise ValueError("compiler listing differs")
            flow = control_flow(c)
            if len(flow["functions"]) != sum(1 for _ in c.main.walk()):
                raise ValueError("missing function in graph")
            source = reconstruct(c)
            text = (source.source + "\n").encode()
            if (
                not source.source_map
                or source.source_map["source_sha256"] != hashlib.sha256(text).hexdigest()
            ):
                raise ValueError("source map mismatch")
            other = load(compile_only(profile, text, False), version=kind)
            result = compare_chunks(
                c,
                other,
                generated_functions=source.generated_functions,
                rebuilt_paths=source.rebuilt_paths,
            )
            if not result.passed:
                raise ValueError(result.message)
            counts[result.status] += 1
            counts[profile] += 1
    return counts, declined


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    p.add_argument("-j", "--jobs", type=int, default=5)
    args = p.parse_args()
    if args.jobs < 1:
        p.error("jobs must be positive")
    revision = source_hashes()
    inputs = list(examples(args.offline))
    results: dict[str, Counter[str]] = defaultdict(Counter)
    declined: dict[str, list[str]] = defaultdict(list)
    failures: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as workers:
        jobs = [workers.submit(check, c) for c in inputs]
        for seq, (case, task) in enumerate(zip(inputs, jobs, strict=True), 1):
            try:
                counts, skipped = task.result()
                results[case.project].update(counts)
                declined[case.project].extend(skipped)
            except Exception as exc:
                failures.append(dict(project=case.project, path=case.path, reason=str(exc)[:250]))
                print("Failed", case.project, case.path, type(exc).__name__, flush=True)
            if seq % 200 == 0:
                print(f"Checked {seq} of {len(inputs)} sources", flush=True)
    for pin in PINS:
        skipped = declined[pin["name"]]
        if len(skipped) != pin["declines"] or fingerprint(skipped) != pin["declines_sha256"]:
            failures.append(dict(project=pin["name"], reason="compiler input acceptance changed"))
    totals = sum(results.values(), Counter())
    checks = totals["exact"] + totals["structural"]
    refusals = sum(map(len, declined.values()))
    if checks + refusals != sum(2 * len(profiles(x)) for x in inputs):
        failures.append(dict(reason="missing compiler comparison"))
    print(checks, "comparisons", refusals, "input declines", len(failures), "errors")
    save_report(
        ARTIFACTS / "validation/community.json",
        dict(
            status="failed" if failures else "passed",
            sources=len(inputs),
            checks=checks,
            input_declines=refusals,
            totals=totals,
            projects=results,
            executed=0,
            errors=failures,
        ),
        revision,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
