#!/usr/bin/env python3
"""Compare historical dump readers to luac using only local, generated programs."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from build_legacy import DEST, builds, matches
from examples50 import more
from examples_stack import more_stack
from targets import ARTIFACTS, ROOT, Target
from validate import execute, save_report, source_hashes

sys.path.insert(0, str(ROOT / "src"))
from luavibes import (
    apply_symbols,
    assemble,
    assembly,
    compare_chunks,
    disassemble,
    listing,
    load,
    reconstruct,
    scan,
    symbol_map,
    verify,
)
from luavibes.opcodes import TABLES
from luavibes.stack.model import StackPrototype

SAMPLE = b'a=1\nb="example"\nif a>0 then a=a+3 end\nprint(a,b)\n'
CHILD = b"function f(x) local y={x,5.25}; return y[1] end\n"


def examples(version: str) -> Iterator[tuple[str, bytes]]:
    yield "sample", SAMPLE + (CHILD if version >= "3.1" else b"")
    yield "literal", b'\n\nlocal x=300\nlocal y=1.25\n\nz="same".."same"\nprint(x*y-1,z)\n'
    yield "branch", b"local a=2\nif a==2 then a=a+1 else a=a-1 end\nprint(a)\n"
    yield "repeat", b"a=0\nrepeat a=a+1 until a>=2\nprint(a)\n"
    yield "while", b"local a=0\nwhile a<3 do a=a+1 end\nprint(a)\n"
    yield "test", b"local a,b=1,nil\nprint(a and b or 20,not a,a~=b)\n"
    yield "record", b'local t={name="first",k=1,x=2}\nt.name="second"\nprint(t.name,t.k,t.x)\n'
    yield "list", b"local t={1,2,3,4,5,6,7,8,9,10}\nprint(t[1],t[9])\n"
    yield "function", CHILD + b"print(f(2))\n"
    if version >= "3.1":
        yield "varargs", b"function sum(x,...) return x+arg[1] end\nprint(sum(2,3))\n"
        yield (
            "wide",
            (
                "local a={" + ",".join(f'"item{i}"' for i in range(290)) + "}\nprint(a[289])\n"
            ).encode(),
        )
    if version >= "4.0":
        yield "numeric", b"local a=0\nfor i=1,3 do a=a+i end\nprint(a)\n"
        yield "generic", b"local a=0\nfor k,v in {1,2,3} do a=a+v end\nprint(a)\n"
    if version.startswith("5.0"):
        yield from more()
    else:
        yield from more_stack(version)
    if version in ("3.1", "3.2", "3.2.1", "3.2.2", "4.0", "4.0.1"):
        yield "closure", b"function f(x) return function(y) return %x+y end end\nprint(f(1)(3))\n"


def modes(version: str) -> dict[str, list[str]]:
    if version < "4":
        return {
            "plain": [],
            "debug": ["-d"],
            **({"native": ["-d", "-n"]} if version.startswith("3.2") else {}),
        }
    return {"debug": [], "strip": ["-s"]}


def compile_source(version: str, t: Target, source: bytes, flags: list[str]) -> tuple[bytes, bytes]:
    """Old compilers write normal files, even when given '-o -'."""
    luac = DEST / t.name / version / "luac"
    with tempfile.TemporaryDirectory() as work:
        cmd = [
            "prlimit",
            "--cpu=10",
            "--as=8589934592",
            "--fsize=33554432",
            "--core=0",
            "--",
            *t.runner,
            str(luac),
            *flags,
            "-l",
            "-o",
            "output",
            "-",
        ]
        res = subprocess.run(
            cmd,
            input=source,
            capture_output=True,
            cwd=work,
            timeout=20,
            env={"LC_ALL": "C", "PATH": os.environ["PATH"]},
        )
        result = Path(work) / "output"
        if res.returncode or not result.is_file():
            raise ValueError(
                f"{version} {t.name}: luac returned {res.returncode}: {res.stderr[:240]!r}"
            )
        return result.read_bytes(), res.stdout


# The first three releases print indices from the compiler's transient symbol
# table. Serialized uses contain relocation links instead. Compare resolved names.
_EARLY = re.compile(r"^\s*(\d+)\s+([A-Z][A-Z_0-9]*)\s*([^;]*)")
_STACK = re.compile(r"^\s*(\d+)\s+([0-9A-F]+)\s+([A-Z][A-Z_0-9]*)\s*([^;]*)")
_WORD = re.compile(r"^\s*(\d+)\s+\[(-|\d+)\]\s+([A-Z][A-Z_0-9]*)\s*([^;]*)")


def compare_listing(
    version: str, doc: dict[str, Any], compiled: bytes, *, stripped: bool = False
) -> int:
    early, variable = version < "3.1", version < "4"
    pattern = _EARLY if early else _STACK if variable else _WORD
    actual = [(p, row) for p in doc["functions"] for row in p["instructions"]]
    index = 0
    fields: list[str] = []
    lines = iter(compiled.decode("ascii", "replace").split("\n"))
    for text in lines:
        m = pattern.match(text)
        if not m:
            continue
        name, args = m.groups()[-2:]
        if name == "FIELD":
            if not fields or fields.pop(0) != text.partition(";")[2].strip().strip('"'):
                raise ValueError("record field mismatch")
            continue
        if fields or index == len(actual):
            raise ValueError(f"unexpected reference row {text}")
        p, row = actual[index]
        index += 1
        key = "byte" if variable else "pc"
        if int(m[1]) != row[key] or name != row["name"]:
            raise ValueError(f"reference {m[1]} {name}, decoded {row[key]} {row['name']}")
        if not variable and not stripped and m[2] != str(row["line"] or "-"):
            raise ValueError(f"line mismatch at {name} {row[key]}: {m[2]} vs {row['line']}")
        if variable and not early and m[2].lower() != row["raw"]:
            raise ValueError(f"word mismatch at {row[key]}")
        values = [p["constants"][i]["value"] for i in row.get("constants", [])]
        if early and name == "STORERECORD":
            fields = values
            if int(args) != len(values):
                raise ValueError("wrong number of fields")
        elif early and values:
            # Early luac prints embedded newlines literally inside quotes.
            for _ in range(values[0].count("\n")):
                text += "\n" + next(lines, "")
            expected = '"' + values[0] + '"' if name in ("PUSHSTRING", "PUSHSELF") else values[0]
            if text.partition(";")[2].strip() != expected:
                raise ValueError(f"relocation mismatch {values}: {text}")
        elif early and name == "PUSHFUNCTION":
            if row["child"] is None:
                raise ValueError("child not bound")
        elif early and name == "PUSHFLOAT":
            if args.strip() != format(float(row["operands"]), "g"):
                raise ValueError("float mismatch")
        elif version == "3.0" and "LOCAL" in name and not args.strip():
            pass  # luac omits these operands when no local names are available.
        elif args.split() != row["operands"].split():
            raise ValueError(
                f"operand mismatch at {name} {row[key]}: {args!r} vs {row['operands']!r}"
            )
        if target := re.search(r"; to (\d+)", text):
            destination = p["instructions"][row["target"] - 1][key]
            if destination != int(target[1]):
                raise ValueError(f"jump target mismatch {destination} vs {target[1]}")
    if fields or not index or index != len(actual):
        raise ValueError(f"{index} compiler rows for {len(actual)} instructions")
    return index


def check(version: str, t: Target) -> dict[str, Any]:
    if not matches(version, t):
        raise ValueError(f"build Lua {version} for {t.name} with tools/build_legacy.py")
    count = words = runtime = exact = imports = 0
    covered: set[str] = set()
    for name, source in examples(version):
        donor = None
        for mode, flags in modes(version).items():
            try:
                raw, reference = compile_source(version, t, source, flags)
                if assemble(assembly(raw)) != raw:
                    raise ValueError("historical byte round trip differs")
                c = load(raw)
                if c.length != len(raw) or len(list(scan(b"start" + raw + b"end"))) != 1:
                    raise ValueError("wrong dump length")
                doc = listing(c)
                words += compare_listing(version, doc, reference, stripped=mode == "strip")
                if not disassemble(c) or json.loads(disassemble(c, as_json=True)) != json.loads(
                    json.dumps(doc)
                ):
                    raise ValueError("inconsistent disassembly")
                if any(f.get("stack_analysis_error") for f in doc["functions"]):
                    raise ValueError("historical stack-height analysis failed")
                recovered = reconstruct(c)
                if not c.is_stack:
                    if mode == "debug":
                        donor = c
                    elif donor is not None:
                        assisted = apply_symbols(c, symbol_map(c, donor))
                        if reconstruct(assisted).source != reconstruct(donor).source:
                            raise ValueError("donor and assisted reconstruction differ")
                        imports += 1
                if not recovered.source_map:
                    raise ValueError("missing map")
                mapping = dict(c.main.walk())
                for line in recovered.source_map["lines"]:
                    if line["pc"] is not None:
                        p = mapping[line["function"]]
                        pc = line["pc"] - 1
                        expected = (
                            p.rows[pc].offset
                            if isinstance(p, StackPrototype)
                            else p.code_offset + pc * c.header.instruction_size
                        )
                        if line["offset"] != expected:
                            raise ValueError("wrong instruction byte offset")
                rebuilt = load(
                    compile_source(
                        version, t, recovered.source.encode(), flags if version < "4" else []
                    )[0]
                )
                outcome = compare_chunks(
                    c,
                    rebuilt,
                    generated_functions=recovered.generated_functions,
                    rebuilt_paths=recovered.rebuilt_paths,
                )
                if not outcome.passed:
                    raise ValueError(outcome.message)
                if t.name == ("x86" if version == "2.4" else "x86_64"):
                    report = verify(c, recovered, compiler=DEST / t.name / version / "luac")
                    if report.status != outcome.status:
                        raise ValueError(
                            f"{version} compiler verification disagrees: {report.status} {report.message}"
                        )
                command = [*t.runner, str(DEST / t.name / version / "lua"), "-"]
                # Both texts come exclusively from the fixed programs above.
                # Never pass historical stack dumps to an interpreter.
                original = execute(command, source if c.is_stack else raw)
                if original[1] or original != execute(command, recovered.source.encode()):
                    raise ValueError("runtime result differs")
                runtime += 1
                exact += int(outcome.status == "exact")
                for f in doc["functions"]:
                    covered.update(row["name"] for row in f["instructions"])
                count += 1
            except Exception as exc:
                raise ValueError(f"{version} {t.name} {name} {mode}: {exc}") from exc
    if version.startswith("5.0"):
        missing = {name for name, _ in TABLES["5.0"].entries.values()} - covered
        if missing:
            raise ValueError(f"Lua {version} missing opcodes {sorted(missing)}")
    return {
        "release": version,
        "target": t.name,
        "checks": count,
        "instructions": words,
        "runtime": runtime,
        "exact": exact,
        "structural": runtime - exact,
        "covered": sorted(covered),
        "imports": imports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("-j", "--jobs", type=int, default=5)
    args = parser.parse_args()
    rev = source_hashes()
    # The original 3.2 compiler stopped during a listing. Check the same
    # wire version with both maintenance releases instead.
    selected = [(v, t) for v, t in builds(args.all) if v != "3.2"]
    results = []
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(check, v, t) for v, t in selected]
        for job in jobs:
            try:
                results.append(job.result())
            except ValueError as exc:
                print(exc, flush=True)
                failed += 1
    if failed:
        raise SystemExit(f"{failed} builds failed")
    stats = {
        "checks": sum(r["checks"] for r in results),
        "instructions": sum(r["instructions"] for r in results),
        "runtime": sum(r["runtime"] for r in results),
        "imports": sum(r["imports"] for r in results),
        "exact": sum(r["exact"] for r in results),
        "structural": sum(r["structural"] for r in results),
    }
    print(stats, "builds", len(results))
    save_report(
        ARTIFACTS / "validation" / ("legacy.json" if args.all else "legacy-host.json"),
        dict(stats, results=results, status="passed"),
        rev,
    )


if __name__ == "__main__":
    main()
