#!/usr/bin/env python3
"""Compile reviewed text with upstream Luau and check listings without a VM."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from build_luau import DEST, PINS, PROFILES, matches
from targets import ARTIFACTS, ROOT
from validate import save_report, source_hashes

from luavibes import (
    ReconstructionError,
    assemble,
    assembly,
    disassemble,
    listing,
    load_luau,
    reconstruct,
    verify,
)
from luavibes.luau import LuauChunk

EXAMPLES = {
    "globals": b'local a,b=...; result=a or b;other=b and a;return a and 1,b or "none"',
    "equals": b'local x=...; if x=="hello" then return 1 elseif x==false then return 2 elseif x~=true then return 3 end',
    "order": b"local x,y=...; if x<=y then return x else return y end",
    "call_n": b"local function inc(n) return n+3 end; local function f(x) return inc(x) end;return f(...)",
    "closure": b"local function f(x) return x+1 end\nprint(f(5))\n",
    "capture": b"local x=5\nlocal function f(y,...) x=x+y return x,... end\nreturn f(1,2,3)",
    "table": b'local a={x=true,y=false,z="hi",w=1};local b={1,2,3}; for k,v in pairs(b) do a[k]=v end return a',
    "numeric": b'local s=0\nfor i=1,10 do s=s+i end\nprint(string.sub("abcd",2),s)',
    "tests": b'local function f(x) if x==42 then return "ok" elseif x==nil then return math.max(1,x) else return x and 42 or 0 end end\nreturn f',
    "nested": b"local function f(x) return function(y) return math.abs(x+y) end end;return f(3)",
    "typed": b'local a: number = 1.5\nlocal s="ok"\nlocal v=vector.create(1,2,3)\nreturn v,a,s',
    "method": b'local function f(x) return x:sub(1,2) end; local a,b = f("test"), 42\nreturn a .. b',
    "binary": b'local z="a\\000b\\255" return z, z .. z, "\\n", -123, true, nil, false',
    "varargs": b"local function f(x,...) return {x,...} end return f(...)",
    "iterator": b"local s=0;for i,v in ipairs({...}) do if i==3 then break end s+=v end;return s",
    "repeat": b"local i=0; repeat i=i+1 if i<2 then continue end print(i) until i>=5 return i",
    "while": b"local x=...;while x and x.a do x=x.a end;return x",
    "logic": b"local a,b,c=...; return (a<0 and b or c), a==b, not b, a==nil,a~=c, a>2, c<=a",
    "calls": b"local a,b,c=...;return math.max(a,b),math.abs(a),math.min(a,5),string.sub(c,a,b)",
    "shared": b"local function make(a) local function get() return a end local function set(x) a=x end return get,set end return make",
    "lines": b"local a=1\n" + b"\n" * 309 + b"local b=...\nreturn a+b\n",
    "many": ("return {" + ",".join(f'"k{j}"' for j in range(289)) + "}").encode(),
    "indices": b"local a,k,v=...;a[k]=v;a[42]=v;a.test=v;return a[k], a[42], a.test, #a",
    "operators": b"local a,b=...;return a+b,a-b,a*b,a/b,a%b,a^b,a+1,a-2,a*3,a/4,a%5,a^6, 7-a,8/a",
    "return": b"return",
    "pcall": b"local f,x=...;return pcall(f,x)",
}

OPTIONS = [(0, 0, 0), (1, 2, 0), (2, 0, 0), (1, 1, 2), (2, 2, 1)]


def compile_program(
    revision: int, source: bytes, options: tuple[int, int, int], *, feedback: bool = False
) -> tuple[bytes, bytes]:
    tag, flag = PROFILES[revision]
    names = [flag] if flag else []
    if feedback:
        names.append("LuauEmitCallFeedback")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            "prlimit",
            "--cpu=8",
            "--as=1073741824",
            "--core=0",
            "--fsize=33554432",
            "--",
            str(DEST / tag / "compile"),
            *map(str, options),
            *names,
        ]
        res = subprocess.run(cmd, input=source, capture_output=True, cwd=tmp, timeout=10)
    if res.returncode or res.stdout[:1] != bytes([revision]):
        raise ValueError(f"Luau {tag} failed for {revision}: {res.stderr[:160]!r}")
    return res.stdout, res.stderr


HEAD = re.compile(rb"^Function (\d+) ")
ROW = re.compile(rb"^(\d+):\s+(?:L(\d+):\s+)?([A-Z][A-Z_0-9]*)\b(.*)")


def compare(doc: dict[str, Any], raw: bytes, expected: bytes) -> dict[str, int]:
    reference: dict[int, list[tuple[int, bytes | None, str, bytes]]] = {}
    fn = -1
    for s in expected.splitlines():
        if match := HEAD.match(s):
            fn = int(match[1])
            reference[fn] = []
        if row := ROW.match(s):
            reference[fn].append((int(row[1]), row[2], row[3].decode(), row[4]))
    total = dict(instructions=0, words=0, targets=0, lines=0, operands=0)
    if set(reference) != {f["id"] for f in doc["functions"]}:
        raise ValueError(f"wrong prototype IDs in {list(reference)}")
    for f in doc["functions"]:
        ref = reference[f["id"]]
        actual = []
        for row in f["instructions"]:
            offset = row["offset"]
            if int.from_bytes(raw[offset : offset + 4], "little") != row["word"]:
                raise ValueError("incorrect instruction data")
            total["words"] += 1
            if row["name"] not in ("PREPVARARGS", "AUX"):
                actual.append(row)
        names = [r["name"] for r in actual]
        visible = [e[2] for e in ref]
        if names != visible:
            raise ValueError(f"{f['id']} mnemonic differences: {names[:17]} vs {visible[:17]}")
        labels = {
            entry[1]: row["pc"]
            for row, entry in zip(actual, ref, strict=True)
            if entry[1] is not None
        }
        for r, (line, _, name, args) in zip(actual, ref, strict=True):
            printed = args.partition(b"[")[0].strip()
            if register := re.match(rb"R(\d+)\b", printed):
                if int(register[1]) != r["a"]:
                    raise ValueError(f"{name} register A differs")
                total["operands"] += 1
            for constant in re.findall(rb"\bK(\d+)\b", printed):
                if int(constant) not in r["constants"]:
                    raise ValueError(f"{name} constant K{constant!r} not in {r['constants']}")
                total["operands"] += 1
            if name in ("CALL", "CALLFB", "RETURN", "GETVARARGS"):
                arity = list(map(int, printed.split()[1:]))
                expected_counts = [r["b"] - 1]
                if name in ("CALL", "CALLFB"):
                    expected_counts.append(r["c"] - 1)
                if arity != expected_counts:
                    raise ValueError(f"{name} arity {expected_counts} vs {arity}")
                total["operands"] += len(arity)
            if name in ("LOADN", "DUPTABLE", "GETIMPORT", "NEWCLOSURE"):
                number = int(printed.split()[1].lstrip(b"PK"))
                if number != r["d"]:
                    raise ValueError(f"{name} operand D {r['d']} vs {number}")
                total["operands"] += 1
            if r["line"] is not None:
                if r["line"] != line:
                    raise ValueError(f"{name} line {r['line']} vs {line}")
                total["lines"] += 1
            if r["target"] is not None and not name.startswith("FAST"):
                dest = re.search(rb"\bL(\d+)\b", args)
                if dest:
                    if labels.get(dest[1]) != r["target"]:
                        raise ValueError(
                            f"{name} at {r['pc']} to {r['target']} vs {labels.get(dest[1])}"
                        )
                    total["targets"] += 1
            total["instructions"] += 1
    return total


def examples(revision: int) -> dict[str, bytes]:
    data = EXAMPLES.copy()
    if revision >= 4:
        data["divide"] = b"local a,b=...;return a//b,a//3"
    if revision == 8:
        data["integers"] = b"return -1234567890i, 2i, 9223372036854775807i"
    if revision in (10, 100):
        data["class"] = (
            b"class Meter\n public value\n function read(self) return self.value end\nend\nreturn Meter{value=7}\n"
        )
    return data


def check(revision: int) -> dict[str, Any]:
    results: dict[str, Any] = dict(
        revision=revision,
        release=PROFILES[revision][0],
        checks=0,
        words=0,
        instructions=0,
        targets=0,
        lines=0,
        operands=0,
        exact=0,
        structural=0,
        inspection_only=0,
    )
    seen: set[str] = set()
    for name, source in examples(revision).items():
        for options in OPTIONS:
            for feedback in [False, True] if revision in (12, 13) else [False]:
                try:
                    raw, expected = compile_program(revision, source, options, feedback=feedback)
                    if assemble(assembly(raw, version="luau")) != raw:
                        raise ValueError("Luau byte round trip differs")
                    chunk = load_luau(raw)
                    if (
                        not isinstance(chunk, LuauChunk)
                        or chunk.revision != revision
                        or chunk.length != len(raw)
                    ):
                        raise ValueError("wrong bytecode version or length")
                    doc = listing(chunk)
                    stats = compare(doc, raw, expected)
                    for k, v in stats.items():
                        results[k] += v
                    seen.update(row["name"] for f in doc["functions"] for row in f["instructions"])
                    if not disassemble(chunk) or json.loads(
                        disassemble(chunk, as_json=True)
                    ) != json.loads(json.dumps(doc)):
                        raise ValueError("inconsistent listing")
                    if revision == 100 or name == "class":
                        try:
                            reconstruct(chunk)
                        except ReconstructionError:
                            results["inspection_only"] += 1
                        else:
                            raise ValueError("unexpected class reconstruction")
                    else:
                        result = reconstruct(chunk, annotate=True)
                        if result.source_map is None:
                            raise ValueError("no source map")
                        originals = dict(chunk.main.walk())
                        for record in result.source_map["lines"]:
                            at = record["pc"]
                            if at is not None:
                                func = originals[record["function"]]
                                if (
                                    not 1 <= at <= len(func.code)
                                    or record["offset"] != func.code_offset + (at - 1) * 4
                                ):
                                    raise ValueError("invalid native source map")
                        outcome = verify(
                            chunk, result, compiler=DEST / PROFILES[revision][0] / "compile"
                        )
                        if not outcome.passed:
                            raise ValueError(outcome.message)
                        results[outcome.status] += 1
                    results["checks"] += 1
                except Exception as exc:
                    raise ValueError(
                        f"revision {revision} {name} {options} {feedback}: {exc}"
                    ) from exc
    results["names"] = sorted(seen)
    return results


def corpus(dest: Path) -> None:
    samples = [
        "tests",
        "table",
        "capture",
        "divide",
        "typed",
        "numeric",
        "table",
        "operators",
        "method",
        "nested",
        "calls",
        "closure",
        "lines",
        "shared",
        "class",
    ]
    dest.mkdir(exist_ok=True, parents=True)
    manifest = {}
    for v, s in zip(PROFILES, samples, strict=True):
        data, listing_text = compile_program(v, examples(v)[s], (1, 2, 0))
        doc = listing(load_luau(data))
        stats = compare(doc, data, listing_text)
        p = dest / f"v{v:02}-{s}.luac"
        p.write_bytes(data)
        manifest[p.name] = dict(
            stats, revision=v, source=s, sha256=hashlib.sha256(data).hexdigest()
        )
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-corpus", action="store_true")
    parser.add_argument("-j", "--jobs", type=int, default=5)
    args = parser.parse_args()
    if not all(matches(tag) for tag in PINS):
        raise SystemExit("run tools/build_luau.py first")
    if args.make_corpus:
        corpus(ROOT / "tests/fixtures/luau")
    hashes = source_hashes()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(check, n) for n in PROFILES]
        for job in jobs:
            try:
                results.append(job.result())
            except ValueError as exc:
                print(exc)
    if len(results) != len(PROFILES):
        raise SystemExit("Luau checks failed")
    total = {
        k: sum(x[k] for x in results)
        for k in (
            "checks",
            "words",
            "instructions",
            "targets",
            "lines",
            "operands",
            "exact",
            "structural",
            "inspection_only",
        )
    }
    save_report(
        ARTIFACTS / "validation/luau.json", dict(total, results=results, status="passed"), hashes
    )
    print(total)


if __name__ == "__main__":
    main()
