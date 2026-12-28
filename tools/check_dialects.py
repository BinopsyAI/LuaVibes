#!/usr/bin/env python3
"""Check LNUM, compact headers, and LuaJIT against source-built compilers."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
from collections.abc import Iterator

from build_dialects import CROSS_JIT, JIT, LNUM, NATIVE_JIT, OUT
from edge_programs import programs
from stress import MODES, program
from targets import ARTIFACTS, digest
from validate import execute, save_report, signature, source_hashes, trusted

from luavibes import decompile, load
from luavibes.chunk.prototype import Prototype
from luavibes.disassembler.operands import operands
from luavibes.jit.opcodes import NAMES, decode, modes, validate
from luavibes.jit.reader import JitPrototype
from luavibes.opcodes import instructions

LNUM_CASES = {
    "decimal_power": b"local x=2.0; print(((x^60)+1)==x^60)",
    "decimal_precision": b"local x=9007199254740992.0; print(x,x+1)",
}
JIT_CASES = {
    "contextual_goto": b"goto=4; print(goto)",
    "byte_global": (
        b"current_environment=31; getfenv=nil; caf\xe9=1; "
        b"local function f() caf\xe9=42; return caf\xe9 end; "
        b"local t={}; setfenv(f,t); print(f(),caf\xe9,current_environment,t['caf\\233'])"
    ),
    "utf8_global": "método=41; print(método + 1)".encode(),
    "reassigned_select": b"select=nil; local function f(x,...) local t={1,x,3,...}; return t[4] end; print(f(2,4))",
    "ffi_literals": b"local a,b,c=300000000000000LL,0x12345678abcdefULL,3i; print(a,b,c)",
    "templates": b'local function f(x,...) return {1,x,3,name="abc",...} end; local t=f(4,5,6); print(t.name,#t,t[2],t[4],t[5])',
    "upstores": b'local x=2; local function f(n) if n==1 then x="a" elseif n==2 then x=true elseif n==3 then x=7 end return x end; print(f(1),f(2),f(3))',
    "open_close": b"local x=1; local function f(...) local function id(...) return x,... end return 5,id(...) end;print(f(1,nil,3))",
}
V21_CASES = {
    "bitwise": b"local function f(x,y) return ~x,x&y,x|y,x~y,x<<y,x>>y,x~>>y end print(f(-1,2))",
    "optional": b"local t={x=5};print(t?.x,t?.missing ?? 2)",
}


def postorder(p: Prototype) -> Iterator[JitPrototype]:
    if not isinstance(p, JitPrototype):
        raise ValueError("expected a LuaJIT prototype")
    for child in p.children:
        yield from postorder(child)
    yield p


def check_tables(kind: str) -> None:
    path = OUT / kind / "lj_bc.h"
    version = "LuaJIT 2.0" if kind == "luajit-v2.0" else "LuaJIT 2.1"
    table = re.findall(r"_\(([A-Z0-9]+),\s*([a-z_]+),\s*([a-z_]+),\s*([a-z_]+),", path.read_text())
    wire = table[: next(i for i, row in enumerate(table) if row[0] == "FUNCF")]
    if [row[0] for row in wire] != NAMES[version]:
        raise ValueError(f"{kind} opcode name mismatch")
    for name, a, b, c in wire:
        if modes(name) != tuple("" if slot == "___" else slot for slot in (a, b, c)):
            raise ValueError(f"{kind} field mode mismatch for {name}")


def check_jit(kind: str, src: bytes) -> int:
    prefix = OUT / kind
    abi = CROSS_JIT.get(kind)
    exe = [*(abi.runner if abi else []), str(prefix / "luajit"), "-joff"]
    loader = 'local f=assert(loadstring(io.read("*a"),"=test"));'
    bc = (
        "package.path="
        + json.dumps(str(prefix / "?.lua"), ensure_ascii=False)
        + ';require("jit.bc").dump(f,io.stdout,true)'
    )
    original = execute([*exe, "-"], src)
    oracle = []
    for line in execute([*exe, "-e", loader + bc], src)[0].decode("latin1").splitlines():
        if not re.match(r"^\d+\s", line):
            continue
        fields = line.split(";")[0].split()
        if fields[1] == "=>":
            del fields[1]
        oracle.append(" ".join(fields))
    if not oracle:
        raise ValueError("empty LuaJIT listing")
    for strip in (False, True):
        compile_cmd = [*exe, "-e", loader + "io.write(string.dump(f," + str(strip).lower() + "))"]
        data = execute(compile_cmd, src)[0]
        chunk = load(data)
        validate(chunk)
        if abi and chunk.header.endian != abi.endian:
            raise ValueError("wrong LuaJIT byte order")
        if not chunk.is_jit or chunk.stripped != strip or chunk.length != len(data):
            raise ValueError("wrong LuaJIT dump layout")
        rows = [
            f"{op.pc + 1:04d} {op.name} {op.operands()}"
            for p in postorder(chunk.main)
            for op in decode(p, chunk.version)
        ]
        if rows != oracle:
            raise ValueError("LuaJIT instruction listing mismatch")
        source = decompile(chunk).encode()
        rebuilt = execute(compile_cmd, source)[0]
        if execute([*exe, "-"], rebuilt) != original:
            raise ValueError("runtime output mismatch")
    return 2


def check_puc(kind: str, src: bytes) -> int:
    compact = kind == "compact54-le"
    base = ARTIFACTS / "x86_64/5.4" if compact else OUT / kind
    compiler = str(base / "luac")
    lua = [str(base / "lua"), "-"]
    original = execute(lua, src)
    for stripped in (False, True):
        cmd = [compiler, *(["-s"] if stripped else []), "-o", "-", "-"]
        binary = execute(cmd, src)[0]
        ref = signature(execute([compiler, "-p", "-l", "-l", "-"], binary)[0])
        # Model the observed compact preamble while retaining an independent
        # unmodified 5.4 compiler for the instruction and behavior oracle.
        data = binary[:15] + b"\x00" + binary[31:] if compact else binary
        chunk = load(data)
        if chunk.header.variant != kind or chunk.length != len(data) or chunk.stripped != stripped:
            raise ValueError("unexpected chunk layout")
        got = "\n".join(
            f"{i.pc + 1} {p.lines[i.pc] if p.lines else 0} {i.name} {operands(i)}".rstrip()
            for _, p in chunk.main.walk()
            for i in instructions(p, chunk.version)
        )
        if got != ref:
            raise ValueError("compiler listing mismatch")
        recovered = decompile(chunk).encode()
        back = execute(cmd, recovered)[0]
        if execute(lua, back) != original:
            raise ValueError("runtime output mismatch")
    return 2


def check(task: tuple[str, str, bytes]) -> tuple[str, str, str | None]:
    target, case, data = task
    try:
        run = check_jit if target in JIT else check_puc
        if run(target, data) != 2:
            raise ValueError("missing debug or stripped comparison")
    except Exception as exc:
        return target, case, f"{type(exc).__name__}: {str(exc)[-200:]}"
    return target, case, None


def main() -> None:
    revision = source_hashes()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=0)
    parser.add_argument(
        "--cross", action="store_true", help="Run the additional four QEMU LuaJIT builds"
    )
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.seeds < 0 or args.jobs < 1:
        parser.error("invalid seeds or jobs")
    cases = trusted()
    tasks: list[tuple[str, str, bytes]] = []
    for name in (*(JIT if args.cross else NATIVE_JIT), *LNUM, "compact54-le"):
        if name != "compact54-le":
            receipt = json.loads((OUT / name / "build.json").read_text())
            for filename, h in receipt["files"].items():
                if digest(OUT / name / filename) != h:
                    raise ValueError("invalid compiler receipt")
        version = "5.4" if name == "compact54-le" else "5.1"
        selected = {key: src for key, (v, src) in cases.items() if v <= version}
        selected.update(programs())
        if name in LNUM:
            selected.update(LNUM_CASES)
        if name in JIT:
            check_tables(name)
            selected.update(JIT_CASES)
            if name != "luajit-v2.0":
                selected.update(V21_CASES)
        for mode in MODES:
            for seed in range(0 if name in CROSS_JIT else args.seeds):
                selected[f"{mode}-{seed}"] = program(seed, mode)
        tasks.extend((name, key, src) for key, src in selected.items())
    errors = []
    counts: dict[str, int] = {}
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for target, case, reason in pool.map(check, tasks):
            if reason is not None:
                print("Failed", target, case, reason, flush=True)
                errors.append([target, case, reason])
            else:
                counts[target] = counts.get(target, 0) + 2
    passed = not errors and bool(tasks) and sum(counts.values()) == 2 * len(tasks)
    result = {
        "status": "passed" if passed else "failed",
        "expected": 2 * len(tasks),
        "checks": sum(counts.values()),
        "by_dialect": counts,
        "seeds": args.seeds,
        "errors": errors,
    }
    report = ARTIFACTS / "validation/dialects.json"
    save_report(report, result, revision)
    print(counts, "failures", len(errors))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
