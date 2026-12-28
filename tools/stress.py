#!/usr/bin/env python3
"""Deterministic native differential tests from a bounded grammar of Lua programs."""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import random

from targets import ARTIFACTS, RELEASES
from validate import execute, save_report, source_hashes

from luavibes import decompile, load

MODES = ("bool", "if", "table", "loop", "captures", "returns")


def program(seed: int, mode: str) -> bytes:
    r = random.Random(seed)

    def cond(depth: int = 0) -> str:
        if depth >= 4 or r.random() < 0.35:
            return r.choice(
                [
                    "a",
                    "b",
                    "c",
                    "d",
                    "true",
                    "false",
                    "nil",
                    "42",
                    "0",
                    "step(a)",
                    "step(b)",
                    "step(c)",
                    "step(d)",
                    "a==b",
                    "a~=c",
                    "a == nil",
                    "b == false",
                    "not c",
                    "(a and b)",
                    "(b or 5)",
                    "(b and c or d)",
                ]
            )
        if r.random() < 0.12:
            return "(not (" + cond(depth + 1) + "))"
        return "(" + cond(depth + 1) + r.choice([" and ", " or "]) + cond(depth + 1) + ")"

    def block(depth: int = 0) -> str:
        def atom() -> str:
            if depth >= 3 or r.random() < 0.52:
                return r.choice(
                    [
                        "a=b",
                        'out[#out+1]="x"',
                        "c=d",
                        "b=a",
                        "c=not c",
                        "step(c)",
                        'out[#out+1]="i"',
                        'out[#out+1]="o"',
                        "do return 5 end",
                        "do return a,b end",
                    ]
                )
            return (
                "if "
                + cond()
                + " then\n"
                + block(depth + 1)
                + "\n"
                + ("else\n" + block(depth + 1) if r.random() < 0.7 else "")
                + "\nend"
            )

        return "\n".join(atom() for _ in range(r.randint(1, 3)))

    if mode == "bool":
        body = "return " + ",\n".join(cond() for _ in range(6))
    elif mode == "if":
        body = block() + "\nreturn a,b,c,d"
    elif mode == "table":
        body = (
            "local t={"
            + ",".join((f"x{i}=" if i % 2 else "") + cond() for i in range(6))
            + "}\nreturn t[1],t.x1,t[2],t.x3,t[3],t.x5"
        )
    elif mode == "captures":
        body = f"""
local saved = {{}}
for i = 1, 3 do
  local x, y = {cond(2)}, {cond(2)}
  saved[i] = function(write)
    if write then x = {cond(2)} else y = {cond(2)} end
    return i, x, y
  end
  if {cond(2)} then x = not y else y = x end
end
for i = 3, 1, -1 do
  print(saved[i]({cond(2)}))
  print(saved[i](false))
end
return saved[1](true)
"""
    elif mode == "returns":
        body = f"""
local function emit(x,y,...)
  step(x)
  return x,nil,y,...
end
local function count(...)
  step(select("#",...))
  return ...
end
local p,q,r,s = count({cond(2)}, emit({cond(2)}, {cond(2)}, {cond(2)}))
local t = {{{cond(2)}, tag={cond(2)}, {cond(2)}, count(emit(p,q,r,s))}}
return p,q,r,s,t[1],t.tag,t[2],t[3],t[4],t[5],t[6],t[7],count(emit({cond(2)}, {cond(2)},s,nil))
"""
    elif mode == "loop":

        def action() -> str:
            return r.choice(
                [
                    "do break end",
                    "c=not c",
                    "step(i)",
                    "a = not a",
                    "b = c",
                    "c = d",
                    "step(a)",
                    "d=not d",
                    "if i==2 then break end",
                    "if i~=1 then step(3) else break end",
                ]
            )

        inner = "\n".join(
            "if " + cond() + " then " + action() + " else " + action() + " end" for _ in range(2)
        )
        body = (
            r.choice(
                [
                    "for i=1,4 do\n" + inner + "\nend",
                    "local i=0\nrepeat\ni=i+1\n" + inner + "\nuntil i>=4 or " + cond(),
                    "local i=0\nwhile i<4 and " + cond() + " do\ni=i+1\n" + inner + "\nend",
                ]
            )
            + "\nreturn a,b,c,d"
        )
    else:
        raise ValueError(f"unknown grammar {mode}")
    return (
        """local out={}
local function step(v) out[#out+1]=tostring(v) return v end
local function f(a,b,c,d)
"""
        + body
        + """
end
for _,a in ipairs({false,true,0}) do
 for _,b in ipairs({true,false,"k"}) do
  print(f(a,b,nil,4))
  print(f(a,b,true,false))
  print(f(a,b,false,true))
 end
end
print(table.concat(out, ","))
"""
    ).encode()


def check(case: tuple[int, str, str]) -> int:
    seed, mode, version = case
    source = program(seed, mode)
    base = ARTIFACTS / "x86_64" / version
    lua = [str(base / "lua"), "-"]
    desc = f"{mode} seed={seed} Lua {version}"

    def compile_lua(source: bytes, strip: bool = False) -> bytes:
        cmd = [str(base / "luac"), *(["-s"] if strip else []), "-o", "-", "-"]
        return execute(cmd, source, seconds=5, diagnostic=desc)[0]

    expected = execute(lua, source, seconds=3, diagnostic=desc)
    for stripped in (False, True):
        chunk = load(compile_lua(source, stripped))
        recovered = decompile(chunk)
        result = execute(lua, compile_lua(recovered.encode()), seconds=3, diagnostic=desc)
        if result != expected:
            raise RuntimeError(
                f"{desc} stripped={stripped}\n{source.decode()}\n{recovered}\n"
                f"{str(result)[:300]} vs {str(expected)[:300]}"
            )
    return 2


def main() -> None:
    revision = source_hashes()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default=120, type=int)
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--jobs", default=4, type=int)
    args = parser.parse_args()
    if args.seeds < 1 or args.jobs < 1:
        parser.error("seeds and jobs must be positive")
    cases = itertools.product(range(args.start, args.start + args.seeds), MODES, RELEASES)
    failures = []
    total = 0

    def run(case: tuple[int, str, str]) -> str | None:
        try:
            if check(case) != 2:
                raise ValueError("missing debug or stripped comparison")
        except Exception as exc:
            return f"{type(exc).__name__}: {str(exc)[:4096]}"
        return None

    tests = list(cases)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for case, reason in zip(tests, pool.map(run, tests), strict=True):
            if reason is not None:
                print("Failure", case, reason.splitlines()[0], flush=True)
                failures.append(dict(case=case, error=reason))
            else:
                total += 2
    output = ARTIFACTS / "validation/stress.json"
    passed = not failures and bool(tests) and total == 2 * len(tests)
    report = {
        "status": "passed" if passed else "failed",
        "expected": 2 * len(tests),
        "failures": failures,
        "start": args.start,
        "seeds": args.seeds,
        "modes": MODES,
        "cases": total,
    }
    save_report(output, report, revision)
    print(f"{total} generated runtime comparisons passed")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
