#!/usr/bin/env python3
"""Compare traces of generated source and recovered source using the pinned Luau test VM."""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
from collections import Counter
from collections.abc import Iterator

from build_luau import PINS, PROFILES, TEST_VM, matches
from check_luau import compile_program
from targets import ARTIFACTS
from validate import execute, save_report, source_hashes

from luavibes import load_luau, reconstruct

# Only this local grammar may be passed to the test VM. Examples used for
# external listing checks are intentionally separate and never executed.
PROGRAMS = {
    "counter": """local x=1
local function inc(n) x+=n; return x end
print(inc(2),inc(4),x)""",
    "captures": """local a={}
for i=1,4 do a[i]=function() return i end end
print(a[1](),a[3](),a[4]())""",
    "shadow": """local f,g
do local x=3 f=function() return x end end
do local y=9 g=function()return y end end
print(f(),g())""",
    "cells": """local function make(x)
local function set(y) x=y end
local function get() return x end
return get,set
end
local f,g=make(9); print(f());g(14);print(f())""",
    "inline": """local function f(x) return function(y) return math.abs(x+y) end end
print(f(3)(-11),f(-2)(3))""",
    "numeric_alias": "for i=1,3 do local x=i; print(x) end",
    "inlined_alias": """local function f(x) return x+1 end
for _,v in ipairs({1,2,3}) do print(f(v)) end""",
    "outer_alias": """local a=tonumber("2")
for i=1,3 do local b=a; print(b+i) end""",
    "recursive_slot": """local x
do local function f(n) if n<1 then return 1 end return n*f(n-1) end x=f end
print(x(3))""",
    "recursive_loop": """local a={}
for i=1,3 do
    local function f(n) if n<=0 then return i end return n+f(n-1) end
    a[i]=f
end
print(a[1](2),a[2](2),a[3](2))""",
    "method_vararg": """local function f(...) return ("abcd"):sub(...) end
print(f(2,3))""",
    "method_open": """local function f() return 2,3 end
print(("abcd"):sub(f()))""",
    "method_order": """local function args() print("args");return 2,nil,3,nil end
local v=setmetatable({},{__index=function(t,k)
    print("lookup");return function(self,...) print(select("#",...),...) end
end})
v:go(args())""",
    "recursive": """local function fib(n)
if n<2 then return n end
return fib(n-1)+fib(n-2)
end
print(fib(6))""",
    "varargs": """local function relay(a,...) return a,... end
print(relay(1,nil,3,nil,5))""",
    "returns": """local function f(v) if v then return 1,nil,4 end return 4 end
print(select("#",f(true)), f(false), f(true))""",
    "list": """local function f() return 4,nil,6 end
local t={1,2,3,f()};print(t[1],t[4],t[5],t[6])""",
    "open": """local function pack(...) return {n=select('#',...),...} end
local t=pack(3,nil,5,nil);print(t.n,t[1],t[2],t[3],t[4])""",
    "scatter": """local t={a=3,b=false,c=nil,d="ok"}
t.a+=9
print(t.a,t.b,t.c,t.d)""",
    "swap": """local a,b=3,7
local t={};t[a],a,b=b,b,a;print(t[3],a,b)""",
    "method": """local t={k=7}
function t:sum(a,b) return self.k+a+b end
print(t:sum(3,5), ("abc"):sub(2))""",
    "iteration": """local a=0
for k,v in ipairs({2,3,4}) do a+=k*v end
print(a)""",
    "break": """local s=0
for i=1,12 do if i%2==1 then continue end
if i>7 then break end s+=i end
print(s)""",
    "condition": """local i,n=0,0
while i<7 do
i+=1
if i==4 then continue end
n+=i
end
print(n)""",
    "repeat": """local x=1
repeat local t=x*2;x=t until x>=16
print(x)""",
    "multi_loop": """local total=0
for i=4,1,-1 do for j=1,i do total+=i*j end end
print(total)""",
    "iterator_closure": """local t={}
for i,v in ipairs({1,3,5}) do t[i]=function() return v end end
print(t[1](),t[2](),t[3]())""",
    "short_circuit": """local function t(v) print("arg",v);return v end
print(t(false)and t(2)or t(3),t(1)or t(4))""",
    "state": """local t={x=1}
local function read() t.x=10; return 5 end
print(t.x+read(),t.x)""",
    "library": """local x,y=5,8
print(math.max(x,y),math.abs(-x),math.floor(2.5),string.sub("test",1,2))""",
    "concat": """local t={1,3,5}
print("a"..t[2].."b",#t,not t[4])""",
    "metatable": """local t=setmetatable({x=3},{__index=function(self,k) print(k);return self.x+1 end})
print(t.y,t.x)""",
    "pcall": """local function plus(a,b)return a+b end
local ok,v=pcall(plus,2,4)
print(ok,v)""",
    "byte_strings": r"""print(string.byte("A\000\255",1,3))""",
    "wide": "local t={"
    + ",".join(str(i * 3) for i in range(139))
    + "};print(#t,t[32],t[48],t[128])",
    "empty_branch": "local a=1;if a~=1 then a=22 end; print(a)",
}
MODES = ((0, 0, 0), (1, 2, 0), (2, 0, 0), (2, 2, 1))


def sources(seeds: int) -> Iterator[tuple[str, bytes]]:
    for n, body in PROGRAMS.items():
        yield n, (body + "\n").encode()
    for i in range(seeds):
        a, b, c = i % 9 - 3, (3 * i + 5) % 11 + 1, (i * 13) % 19
        x, y, z = ("nil", "false", "0", "true", "17")[i % 5], ("false", "1", "nil")[i % 3], i - 3
        yield (
            f"logical{i}",
            f"""local function t(x) print("test",x);return x end
local a,b,c=t({x}),t({y}),{z}
print((a and t(b))or t(c), (b or a) and c, not a, a==b)
""".encode(),
        )
        yield (
            f"order{i}",
            f"""local function t(x)print(x);return x end
local a,b,c=t({a}),t({b}),t({c})
print(t(a)+t(b)*c, (a-b)%b,t(c)-a, a<=b and b or a)
""".encode(),
        )
        yield (
            f"loops{i}",
            f"""local t=0
for n={a},{b} do if n=={i % 4} then continue end
t+=n*{c} end
print(t)
""".encode(),
        )
        yield (
            f"closures{i}",
            f"""local function maker(seed)
return function(x) seed=seed+x;return seed end
end
local x,y=maker({a}),maker({b})
print(x({c}),y(2),x(-1),y(3))
""".encode(),
        )
        yield (
            f"table{i}",
            f"""local function t(x)print(x);return x end
local v={{t({a}),x=t({b}),t({c}),[{b + 2}]=t(44)}};v.y=t(v[1]*2)
print(v.x,v.y,v[1],v[2],v[{b + 2}])
""".encode(),
        )
        yield (
            f"results{i}",
            f"""local function all(...) return ... end
local function f(n) if n>0 then return n,nil,n-1 end return {b} end
print(f({a}),all(f({c})))
""".encode(),
        )


def run(
    version: int, source: bytes, opts: tuple[int, int, int], expected: tuple[bytes, bytes]
) -> str:
    # An old dump is processed by Python only. Both inputs to the Luau
    # runtime are text and are compiled by the same reference version.
    dump, _ = compile_program(version, source, opts)
    c = load_luau(dump)
    result = reconstruct(c)
    compile_program(version, result.source.encode(), opts)
    if (
        execute([str(TEST_VM / "runtime"), *map(str, opts)], result.source.encode(), seconds=3)
        != expected
    ):
        raise ValueError("generated trace changed")
    return "pass"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("-j", "--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.seeds < 0 or args.jobs < 1:
        parser.error("invalid seed or job count")
    if not matches("0.751", runtime=True) or not all(matches(k) for k in PINS):
        raise SystemExit("run tools/build_luau.py --test-vm first")
    revision = source_hashes()
    programs = dict(sources(args.seeds))
    # Optimizer levels can change closure sharing. Compare the original
    # and recovered text with identical compiler options in the test VM.
    baseline = {
        (k, mode): execute([str(TEST_VM / "runtime"), *map(str, mode)], s, seconds=3)
        for k, s in programs.items()
        for mode in MODES
    }
    versions = [v for v in PROFILES if v != 100]
    count: Counter[int] = Counter()
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {
            (v, n, m): pool.submit(run, v, programs[n], m, baseline[n, m])
            for v, n, m in itertools.product(versions, programs, MODES)
        }
        for key, job in jobs.items():
            try:
                job.result()
                count[key[0]] += 1
            except Exception as exc:
                errors.append((key, str(exc)[:512]))
                print(key, str(exc).splitlines()[0], flush=True)
    total = sum(count.values())
    print(total, "matched", len(errors), "differences")
    save_report(
        ARTIFACTS / "validation/luau-behavior.json",
        dict(
            checks=total,
            profiles=dict(count),
            expected=len(jobs),
            programs=len(programs),
            seeds=args.seeds,
            errors=errors,
            status="failed" if errors else "passed",
            runtime="0.751",
            runtime_options=MODES,
        ),
        revision,
    )
    if errors or total != len(jobs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
