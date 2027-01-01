"""Compiler and runtime checks for nil initialization across LuaJIT lexical scopes."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, load, reconstruct

PRODUCERS = [
    Compiler("luajit", release, mode) for release in NATIVE_JIT for mode in ("debug", "strip")
]


@pytest.fixture(params=PRODUCERS, ids=lambda c: c.name)
def compiler(request: pytest.FixtureRequest) -> Compiler:
    cc = request.param
    try:
        cc.provenance()
    except OSError:
        pytest.skip(f"Optional compiler unavailable for {cc.name}")
    return cc


MERGED_DECLARATIONS = """
local t = ...
local outer
do
  local a, b
  b = function() return a, outer end
  local f = function() return 1 end
  a = function() return b, f end
  outer = b
end
t.x = function() return outer end
local u, v
local k = function() return u, v end
t.k = k
return t, k
"""


def test_merged_nil_declarations_with_reused_captures(compiler: Compiler) -> None:
    chunk = compiler.compile(MERGED_DECLARATIONS)
    result = reconstruct(chunk)
    result.require_strict()

    code = listing(chunk)["functions"][0]["instructions"]
    assert [(op["name"], op["operands"]) for op in code[1:6]] == [
        ("KNIL", "1 3"),
        ("FNEW", "3 0"),
        ("FNEW", "4 1"),
        ("FNEW", "2 2"),
        ("MOV", "1 3"),
    ]
    assert code[6]["name"] == "UCLO" and code[6]["operands"].startswith("2 => ")
    assert "\ndo\n  local " in result.source
    report = compare_chunks(chunk, compiler.compile(result.source))
    assert report.status == "exact", (result.source, report.details)


@pytest.mark.parametrize(
    ("source", "checks"),
    [
        pytest.param(
            """
            local t = ...
            do
              local a, b = 1, 2
              t.old = function() return a, b end
              a = nil
              b = nil
              b = function() return a end
              t.x = b
            end
            t.ok = true
            return t
            """,
            """
            local t = run({})
            local a, b = t.old()
            assert(t.ok and a == nil and b == t.x and t.x() == nil)
            """,
            id="clear-open-captures",
        ),
        pytest.param(
            """
            local t = ...
            local outer
            do
              local a, b
              b = function() return a, b end
              t.x = b
            end
            t.y = function() return outer end
            local u, v
            local f = function() return u, v end
            t.f = f
            return t, f
            """,
            """
            local t, f = run({})
            local a, b = t.x()
            local u, v = f()
            assert(a == nil and b == t.x and t.y() == nil and t.f == f)
            assert(u == nil and v == nil)
            """,
            id="closure-captures-its-destination",
        ),
        pytest.param(
            """
            local t = ...
            local outer
            do
              local a, b
              if t.flag then b = function() return a end end
              t.x = function() return a, b end
            end
            t.y = function() return outer end
            return t
            """,
            """
            local yes = run({flag = true})
            local no = run({flag = false})
            local ay, by = yes.x()
            local an, bn = no.x()
            assert(ay == nil and by() == nil and yes.y() == nil)
            assert(an == nil and bn == nil and no.y() == nil)
            """,
            id="nil-alternative-reaches-capture",
        ),
    ],
)
def test_nil_declarations_preserve_capture_identity(
    compiler: Compiler, source: str, checks: str
) -> None:
    data = compiler.dump(source)
    chunk = load(data)
    result = reconstruct(chunk)
    result.require_strict()
    rebuilt = compiler.dump(result.source)
    driver = 'local run = assert(loadstring(io.read("*a")))\n' + checks
    run = [*runtime(compiler)[:-1], "-e", driver]
    execute(run, data)
    execute(run, rebuilt)
