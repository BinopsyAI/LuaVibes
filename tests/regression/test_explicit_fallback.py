"""Check LuaJIT's separate branch for a truthy fallback literal."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, listing, reconstruct


@pytest.fixture(params=NATIVE_JIT)
def jit(request: pytest.FixtureRequest) -> str:
    name: str = request.param
    try:
        Compiler("luajit", name, "strip").provenance()
    except OSError:
        pytest.skip("Optional LuaJIT compiler")
    return name


@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("fallback,display", [('"fallback"', "fallback"), ("0", "0")])
def test_literal_first_fallback_is_exact(jit: str, mode: str, fallback: str, display: str) -> None:
    compiler = Compiler("luajit", jit, mode)
    chunk = compiler.compile(f"return function(unused, x) return not x and {fallback} or x end")
    result = reconstruct(chunk)
    assert "not " in result.source and " and " in result.source
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
    vm = runtime(compiler)
    harness = (
        f"local f=(function()\n{result.source}\nend)()\n"
        "print(f(nil,nil)); print(f(nil,false)); print(f(nil,0)); print(f(nil,'value'))"
    )
    assert execute(vm, harness.encode()) == (f"{display}\n{display}\n0\nvalue\n".encode(), b"")
    assert result.source_map
    child = listing(chunk)["functions"][1]
    row = next(
        line
        for line in result.source_map["lines"]
        if line["function"] == child["path"] and line["kind"] == "return"
    )
    assert row["start_pc"] == 1
    assert row["pc"] == row["end_pc"] == len(child["instructions"])


@pytest.mark.parametrize("version", ["5.1", "5.4"])
def test_direct_fallback_stays_simple_on_puc(version: str) -> None:
    compiler = Compiler("target", RELEASES[version][0], "strip")
    chunk = compiler.compile('return function(x) return x or "fallback" end')
    result = reconstruct(chunk)
    assert "not " not in result.source and " and " not in result.source
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"


def test_direct_and_effectful_alternatives_keep_their_shape(jit: str) -> None:
    compiler = Compiler("luajit", jit, "strip")
    direct = compiler.compile('return function(x) return x or "fallback" end')
    result = reconstruct(direct)
    assert "not " not in result.source and " and " not in result.source
    assert compare_chunks(direct, compiler.compile(result.source)).status == "exact"

    source = """
local function f(x, fallback) return not x and fallback() or x end
local function fallback() print("called"); return nil end
print(f(true, fallback))
print(f(false, fallback))
print(f(nil, fallback))
"""
    recovered = reconstruct(compiler.compile(source))
    expected = (b"true\ncalled\nfalse\ncalled\nnil\n", b"")
    assert execute(runtime(compiler), recovered.source.encode()) == expected
