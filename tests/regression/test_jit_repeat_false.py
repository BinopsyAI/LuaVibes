"""Recognize the two LuaJIT jumps for a constant false post-test."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct


@pytest.mark.parametrize("release", ["luajit-v2.0", "luajit-v2.1", "luajit-fr1"])
@pytest.mark.parametrize("debug", ["debug", "strip"])
@pytest.mark.parametrize(
    "source",
    [
        "repeat until false",
        "repeat if done() then return end; work() until false",
        "repeat step(); if test() then left() else right() end until false",
        "repeat local t=get(); if not t then break end; put(t) until false",
        "repeat if stop() then break end; run() until false",
    ],
)
def test_recover_post_test_with_literal_false(release, debug, source):
    compiler = Compiler("luajit", release, debug)
    original = compiler.compile(source)
    output = reconstruct(original, strict=True)
    assert "until false" in output.source
    assert compare_chunks(original, compiler.compile(output.source)).status == "exact"
    (row,) = [r for r in output.source_map["lines"] if r["kind"] == "until"]
    assert row["start_pc"] + 1 == row["pc"] == row["end_pc"]
    ops = listing(original)["functions"][0]["instructions"]
    assert [op["name"] for op in ops[row["start_pc"] - 1 : row["end_pc"]]] == ["JMP", "JMP"]


@pytest.mark.parametrize("release", ["luajit-v2.0", "luajit-v2.1", "luajit-fr1"])
@pytest.mark.parametrize(
    "source",
    [
        "while true do if stop() then return end; run() end",
        "while true do if stop() then return end; run() goto again ::again:: end",
        "repeat run() until stop()",
        "repeat run() until true",
        "while active() do if test() then left() else right() end end",
    ],
)
def test_other_loop_terminators_stay_distinct(release, source):
    compiler = Compiler("luajit", release, "strip")
    result = reconstruct(compiler.compile(source), strict=True)
    assert "until false" not in result.source


@pytest.mark.parametrize("release", ["luajit-v2.0", "luajit-v2.1", "luajit-fr1"])
def test_post_test_returns_and_conditional_paths(release):
    compiler = Compiler("luajit", release, "strip")
    original = """return function(step)
        repeat
            local x = step()
            if not x then return 12 end
            if x == 1 then print("one") else print("other") end
        until false
    end"""
    chunk = compiler.compile(original)
    rebuilt = reconstruct(chunk, strict=True)
    assert compare_chunks(chunk, compiler.compile(rebuilt.source)).status == "exact"
    assert "until false" in rebuilt.source
    driver = """
local run=(function() SOURCE end)()
local n=0
local function step()
    n=n+1
    assert(n<=3)
    return n<3 and n
end
assert(run(step)==12 and n==3)
"""
    before = execute(runtime(compiler), driver.replace("SOURCE", original).encode())
    assert before[0].splitlines() == [b"one", b"other"]
    assert execute(runtime(compiler), driver.replace("SOURCE", rebuilt.source).encode()) == before
