"""Recover reverse result stores before a later closure captures the same slot."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

PROGRAM = """
return function(x, y, s)
    local a, b = y:get()
    x.a = {}
    TARGET.b = {}
    x.e = {}
    x.f = {}
    x.g = {}
    x.h = {}
    if s == 3 or s == 4 then
        x.a, TARGET.b = x:build()
        x.c = x:finish()
    end
    if s == 8 or s == 9 then
        x.d = y:extra()
    end
    local state = {}
    state.run = function() return state end
    return state, a, b
end
"""

HARNESS = """
local machine=(function()
SOURCE
end)()
local trace = {}
local function log(s) trace[#trace + 1] = s end
local methods = {
    get = function() log("invoke get"); return 5, 6 end,
    build = function() log("invoke build"); return 11, 22 end,
    finish = function() log("invoke finish"); return 33 end,
    extra = function() log("invoke extra"); return 44 end,
}
local function proxy(label)
    return setmetatable({}, {
        __index = function(_, key) log(label .. " read " .. key); return methods[key] end,
        __newindex = function(_, key, value)
            log(label .. " write " .. key .. " " .. (type(value) == "table" and "table" or value))
        end,
    })
end
local x, y = proxy("x"), proxy("y")
for _, selector in ipairs({3, 4, 8, 9, 0}) do
    for _, other in ipairs({x, y}) do
        local state, a, b = machine(x, other, selector)
        assert(state.run() == state and a == 5 and b == 6)
    end
end
print(table.concat(trace, "|"))
"""


@pytest.mark.parametrize(
    ("family", "release"),
    [
        ("luajit", "luajit-fr1"),
        ("luajit", "luajit-2024-01-fr1"),
        ("luajit", "luajit-v2.1"),
        ("puc", "5.1.5"),
        ("puc", "5.4.9"),
    ],
)
@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize("destination", ("x", "y"))
@pytest.mark.parametrize("also_capture_receiver", (False, True))
def test_multistore_before_later_capture(
    family: str, release: str, mode: str, destination: str, also_capture_receiver: bool
) -> None:
    compiler = Compiler(family, release, mode)
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler")

    source = PROGRAM.replace("TARGET", destination)
    if also_capture_receiver:
        source = source.replace("return state end", "return state, x end")
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"

    vm = runtime(compiler)
    expected = execute(vm, HARNESS.replace("SOURCE", source).encode())
    assert b"write b 22|x write a 11|x read finish" in expected[0]
    assert execute(vm, HARNESS.replace("SOURCE", result.source).encode()) == expected


@pytest.mark.parametrize("release", ("luajit-fr1", "luajit-v2.0", "luajit-v2.1"))
@pytest.mark.parametrize("loop", (False, True))
def test_live_receiver_can_change_during_a_call(release: str, loop: bool) -> None:
    compiler = Compiler("luajit", release, "strip")
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler")
    # The second iteration can call a closure that has already captured x.
    source = (
        """
        return function(x, y)
          local original = x
          local function first() return 1, 2 end
          local next_call = first
          for i = 1, 2 do
            x.a, x.b = next_call()
            next_call = function() x = y; return 3, 4 end
          end
          return original.a, original.b, x.a, x.b
        end
    """
        if loop
        else """
        return function(x, y)
          local original = x
          local function change() x = y; return 3, 4 end
          x.a, x.b = change()
          return original.a, original.b, x.a, x.b
        end
    """
    )
    result = reconstruct(compiler.compile(source), strict=True)
    harness = "local f = (function() SOURCE end)(); print(f({}, {}))"
    before = execute(runtime(compiler), harness.replace("SOURCE", source).encode())
    assert execute(runtime(compiler), harness.replace("SOURCE", result.source).encode()) == before
