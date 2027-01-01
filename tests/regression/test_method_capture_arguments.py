"""Nested Lua 5.1 method calls use scratch slots later bound as upvalues."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

PROGRAM = """
local a, b, c, d, e = ...
local bag = {}
DECLARATIONS
local function one(n) return b, d, c, n end
local function two(n, t) return d, c, n, t end
bag.f = function() return x, one end
bag.g = function(k) return two(k, x) end
return bag
"""

HARNESS = """
local trace = {}
local function log(s) trace[#trace + 1] = s end
local inner, outer
inner = setmetatable({}, {__index = function(self, key)
    assert(self == inner and key == "build")
    log("inner lookup")
    return function(receiver, first, second)
        assert(receiver == inner and first == 1 and second == 2)
        log("inner call")
        return 11, nil, 22, nil
    end
end})
outer = setmetatable({}, {__index = function(self, key)
    assert(self == outer and key == "build")
    log("outer lookup")
    return function(receiver, ...)
        assert(receiver == outer and select("#", ...) == 4)
        local a, b, c, d = ...
        assert(a == 11 and b == nil and c == 22 and d == nil)
        log("outer call")
        return {}, "extra"
    end
end})
local mark = {}
local bag = (function(...)
SOURCE
end)(nil, mark, inner, outer)
local x, one = bag.f()
local b, d, c, n = one(false)
assert(b == mark and d == outer and c == inner and n == false)
local d2, c2, n2, x2 = bag.g(nil)
assert(d2 == outer and c2 == inner and n2 == nil and x2 == x)
print(table.concat(trace, "|"))
"""

CALLBACK = """
local x, replace, invoke = ...
local function swap() x = replace end
local function run() return x:build(invoke:build()) end
return swap, run
"""

CALLBACK_HARNESS = """
local trace = {}
local function log(s) trace[#trace + 1] = s end
local replacement = {build = function() log("replacement"); return false end}
local swap, run
local invoke = setmetatable({}, {__index = function()
    log("inner lookup")
    return function()
        log("inner call")
        swap()
        return nil, 2, nil
    end
end})
local live = setmetatable({}, {__index = function(self)
    log("outer lookup")
    return function(receiver, ...)
        assert(receiver == self and select("#", ...) == 3)
        log("outer call")
        return true, ...
    end
end})
swap, run = (function(...)
SOURCE
end)(live, replacement, invoke)
local a, b, c, d = run()
assert(a == true and b == nil and c == 2 and d == nil)
assert(run() == false)
print(table.concat(trace, "|"))
"""


@pytest.fixture(params=[("puc", "5.1.5"), ("lnum", "lnum32")])
def compiler(request):
    compiler = Compiler(*request.param, "strip")
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler")
    return compiler


@pytest.mark.parametrize(
    "declarations",
    (
        "local x = d:build(c:build(1, 2)); local y = d:build(c:build(1, 2))",
        "local x, y = d:build(c:build(1, 2)), d:build(c:build(1, 2))",
        "local x, y; x = d:build(c:build(1, 2)); y = d:build(c:build(1, 2))",
    ),
)
def test_recovery(compiler, declarations):
    source = PROGRAM.replace("DECLARATIONS", declarations)
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    vm = runtime(compiler)
    before = execute(vm, HARNESS.replace("SOURCE", source).encode())
    assert before[0].strip() == b"|".join(
        [b"outer lookup", b"inner lookup", b"inner call", b"outer call"] * 2
    )
    assert execute(vm, HARNESS.replace("SOURCE", result.source).encode()) == before


def test_existing_capture_can_change_during_open_tail(compiler):
    result = reconstruct(compiler.compile(CALLBACK), strict=True)
    vm = runtime(compiler)
    before = execute(vm, CALLBACK_HARNESS.replace("SOURCE", CALLBACK).encode())
    assert before[0].strip() == (
        b"outer lookup|inner lookup|inner call|outer call|inner lookup|inner call|replacement"
    )
    assert execute(vm, CALLBACK_HARNESS.replace("SOURCE", result.source).encode()) == before
