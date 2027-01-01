"""Assignment recovery when the RHS reads its upvalue destination."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

PROGRAM = """
local merge = ...
return function(k)
    local r = {"x"}
    emit = function(v)
        if type(v) ~= "table" then v = {v} end
        UPDATE
    end
    ACCESSORS
    return r
end
"""

HARNESS = """
local reads, writes
local first, second = {}, {}
local original
local seen = {}
local function merge(before, values)
    seen[#seen + 1] = before[1] .. ":" .. tostring(values[1])
    assert(reads() == before)
    writes(first)
    assert(reads() == first)
    return second
end
local make = (function(...)
SOURCE
end)(merge)
original = make(nil)
reads, writes = read_r, write_r
emit(123)
assert(original[1] == "x" and reads() == second)
second[1] = "changed"
emit({"table"})
assert(reads() == second)
assert(table.concat(seen, "|") == "x:123|changed:table")
"""

ACCESSORS = """
read_r = function() return r end
write_r = function(value) r = value end
"""


@pytest.fixture(params=("debug", "strip"))
def compiler(request):
    compiler = Compiler("lnum", "lnum32", request.param)
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler unavailable")
    return compiler


@pytest.mark.parametrize(
    "update",
    (
        "r = merge(r, v)",
        "local saved = merge(r, v); r = saved",
        "local saved = merge(r, v); r = saved; return saved",
        "local remember = function() return r end; "
        "local saved = merge(r, v); r = saved; return remember",
    ),
)
def test_capture_order(compiler, update):
    source = PROGRAM.replace("UPDATE", update).replace("ACCESSORS", "")
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    diff = compare_chunks(original, compiler.compile(result.source))
    assert diff.status == "exact", (result.source, diff.details)


def test_mutation_order(compiler):
    source = PROGRAM.replace("UPDATE", "r = merge(r, v)").replace("ACCESSORS", ACCESSORS)
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    diff = compare_chunks(original, compiler.compile(result.source))
    assert diff.status == "exact", (result.source, diff.details)
    vm = runtime(compiler)
    assert execute(vm, HARNESS.replace("SOURCE", source).encode()) == (b"", b"")
    assert execute(vm, HARNESS.replace("SOURCE", result.source).encode()) == (b"", b"")
