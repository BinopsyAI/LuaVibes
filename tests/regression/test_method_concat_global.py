"""Recover a Lua 5.1 method frame split by logical CONCAT operands."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

PREFIX = """
local flag = getflag()
local value = getvalue()
"""
FIRST = """
item = receiver:build("first", early("first"), "fixed",
    "one" .. (flag and branch("up") or branch("down"))
          .. (value and ("pre" .. value) or ""))
"""
SECOND = """
item = receiver:build("second", early("second"), "fixed",
    "two" .. (flag and branch("up") or branch("down"))
          .. (value and ("pre" .. value) or ""))
"""
HARNESS = """
local run = function()
SOURCE
end

local scenario, current
local values = {false, "word", {}}
local function log(...) print(...) end
setmetatable(values[3], {__concat = function(left, right)
    log("concat", left, right == values[3])
    return "object"
end})
function getflag() return scenario ~= 1 end
function getvalue() return values[scenario] end
function branch(label)
    log("branch", label)
    if scenario == 3 and label == "up" then return false end
    return label, "ignored"
end
local next_actor
function early(label)
    log("early", label)
    receiver = next_actor
    return label .. "-arg", "ignored"
end
local function actor(label)
    local object = {}
    return setmetatable(object, {__index = function(self, key)
        assert(self == object and key == "build")
        current = label
        log("lookup", label)
        return function(bound, first, argument, fixed, final, ...)
            assert(bound == object and current == label and select("#", ...) == 0)
            assert(argument == first .. "-arg" and fixed == "fixed")
            log("call", label, first, final)
            return label .. first, "ignored"
        end
    end})
end

for i = 1, #values do
    scenario = i
    receiver, next_actor = actor("before"), actor("after")
    local read = run()
    print("global", item)
    if read then print("saved", read()) end
end
"""


@pytest.fixture(
    params=[
        ("puc", "5.1.5", "strip"),
        ("puc", "5.1.5", "debug"),
        ("lnum", "lnum32", "strip"),
        ("lnum", "lnum32", "debug"),
    ]
)
def compiler(request):
    result = Compiler(*request.param)
    try:
        result.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler")
    return result


def check_run(compiler, source, given, calls):
    vm = runtime(compiler)
    expected = execute(vm, HARNESS.replace("SOURCE", source).encode())
    assert expected[0].count(b"lookup\tbefore") == 3
    assert expected[0].count(b"branch\tdown") == 2 * calls
    assert b"concat\tpre\ttrue" in expected[0]
    assert execute(vm, HARNESS.replace("SOURCE", given).encode()) == expected
    return expected[0]


def test_private_concat_argument(compiler):
    source = PREFIX + FIRST + SECOND
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True).source
    assert "item = receiver:build(" in rebuilt
    assert compare_chunks(original, compiler.compile(rebuilt)).status == "exact"
    stdout = check_run(compiler, source, rebuilt, 2)
    assert stdout.count(b"lookup\tafter") == 3
    assert stdout.count(b"global\taftersecond") == 3


def test_captured_concat_result_binding(compiler):
    source = (
        PREFIX
        + FIRST.replace("item =", "local saved =", 1)
        + """
item = saved
return function() return saved end
"""
    )
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True).source
    assert compare_chunks(original, compiler.compile(rebuilt)).status == "exact"
    stdout = check_run(compiler, source, rebuilt, 1)
    assert stdout.count(b"saved\tbeforefirst") == 3
