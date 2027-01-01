"""LuaJIT comparison jumps can prove that an upvalue update released its RHS slot."""

import re

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(params=["luajit-2.0-2024-01-fr1", "luajit-v2.0", "luajit-v2.1", "luajit-fr1"])
def release(request):
    return request.param


@pytest.fixture(params=["strip", "debug"])
def compiler(request, release):
    writer = Compiler("luajit", release, request.param)
    writer.provenance()
    return writer


def check(compiler, source, driver):
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True, use_patterns=False)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    if compiler.mode == "strip":
        assert compiler.dump(source) == compiler.dump(rebuilt.source), rebuilt.source
    for body in (source, rebuilt.source):
        program = f"local function make(...)\n{body}\nend\n{driver}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
    return rebuilt.source


def test_arithmetic_update_releases_slot_before_string_comparison(compiler):
    source = """local lib, row, i = ...
return function()
    local value = lib.take(row, i, i + SIZE - 1)
    i = i + SIZE
    if value ~= 'stop' then return value else return nil end
end"""
    driver = """
SIZE = 3
local row = {token = true}
local calls = 0
local run = make({take = function(t, i, j)
    calls = calls + 1
    assert(t == row and i == 2 + (calls - 1) * SIZE and j == i + SIZE - 1)
    if calls == 1 then return 'packet' else return 'stop' end
end}, row, 2)
assert(run() == 'packet')
assert(run() == nil and calls == 2)
"""
    assert re.search(r"(?m)^  (\w+) = \1 \+ SIZE$", check(compiler, source, driver))


@pytest.mark.parametrize(
    "test",
    ["value ~= 'stop'", "value ~= 12", "value ~= nil", "value ~= other", "value < other"],
)
def test_update_before_comparison_of_lower_registers(compiler, test):
    source = f"""local i = ...
return function(value, other)
    i = i + SIZE
    if {test} then return value else return nil end
end, function() return i end"""
    driver = """
SIZE = 3
local run, read = make(2)
assert(run(4, 9) == 4 and read() == 5)
"""
    assert re.search(r"(?m)^  (\w+) = \1 \+ SIZE$", check(compiler, source, driver))


def test_effectful_arithmetic_keeps_captured_reassignment_order(compiler):
    source = """local lib, i = ...
return function()
    local value = lib.take()
    i = i + SIZE
    if value ~= 'stop' then return value else return nil end
end, function() return i end, function(value) i = value end"""
    driver = """
local events, read, write = {}, nil, nil
local operand, step, result = {}, {}, {}
local function take()
    events[#events + 1] = 'take'
    assert(read() == 'initial')
    write(operand)
    return 'packet'
end
local run
run, read, write = make({take = take}, 'initial')
setmetatable(operand, {__add = function(left, right)
    events[#events + 1] = 'add'
    assert(left == operand and right == step and read() == 'indexed')
    write('during addition')
    return result
end})
setfenv(run, setmetatable({}, {__index = function(_, name)
    events[#events + 1] = name
    assert(name == 'SIZE' and read() == operand)
    write('indexed')
    return step
end}))
assert(run() == 'packet' and read() == result)
assert(table.concat(events, ',') == 'take,SIZE,add')
"""
    assert re.search(r"(?m)^  (\w+) = \1 \+ SIZE$", check(compiler, source, driver))


@pytest.mark.parametrize(
    "predicate,value,answer",
    [
        pytest.param("value ~= 'stop'", "value", "4", id="reserved-slot"),
        pytest.param("saved ~= value", "value", "4", id="comparison-read"),
        pytest.param("value ~= 'stop'", "saved", "5", id="later-read"),
        pytest.param(
            "value ~= 'stop'",
            "function() saved = saved + 1; return saved end",
            "function_value",
            id="captured-and-reassigned",
        ),
    ],
)
def test_comparison_preserves_genuine_saved_result(compiler, predicate, value, answer):
    source = f"""local i = ...
return function(value)
    local saved = i + SIZE
    i = saved
    if {predicate} then return {value} else return nil end
end, function() return i end"""
    check_result = (
        "assert(got() == 6 and got() == 7 and read() == 5)"
        if answer == "function_value"
        else f"assert(got == {answer} and read() == 5)"
    )
    driver = f"""
SIZE = 3
local run, read = make(2)
local got = run(4)
{check_result}
"""
    rebuilt = check(compiler, source, driver)
    assert re.search(r"(?m)^  local (\w+) = \w+ \+ SIZE\n  \w+ = \1$", rebuilt)
