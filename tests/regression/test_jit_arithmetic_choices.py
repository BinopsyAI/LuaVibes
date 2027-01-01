"""LuaJIT 2.0 lazy arithmetic fallbacks retain evaluation order and frame boundaries."""

import build_dialects
import pytest
from pattern_compilers import Compiler
from validate import execute

from luavibes import load, reconstruct

RECORD = """
local dst = ...
return function(skip, rows)
    for k, v in pairs(rows) do
        local count = tonumber(v.count) or 0
        if count > 0 then
            table.insert(dst, {name = k, time = skip and 0 or clock.now() + count, delta = count})
        end
    end
end
"""

COMPUTED = """
return function(flag, amount)
    return clock.ready(flag) and "" or clock.now() - clock.offset(amount)
end
"""

EXPLICIT = """
return function(skip, count)
    local result
    if skip then
        result = {first}
    else
        result = clock.now() + count
    end
    return result
end
"""

CAPTURED = """
return function(gate, skip, count)
    local result = "before"
    local function cell(value)
        local old = result
        result = value
        return old
    end
    if gate then
        if skip then
            result = 0
        else
            result = clock.now(cell) + count
        end
    else
        result = "outside"
    end
    return result, cell
end
"""


@pytest.fixture(scope="module", params=("luajit-2.0-2024-01-fr1", "luajit-v2.0"))
def compiler(request):
    result = Compiler("luajit", request.param, "strip")
    result.provenance()
    return result


def recover(compiler, source, driver, *, include=(), exclude=()):
    original = compiler.dump(source)
    programs = {source}
    for use_patterns in (True, False):
        result = reconstruct(load(original), strict=True, use_patterns=use_patterns)
        assert all(fragment in result.source for fragment in include), result.source
        assert all(fragment not in result.source for fragment in exclude), result.source
        assert compiler.dump(result.source) == original, result.source
        programs.add(result.source)

    command = [str(build_dialects.OUT / compiler.release / "luajit"), "-joff", "-e", driver]
    for program in programs:
        execute(command, program.encode())


def test_arithmetic_fallback_in_loop_record(compiler):
    recover(
        compiler,
        RECORD,
        """
local factory = assert(loadstring(io.read("*a")))
local dst, events = {}, {}
local count, result
local function mark(event) events[#events + 1] = event end
local function insert(tab, field)
    assert(tab == dst)
    mark("insert")
    table.insert(tab, field)
end
local proxy = setmetatable({}, {
    __index = function(_, key)
        assert(key == "insert")
        mark("table.insert")
        return insert
    end,
})
local token
token = setmetatable({}, {
    __add = function(left, right)
        assert(left == token and right == tonumber(count))
        mark("add")
        proxy.insert = function() error("late table.insert lookup") end
        return result
    end,
})
local clock = setmetatable({}, {
    __index = function(_, key)
        assert(key == "now")
        mark("clock.now")
        return function()
            mark("call")
            return token, "ignored"
        end
    end,
})
setfenv(factory, setmetatable({table = proxy, clock = clock}, {__index = _G}))
local run = factory(dst)
local row = setmetatable({}, {
    __index = function(_, key)
        assert(key == "count")
        mark("count")
        return count
    end,
})
local function check(skip, n, fallback, time, expected)
    dst[1], proxy.insert, events, count, result = nil, nil, {}, n, fallback
    run(skip, {row = row})
    assert(table.concat(events, ",") == expected)
    if tonumber(n) and tonumber(n) > 0 then
        assert(#dst == 1 and dst[1].name == "row" and dst[1].delta == tonumber(n))
        assert(dst[1].time == time)
    else
        assert(#dst == 0)
    end
end
check(0, "2", 9, 0, "count,table.insert,insert")
check("", 3, 9, 0, "count,table.insert,insert")
local fallback = "count,table.insert,clock.now,call,add,insert"
check(false, 5, 9, 9, fallback)
check(nil, 5, false, false, fallback)
check(nil, 5, nil, nil, fallback)
check(false, 0, 9, nil, "count")
check(false, "invalid", 9, nil, "count")
""",
        include=("table.insert(", "time = ((arg1 and 0) or (clock.now() +"),
    )


def test_computed_predicate_and_both_arithmetic_operands(compiler):
    recover(
        compiler,
        COMPUTED,
        """
local run = assert(loadstring(io.read("*a")))()
local events = {}
local function mark(event) events[#events + 1] = event end
local token
token = setmetatable({}, {
    __sub = function(left, right)
        assert(left == token and right == 8)
        mark("sub")
        return false
    end,
})
clock = {
    ready = function(flag) mark("ready"); return flag, true end,
    now = function() mark("now"); return token end,
    offset = function(value) mark("offset"); return value * 2 end,
}
assert(run(0, 4) == "")
assert(table.concat(events, ",") == "ready")
events = {}
assert(run(false, 4) == false)
assert(table.concat(events, ",") == "ready,now,offset,sub")
""",
        include=('and "") or (clock.now() - clock.offset(',),
    )


@pytest.mark.parametrize("first", ("false", "nil", "0"))
def test_explicit_branch_with_an_existing_slot(compiler, first):
    recover(
        compiler,
        EXPLICIT.format(first=first),
        f"""
local run = assert(loadstring(io.read("*a")))()
local calls = 0
clock = {{now = function() calls = calls + 1; return 6 end}}
assert(run(true, 4) == {first} and calls == 0)
assert(run(false, 4) == 10 and calls == 1)
""",
        include=("if arg1 then", "else"),
        exclude=(" or ",),
    )


def test_captured_slot_and_enclosing_exit_stay_explicit(compiler):
    recover(
        compiler,
        CAPTURED,
        """
local run = assert(loadstring(io.read("*a")))()
local calls = 0
local token = setmetatable({}, {
    __add = function(_, value) return value + 8 end,
})
clock = {now = function(cell)
    calls = calls + 1
    assert(cell("changed") == "before")
    assert(cell("still changed") == "changed")
    return token
end}
local value, cell = run(false, false, 4)
assert(value == "outside" and cell("next") == "outside" and calls == 0)
value, cell = run(true, true, 4)
assert(value == 0 and cell("next") == 0 and calls == 0)
value, cell = run(true, false, 4)
assert(value == 12 and cell("next") == 12 and calls == 1)
""",
        include=("if arg1 then", "if arg2 then"),
        exclude=(" or ",),
    )
