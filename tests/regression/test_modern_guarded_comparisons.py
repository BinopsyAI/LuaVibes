"""Check guarded call arguments in PUC Lua 5.4 and 5.5 comparisons."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

CHAIN = """
local check, keys = ...
return function(a, b)
    if norm(a and a.name) == norm(b and b.name)
        and norm(a and a.data) == norm(b and b.data)
        and check(a, keys[1]) == check(b, keys[1])
        and check(a, keys[2]) == check(b, keys[2]) then
        return true
    else
        return false
    end
end
"""

CHAIN_CHECKS = """
local events = {}
local function record(event)
    events[#events + 1] = event
end
local set = {__eq = function(a, b)
    record("eq " .. a.value .. " " .. b.value)
    return a.value == b.value
end}
local function normalizer(id)
    return function(value)
        record(id .. " " .. tostring(value))
        return setmetatable({value = tostring(value)}, set)
    end
end
local first, second = normalizer("first"), normalizer("second")
local active = first
local env = setmetatable({}, {__index = function(_, key)
    assert(key == "norm")
    record("lookup")
    return active
end})
local function row(id, name, data)
    return setmetatable({id = id}, {__index = function(_, key)
        record(id .. "." .. key)
        if key == "name" then
            active = second
            return name
        end
        assert(key == "data")
        return data
    end})
end
local function check(object, key)
    record("check " .. object.id .. " " .. key)
    return key
end
local keys = setmetatable({}, {__index = function(_, index)
    record("key " .. index)
    return index
end})
local run = make(env, check, keys)
assert(not run(false, row("b", "right", "unused")))
assert(table.concat(events, ",") ==
    "lookup,first false,lookup,b.name,first right,eq false right")

events, active = {}, first
assert(run(row("a", "same", "D"), row("b", "same", "D")))
assert(table.concat(events, ",") ==
    "lookup,a.name,first same,lookup,b.name,second same,eq same same," ..
    "lookup,a.data,second D,lookup,b.data,second D,eq D D," ..
    "key 1,check a 1,key 1,check b 1,key 2,check a 2,key 2,check b 2")

events, active = {}, first
assert(not run(row("a", "same", "X"), row("b", "same", "Y")))
assert(table.concat(events, ",") ==
    "lookup,a.name,first same,lookup,b.name,second same,eq same same," ..
    "lookup,a.data,second X,lookup,b.data,second Y,eq X Y")
"""

TWO_ARGUMENTS = """
local norm, fallback = ...
return function(a, b)
    return norm(9, a and a.name, b or fallback())
        ~= norm(9, b and b.name, a or fallback())
end
"""

TWO_ARGUMENT_CHECKS = """
local events = {}
local function fallback()
    events[#events + 1] = "fallback"
    return "default", "discarded"
end
local function norm(...)
    assert(select("#", ...) == 3)
    local literal, value, guard = ...
    assert(literal == 9)
    events[#events + 1] = tostring(value)
    events[#events + 1] = tostring(guard)
    return value
end
local a = setmetatable({}, {
    __index = function(_, key)
        events[#events + 1] = key
        return "same"
    end,
    __tostring = function() return "a" end,
})
assert(make({}, norm, fallback)(a, false))
assert(table.concat(events, ",") == "name,fallback,same,default,false,a")
"""

LIVE_BINDINGS = """
local norm = ...
return function(a, b)
    local left = norm(a and a.name)
    local right = norm(b and b.name)
    if left == right then
        return left, right
    end
    return right, left
end
"""

LIVE_BINDING_CHECKS = """
local calls = {}
local run = make({}, function(value)
    calls[#calls + 1] = value
    return value
end)
local a, b = run({name = "a"}, {name = "b"})
assert(a == "b" and b == "a")
assert(table.concat(calls, ",") == "a,b")
"""

TERMINAL_BINDINGS = """
local norm = ...
return function(a, b)
    local left = norm(a and a.name)
    local right = norm(b and b.name)
    return left == right
end
"""

TERMINAL_BINDING_CHECKS = """
local calls = {}
local run = make({}, function(value)
    calls[#calls + 1] = value
    return value
end)
assert(not run({name = "a"}, {name = "b"}))
assert(run({name = "same"}, {name = "same"}))
assert(table.concat(calls, ",") == "a,b,same,same")
"""


@pytest.fixture(params=("5.4.8", "5.5.0"))
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    writer = Compiler("puc", request.param, mode)
    writer.provenance()
    return writer


@pytest.mark.parametrize("mode", ("debug", "strip"))
@pytest.mark.parametrize(
    ("source", "checks"),
    (
        (CHAIN, CHAIN_CHECKS),
        (TWO_ARGUMENTS, TWO_ARGUMENT_CHECKS),
        (LIVE_BINDINGS, LIVE_BINDING_CHECKS),
        (TERMINAL_BINDINGS, TERMINAL_BINDING_CHECKS),
    ),
    ids=("comparison-chain", "two-arguments", "live-call-results", "bound-call-results"),
)
def test_guarded_comparison(compiler: Compiler, source: str, checks: str) -> None:
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    if source == CHAIN:
        assert rebuilt.source.count("if ") == 1
    elif source in (LIVE_BINDINGS, TERMINAL_BINDINGS):
        assert rebuilt.source.count(" = norm(" if compiler.mode == "debug" else " = r0(") == 2
    for body in (source, rebuilt.source):
        code = f"local function make(env, ...)\nlocal _ENV = env\n{body}\nend\n{checks}"
        assert execute(runtime(compiler), code.encode()) == (b"", b"")
