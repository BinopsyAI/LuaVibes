"""Preserve LuaJIT argument setup in calls whose result feeds a comparison."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

PRIMARY = """
local key = obj:get(obj.name, k, "a") or "x"
if ops.check(flag, lookup[key] or 0) ~= 0 then
    obj:record(k)
end
"""

PRIMARY_CHECKS = """
local initial, saved, late = {}, {}, {}
local events, run, rebind, ops, obj
local get_key, looked_up, compared
local function record(event)
    events[#events + 1] = event
end
local function check(...)
    assert(select("#", ...) == 2)
    local value, argument = ...
    assert(value == saved)
    assert(argument == (looked_up or 0))
    record("check")
    return compared, 99
end
local replacement = {check = function() error("callee was read after the argument") end}
ops = setmetatable({}, {__index = function(_, key)
    assert(key == "check")
    record("get check")
    rebind(ops, saved)
    return check
end})
local lookup = setmetatable({}, {__index = function(_, key)
    assert(key == (get_key or "x"))
    record("lookup " .. key)
    rebind(replacement, late)
    return looked_up
end})
obj = setmetatable({}, {__index = function(_, key)
    record("obj " .. key)
    if key == "name" then return "name" end
    if key == "get" then
        return function(self, name, k, suffix)
            assert(self == obj and name == "name" and k == "k" and suffix == "a")
            record("get")
            return get_key, "discarded"
        end
    end
    assert(key == "record")
    return function(self, k)
        assert(self == obj and k == "k")
        record("record")
    end
end})
run, rebind = make(obj, ops, initial, lookup)
local function verify(key, value, result)
    get_key, looked_up, compared, events = key, value, result, {}
    rebind(ops, initial)
    run("k")
    local expected = "obj get,obj name,get,get check,lookup " .. (key or "x") .. ",check"
    if result ~= 0 then expected = expected .. ",obj record,record" end
    assert(table.concat(events, ",") == expected, table.concat(events, ","))
end
verify(false, false, 0)
verify(nil, nil, 1)
verify("key", "", 2)
verify("key", 0, 0)
"""

CHAIN = """
if k then obj:record("begin") end
if k and ops.check(flag, lookup[k] or 0) ~= 0
    and ops.check(flag, lookup[k] and 8) ~= 7 then
    obj:record(k)
end
"""

CHAIN_CHECKS = """
local trace = {}
local function record(value)
    trace[#trace + 1] = value
end
local token = {}
local obj = {record = function(_, value) record(value) end}
local ops = {check = function(flag, value)
    assert(flag == token)
    record("check " .. tostring(value))
    if value == 8 then return 7 end
    if value == 0 then return 0 end
    return 9
end}
local lookup = setmetatable({}, {__index = function(_, key)
    record("lookup " .. key)
    return key == "yes"
end})
local run = make(obj, ops, token, lookup)
run(false)
run("no")
run("yes")
assert(table.concat(trace, ",") ==
    "begin,lookup no,check 0,begin,lookup yes,check true,lookup yes,check 8")
"""

SUFFIX = """
if ops.check(flag, lookup[k] or lookup.default(), 7) < 12 then
    obj:record(k)
end
"""

SUFFIX_CHECKS = """
local log = {}
local obj = {record = function(_, key) log[#log + 1] = key end}
local token = {}
local ops = {check = function(...)
    assert(select("#", ...) == 3)
    local flag, value, suffix = ...
    assert(flag == token and suffix == 7)
    log[#log + 1] = "check " .. value
    return value
end}
local lookup = {
    high = 23,
    default = function()
        log[#log + 1] = "default"
        return 9, "discarded"
    end,
}
local run = make(obj, ops, token, lookup)
run("high")
run("missing")
assert(table.concat(log, ",") == "check 23,default,check 9,missing")
"""

SAVED = """
local fn = ops.check
local before = flag
local joined = lookup[k] or 0
if fn(before, joined) ~= 0 then
    obj:record(k)
end
"""

SAVED_CHECKS = """
local trace, token = {}, {}
local obj = {record = function(_, k) trace[#trace + 1] = k end}
local ops = {check = function(flag, value)
    assert(flag == token and value == 0)
    trace[#trace + 1] = "check"
    return 3
end}
local run, switch
local lookup = setmetatable({}, {__index = function(_, k)
    trace[#trace + 1] = "lookup " .. k
    switch({check = function() error("late read") end}, {})
end})
run, switch = make(obj, ops, token, lookup)
run("key")
assert(table.concat(trace, ",") == "lookup key,check,key")
"""


@pytest.fixture(params=("luajit-fr1", "luajit-v2.1", "luajit-v2.0"))
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    writer = Compiler("luajit", request.param, mode)
    writer.provenance()
    return writer


@pytest.mark.parametrize("mode", ("debug", "strip"))
@pytest.mark.parametrize(
    ("body", "checks"),
    (
        (PRIMARY, PRIMARY_CHECKS),
        (CHAIN, CHAIN_CHECKS),
        (SUFFIX, SUFFIX_CHECKS),
        (SAVED, SAVED_CHECKS),
    ),
    ids=("saved-call-order", "branch-chain", "trailing-argument", "explicit-bindings"),
)
def test_comparison_call(compiler: Compiler, body: str, checks: str) -> None:
    source = f"""
local obj, ops, flag, lookup = ...
return function(k)
{body}
end, function(new_ops, new_flag)
    ops, flag = new_ops, new_flag
end
"""
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    if body == SAVED and compiler.mode == "debug":
        assert all(f"local {name} =" in rebuilt.source for name in ("fn", "before", "joined"))
    for text in (source, rebuilt.source):
        program = f"local function make(...)\n{text}\nend\n{checks}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
