"""Recover named LuaJIT writes whose lazy call arguments split the RHS."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

RHS = 'util.parse(api.get(row.code) or "") or {}'
MORE = 'util.parse(api.get(row.name) or "") or {}'
NESTED = f"""
api.notify(row.code)
row.result = {RHS}
row.more = {MORE}
return row
"""

NESTED_CHECKS = """
local events, run, rebind
local function record(event)
    events[#events + 1] = event
end
local function proxy(id)
    return setmetatable({}, {
        __index = function(_, key)
            record(id .. "." .. key)
            return id .. ":" .. key
        end,
        __newindex = function(t, key, value)
            record(id .. "=" .. key)
            rawset(t, key, value)
        end,
    })
end
for _, falsy in ipairs({"nil", "false"}) do
    events = {}
    local origin, first, second = proxy("origin"), proxy("first"), proxy("second")
    local between, final = {}, {}
    local function notify(value)
        assert(value == "origin:code")
        record("notify")
        rebind(first)
    end
    local function get(...)
        assert(select("#", ...) == 1)
        local key = ...
        record("get " .. key)
        if key == "first:code" then
            rebind(between)
            if falsy == "false" then return false, "extra" end
            return nil, "extra"
        end
        assert(key == "second:name")
        rebind(final)
        return "payload", "extra"
    end
    local function parse(...)
        assert(select("#", ...) == 1)
        local value = ...
        record("parse " .. value)
        if value == "" then
            rebind(second)
            if falsy == "false" then return false, "extra" end
            return nil, "extra"
        end
        assert(value == "payload")
        return 0, "extra"
    end
    local api = setmetatable({}, {__index = function(_, key)
        record("api." .. key)
        if key == "notify" then return notify end
        assert(key == "get")
        return get
    end})
    local util = setmetatable({}, {__index = function(_, key)
        record("util." .. key)
        assert(key == "parse")
        return parse
    end})
    run, rebind = make(api, origin, util)
    assert(run() == final)
    assert(type(rawget(first, "result")) == "table")
    assert(rawget(second, "more") == 0)
    for _, other in ipairs({origin, between, final}) do
        assert(rawget(other, "result") == nil and rawget(other, "more") == nil)
    end
    assert(table.concat(events, ",") ==
        "api.notify,origin.code,notify,util.parse,api.get,first.code,get first:code," ..
        "parse ,first=result,util.parse,api.get,second.name,get second:name,parse payload,second=more")
end
"""

TERMINAL = f'row["result!"] = {RHS}'
SAVED = f"""
local receiver = row
local value = {RHS}
receiver.result = value
return row
"""
VALUE_FIRST = f"""
local value = {RHS}
row.result = value
return row
"""
LIVE = f"""
local receiver = row
receiver.result = {RHS}
return receiver, row
"""

SIMPLE_CHECKS = """
local origin, replacement, marker = {code = "start"}, {}, {}
local run, rebind
local api = {get = function(value)
    assert(value == "start")
    rebind(replacement)
    return false
end}
local util = {parse = function(value)
    assert(value == "")
    return marker
end}
run, rebind = make(api, origin, util)
local function results(...)
    RESULTS
end
results(run())
assert(rawget(TARGET, KEY) == marker and rawget(OTHER, KEY) == nil)
"""


def simple_checks(key: str, target: str, other: str, results: str) -> str:
    return (
        SIMPLE_CHECKS.replace("TARGET", target)
        .replace("OTHER", other)
        .replace("KEY", f'"{key}"')
        .replace("RESULTS", results)
    )


@pytest.fixture(params=("luajit-fr1", "luajit-v2.1", "luajit-v2.0"))
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    writer = Compiler("luajit", request.param, mode)
    writer.provenance()
    return writer


@pytest.mark.parametrize("mode", ("debug", "strip"))
@pytest.mark.parametrize(
    ("body", "checks"),
    (
        (NESTED, NESTED_CHECKS),
        (
            TERMINAL,
            simple_checks("result!", "origin", "replacement", 'assert(select("#", ...) == 0)'),
        ),
        (SAVED, simple_checks("result", "origin", "replacement", "assert((...) == replacement)")),
        (
            VALUE_FIRST,
            simple_checks("result", "replacement", "origin", "assert((...) == replacement)"),
        ),
        (
            LIVE,
            simple_checks(
                "result",
                "origin",
                "replacement",
                "local a, b = ...; assert(a == origin and b == replacement)",
            ),
        ),
    ),
    ids=("nested-stores", "terminal-string-key", "explicit-saved", "value-first", "live-receiver"),
)
def test_named_store(compiler: Compiler, body: str, checks: str) -> None:
    source = f"local api, row, util = ...\nreturn function()\n{body}\nend, function(v) row = v end"
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    for text in (source, rebuilt.source):
        program = f"local function make(...)\n{text}\nend\n{checks}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
