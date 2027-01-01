"""Recover modern PUC method argument windows and terminal indexed stores."""

import re

import pytest
from pattern_compilers import Compiler
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct

CACHE_LOOP = """
local cache, columns = ...
return function(x)
    local picked = cache[x]
    if picked then return picked end
    for k, v in pairs(columns) do
        if v == x and type(k) == "string" and k:match("^row") then
            picked = k:sub(#"row" + 1)
            cache[x] = picked
            return picked
        end
    end
end
"""

CACHE_CHECKS = """
local events = {}
local cache = setmetatable({}, {
    __index = function(_, key)
        events[#events + 1] = "get " .. key
    end,
    __newindex = function(t, key, value)
        events[#events + 1] = "set " .. key .. " " .. value
        rawset(t, key, value)
    end,
})
local query = make(cache, {rowleaf = 4, other = 6, [7] = 9})
assert(query(4) == "leaf" and rawget(cache, 4) == "leaf")
assert(query(4) == "leaf")
assert(select("#", query(6)) == 0 and select("#", query(9)) == 0)
assert(table.concat(events, ",") == "get 4,set 4 leaf,get 6,get 9")
"""

FIXED_RESULTS = r"""
return function(object, inspect, arguments)
    local first, second, third
    first, second, third = object:emit(#"a\000b" + 2, arguments())
    return inspect(first, second, third)
end
"""

OPEN_RESULTS = r"""
return function(object, inspect, arguments)
    return inspect(object:emit(2 + #"a\000b", arguments()))
end
"""

RESULT_CHECKS = """
local events = {}
local object = {}
local method = function(receiver, length, ...)
    assert(receiver == object and length == 5)
    assert(select("#", ...) == 3)
    local x, y, z = ...
    assert(x == nil and y == 8 and z == nil)
    events[#events + 1] = "call"
    return length, nil, 12, nil
end
setmetatable(object, {
    __index = function(_, key)
        assert(key == "emit")
        events[#events + 1] = "lookup"
        return method
    end,
})
local result = make()(object, table.pack, function()
    events[#events + 1] = "arguments"
    object.emit = function() error("method was looked up late") end
    return nil, 8, nil
end)
assert(result[1] == 5 and result[2] == nil and result[3] == 12 and result[4] == nil)
assert(table.concat(events, ",") == "lookup,arguments,call")
"""

LITERAL_ALIAS = """
return function(object)
    local prefix = "row"
    return object:emit(#prefix + 1, prefix)
end
"""

LITERAL_ALIAS_CHECKS = """
local object = {
    emit = function(self, size, prefix)
        assert(self.emit and size == 4 and prefix == "row")
        return prefix, nil
    end,
}
local result = table.pack(make()(object))
assert(result.n == 2 and result[1] == "row")
"""

TABLE_ALIAS = """
local cache = ...
return function(key, value)
    local alias = cache
    alias[key] = value
    return value
end
"""

TABLE_ALIAS_CHECKS = """
local calls = 0
local cache = setmetatable({}, {
    __newindex = function(t, key, value)
        calls = calls + 1
        assert(key == "leaf" and value == 5)
        rawset(t, key, value)
    end,
})
local result = table.pack(make(cache)("leaf", 5))
assert(cache.leaf == 5 and calls == 1 and result.n == 1 and result[1] == 5)
"""

DYNAMIC_LENGTH = """
return function(object, prefix)
    return object:emit(#prefix + 1)
end
"""

DYNAMIC_LENGTH_CHECKS = """
local events = {}
local object = {}
local prefix = setmetatable({}, {
    __len = function()
        events[#events + 1] = "length"
        object.emit = function() error("method was looked up late") end
        return 7
    end,
})
setmetatable(object, {
    __index = function(_, key)
        assert(key == "emit")
        events[#events + 1] = "lookup"
        return function(self, size)
            assert(self == object and size == 8)
            events[#events + 1] = "call"
            return size
        end
    end,
})
assert(make()(object, prefix) == 8)
assert(table.concat(events, ",") == "lookup,length,call")
"""


@pytest.fixture(params=["5.4", "5.5"])
def profile(request):
    return request.param


@pytest.fixture(params=["strip", "debug"])
def mode(request):
    return request.param


def recover_and_run(profile, mode, source, checks):
    compiler = Compiler("target", RELEASES[profile][0], mode)
    compiler.provenance()
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True).source
    assert compare_chunks(original, compiler.compile(recovered)).status == "exact", recovered
    lua = ARTIFACTS / "x86_64" / profile / "lua"
    for body in (source, recovered):
        program = f"local function make(...)\n{body}\nend\n{checks}"
        assert execute([str(lua), "-"], program.encode()) == (b"", b"")
    return recovered


def test_lookup_loop_recovers_both_scratch_windows(profile, mode):
    recovered = recover_and_run(profile, mode, CACHE_LOOP, CACHE_CHECKS)
    assert ':sub((#"row") + 1)' in recovered
    assert ".sub" not in recovered
    cache = re.search(r"^local (\w+), \w+ = \.\.\.", recovered).group(1)
    assert re.search(rf"^ +{cache}\[\w+\] = \w+$", recovered, re.MULTILINE)
    if mode == "debug":
        assert "cache[x] = picked" in recovered


@pytest.mark.parametrize(
    "source,count", [(FIXED_RESULTS, 3), (OPEN_RESULTS, 4)], ids=["fixed", "open"]
)
def test_method_call_preserves_result_count_and_argument_order(profile, mode, source, count):
    checks = RESULT_CHECKS + f"assert(result.n == {count})\n"
    recovered = recover_and_run(profile, mode, source, checks)
    assert ":emit(" in recovered


def test_string_alias_remains_available_after_length(profile, mode):
    recovered = recover_and_run(profile, mode, LITERAL_ALIAS, LITERAL_ALIAS_CHECKS)
    assert re.search(r":emit\(\(#(\w+)\) \+ 1, \1\)", recovered)
    if mode == "debug":
        assert 'local prefix = "row"' in recovered


def test_terminal_store_keeps_explicit_frame_slot(profile, mode):
    recovered = recover_and_run(profile, mode, TABLE_ALIAS, TABLE_ALIAS_CHECKS)
    assert re.search(r"  local (\w+) = \w+\n  \1\[\w+\] = \w+", recovered)
    if mode == "debug":
        assert "local alias = cache" in recovered


def test_dynamic_length_keeps_method_lookup_before_metatable_call(profile, mode):
    recover_and_run(profile, mode, DYNAMIC_LENGTH, DYNAMIC_LENGTH_CHECKS)
