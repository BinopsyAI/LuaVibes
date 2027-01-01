"""LuaJIT can close one table binding before reusing its slot for another."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct, references


@pytest.fixture(params=["luajit-2024-01-fr1", "luajit-v2.1"])
def writer(request, mode):
    compiler = Compiler("luajit", request.param, mode)
    compiler.provenance()
    return compiler


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("terminal", [False, True], ids=["fallthrough", "return"])
def test_reused_loop_capture(writer, terminal):
    source = """
return function(active, register)
    if register('check') then return end
    if active then
        local first = {}
        register('first', function(key, value)
            first[key] = value
            return first
        end)
        if #first == 0 then return end
        if first.halt then return first, 'early' end
        TERMINAL
    end
    local second = {}
    register('second', function(key, value)
        second[key] = value
        return second
    end)
    while register('advance', second) do
        second = {}
    end
    return second
end
""".replace("TERMINAL", "return first" if terminal else "")
    driver = """
local run=(function() SOURCE end)()
local kept, advance, seed, halt = {}, 0, false, false
local function register(kind, arg)
    if kind == 'check' then return false end
    if kind == 'first' or kind == 'second' then
        kept[kind] = arg
        if kind == 'first' and seed then
            arg(1, 'initial')
            arg('halt', halt)
        end
        return
    end
    assert(kind == 'advance')
    advance = advance + 1
    assert(kept.second('step', advance) == arg)
    return advance < 3
end
assert(run(true, register) == nil)
local early = kept.first('early', 19)
local expired = kept.first
assert(early.early == 19 and kept.second == nil)
seed, halt = true, true
local halted, tag = run(true, register)
assert(tag == 'early' and halted.halt and halted[1] == 'initial')
assert(expired('alive', true) == early and halted.alive == nil)
local second = run(false, register)
assert(advance == 3 and second.step == 3)
assert(kept.second('tail', true) == second and second.tail)
assert(kept.first('saved', true) == halted and halted.saved and not second.saved)
advance, halt = 0, false
local last = run(true, register)
if TERMINAL then
    assert(advance == 0 and last[1] == 'initial')
else
    assert(advance == 3 and last.step == 3)
    local first = kept.first('late', true)
    assert(first[1] == 'initial' and first.late and last.late == nil)
    assert(kept.second('own', true) == last and first.own == nil)
end
assert(expired('still_alive', true) == early and early.still_alive)
""".replace("TERMINAL", str(terminal).lower())
    original = writer.compile(source)
    rebuilt = reconstruct(original, strict=True)
    captures = [
        (row["target"], row["immutable"])
        for row in references(original)["functions"][1]["references"]
        if row["role"] == "capture"
    ]
    assert len(captures) == 2
    assert captures[0] == (captures[1][0], True)
    assert captures[1][1] is False
    for body in (source, rebuilt.source):
        assert execute(runtime(writer), driver.replace("SOURCE", body).encode()) == (b"", b"")
    assert grade(writer, original, rebuilt) == "exact", rebuilt.source


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_captures_share_a_live_binding(writer):
    source = """
return function(register, next_value)
    local shared = {}
    register('before', function() return shared end)
    register('after', function(value)
        if value then shared = value end
        return shared
    end)
    while next_value() do
        shared = {}
    end
    return shared
end
"""
    driver = """
local run=(function() SOURCE end)()
local kept, first, n = {}, nil, 0
local final = run(function(kind, f)
    kept[kind] = f
    if kind == 'before' then first = f() end
end, function()
    n = n + 1
    assert(kept.before() == kept.after())
    return n < 3
end)
assert(final ~= first and kept.before() == final)
assert(kept.after(first) == first and kept.before() == first)
"""
    original = writer.compile(source)
    rebuilt = reconstruct(original, strict=True)
    for body in (source, rebuilt.source):
        assert execute(runtime(writer), driver.replace("SOURCE", body).encode()) == (b"", b"")
    assert grade(writer, original, rebuilt) == "exact", rebuilt.source
