"""Recover private LuaJIT arrays with a short-circuit field."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

SOURCE = """
local obj, decorate = ...
return function(arg)
    local t = arg.root.options
    t.p = {x = {'a', 'b'}, y = {'a', 'b'}}
    t.order = {obj:read() or 'a'}
    local u = arg.root.first
    u.fn = decorate(u.fn, function(a, b, c) return true end)
    local v = arg.root.second
    v.fn = decorate(v.fn, function(a, b, c) return true end)
    return v
end
"""

ESCAPED = """
local obj = ...
return function(t, seed)
    local order = {seed and false}
    t.order = order
    order[1] = obj:read() or 'a'
    return t
end
"""

REVERSED = """
local obj = ...
return function(t, seed)
    local order = {seed, seed}
    local value = obj:read() or 'b'
    order[2] = value
    value = obj:read() or 'a'
    order[1] = value
    t.order = order
    return t
end
"""


@pytest.fixture(scope="module")
def writer() -> Compiler:
    return Compiler("luajit", "luajit-fr1", "strip")


def _run(writer: Compiler, source: str, recovered: str, checks: str) -> None:
    binary = "".join(f"\\{byte:03d}" for byte in writer.dump(source))
    harness = f"""
local original = assert(loadstring("{binary}"))
local restored = function(...)
{recovered}
end
for _, factory in ipairs({{original, restored}}) do
{checks}
end
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")


def test_private_array_recovers_exactly(writer: Compiler) -> None:
    chunk = writer.compile(SOURCE)
    result = reconstruct(chunk, strict=True)
    assert '.order = {r0:read() or "a"}' in result.source
    assert compare_chunks(chunk, writer.compile(result.source)).status == "exact"
    _run(
        writer,
        SOURCE,
        result.source,
        """
    for mode = 1, 3 do
        local options, first, second = {}, {fn = "first"}, {fn = "second"}
        local obj, calls = {}, {}
        function obj:read()
            assert(self == obj and options.order == nil)
            assert(options.p.x[1] == "a" and options.p.y[2] == "b")
            assert(options.p.x ~= options.p.y)
            calls[#calls + 1] = "read"
            if mode == 1 then return nil, "discarded" end
            if mode == 2 then return false, "discarded" end
            return "kept", "discarded"
        end
        local function decorate(previous, callback)
            assert(options.order[1] == (mode == 3 and "kept" or "a"))
            assert(options.order[2] == nil)
            assert(callback(1, 2, 3) == true)
            calls[#calls + 1] = previous
            return callback
        end
        local apply = factory(obj, decorate)
        assert(apply({root = {options = options, first = first, second = second}}) == second)
        assert(table.concat(calls, ",") == "read,first,second")
        assert(first.fn() and second.fn())
    end
""",
    )


def test_escaped_array_keeps_its_mutation(writer: Compiler) -> None:
    chunk = writer.compile(ESCAPED)
    result = reconstruct(chunk, strict=True)
    assert result.source.index(".order = ") < result.source.index(":read()")
    assert compare_chunks(chunk, writer.compile(result.source)).status == "exact"
    _run(
        writer,
        ESCAPED,
        result.source,
        """
    local t, obj = {}, {}
    local observed
    function obj:read()
        observed = t.order
        assert(observed[1] == false)
        return nil
    end
    assert(factory(obj)(t, true) == t)
    assert(t.order == observed and observed[1] == "a")
""",
    )


def test_existing_array_keeps_reversed_stores(writer: Compiler) -> None:
    chunk = writer.compile(REVERSED)
    result = reconstruct(chunk, strict=True)
    assert result.source.index("[2] = ") < result.source.index("[1] = ")
    assert compare_chunks(chunk, writer.compile(result.source)).status == "exact"
    _run(
        writer,
        REVERSED,
        result.source,
        """
    local t, obj, count = {}, {}, 0
    function obj:read()
        assert(t.order == nil)
        count = count + 1
        return count
    end
    assert(factory(obj)(t, true) == t)
    assert(t.order[1] == 2 and t.order[2] == 1 and count == 2)
""",
    )


def test_two_array_fields_share_the_minimum_allocation(writer: Compiler) -> None:
    chunk = writer.compile("""
local obj = ...
return function(t)
    t.order = {obj:read() or 'a', obj:read() or 'b'}
    return t
end
""")
    result = reconstruct(chunk, strict=True)
    assert '.order = {r0:read() or "a", r0:read() or "b"}' in result.source
    assert compare_chunks(chunk, writer.compile(result.source)).status == "exact"
