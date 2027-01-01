"""Recover a mixed LuaJIT array in a fixed call argument window."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

SOURCE = """
local lib, key = ...
return function(a, b, flag)
    local chosen = lib.select(key, {flag and "left" or "right", "middle", a, b}) or {}
    return chosen.name
end
"""


@pytest.fixture(params=("luajit-v2.0", "luajit-fr1", "luajit-v2.1"))
def compiler(request: pytest.FixtureRequest) -> Compiler:
    return Compiler("luajit", request.param, "strip")


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("use_patterns", [False, True])
def test_conditional_array_argument_recompiles(
    compiler: Compiler, mode: str, use_patterns: bool
) -> None:
    writer = Compiler(compiler.family, compiler.release, mode)
    chunk = writer.compile(SOURCE)
    rebuilt = reconstruct(chunk, strict=True, use_patterns=use_patterns).source
    assert 'or "right", "middle", ' in rebuilt
    assert ".select(" in rebuilt
    if mode == "debug":
        assert "local chosen = lib.select(key, " in rebuilt
    assert compare_chunks(chunk, writer.compile(rebuilt)).status == "exact"


def test_array_argument_preserves_lookup_and_key_read_order(compiler: Compiler) -> None:
    source = """
local lib, key = ...
local function set(next_key) key = next_key end
return function(a, b, probe)
    local chosen = lib.select(key, {probe.flag and "left" or "right", "middle", a, b}) or {}
    return chosen.name
end, set
"""
    chunk = compiler.compile(source)
    rebuilt = reconstruct(chunk, strict=True).source
    assert compare_chunks(chunk, compiler.compile(rebuilt)).status == "exact"

    harness = """
local run = function(...)
%s
end
for mode = 1, 3 do
    local setter
    local events = {}
    local lib = setmetatable({}, {__index = function(_, method)
        assert(method == "select")
        events[#events + 1] = "lookup"
        setter("from lookup")
        return function(key, array)
            events[#events + 1] = "call"
            assert(key == "from lookup")
            assert(array[1] == (mode == 1 and "left" or "right"))
            assert(array[2] == "middle" and array[3] == 3 and array[4] == 4)
            if mode == 1 then return {name = "selected"} end
            if mode == 2 then return false end
        end
    end})
    local probe = setmetatable({}, {__index = function(_, field)
        assert(field == "flag")
        events[#events + 1] = "probe"
        setter("from probe")
        return mode == 1
    end})
    local apply
    apply, setter = run(lib, "initial")
    assert(apply(3, 4, probe) == (mode == 1 and "selected" or nil))
    assert(table.concat(events, ",") == "lookup,probe,call")
end
"""
    for body in (source, rebuilt):
        assert execute(runtime(compiler), (harness % body).encode()) == (b"", b"")


def test_array_source_binding_does_not_move_into_argument(compiler: Compiler) -> None:
    source = SOURCE.replace(
        'local chosen = lib.select(key, {flag and "left" or "right", "middle", a, b})',
        'local side = flag and "left" or "right"\n'
        '    local chosen = lib.select(key, {side, "middle", a, b})',
    )
    chunk = compiler.compile(source)
    rebuilt = reconstruct(chunk, strict=True).source
    assert rebuilt.index('or "right"') < rebuilt.index(".select(")
    assert compare_chunks(chunk, compiler.compile(rebuilt)).status == "exact"


def test_argument_recovery_preserves_sparse_and_reversed_writes(compiler: Compiler) -> None:
    for tail, indices in (("a, nil, b", (3, 5)), ("[4] = b, [3] = a", (4, 3))):
        source = SOURCE.replace('"middle", a, b', f'"middle", {tail}')
        rebuilt = reconstruct(compiler.compile(source), strict=True).source
        assert 'or "right", "middle"' not in rebuilt
        assert rebuilt.index(f"[{indices[0]}] =") < rebuilt.index(f"[{indices[1]}] =")


def test_published_array_keeps_its_later_stores(compiler: Compiler) -> None:
    source = SOURCE.replace(
        'local chosen = lib.select(key, {flag and "left" or "right", "middle", a, b})',
        'local options = {nil, "middle"}\n'
        "    observe(options)\n"
        '    options[1] = flag and "left" or "right"\n'
        "    options[3] = a\n"
        "    options[4] = b\n"
        "    local chosen = lib.select(key, options)",
    )
    rebuilt = reconstruct(compiler.compile(source), strict=True).source
    assert rebuilt.index("observe(") < rebuilt.index("[1] =") < rebuilt.index(".select(")
    harness = """
local run = function(...)
%s
end
local published
function observe(options)
    assert(options[1] == nil and options[2] == "middle")
    assert(options[3] == nil and options[4] == nil)
    published = options
end
local apply = run({select = function(key, options)
    assert(key == "input" and published == options)
    assert(options[1] == "left" and options[3] == 3 and options[4] == 4)
    return {name = "selected"}
end}, "input")
assert(apply(3, 4, true) == "selected")
"""
    for body in (source, rebuilt):
        assert execute(runtime(compiler), (harness % body).encode()) == (b"", b"")
