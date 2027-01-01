"""Recover logical expressions in private PUC-Lua record constructors."""

from __future__ import annotations

import re

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct


def _check(compiler: Compiler, source: str, driver: str) -> str:
    try:
        compiler.provenance()
        command = runtime(compiler)
    except OSError:
        pytest.skip(f"optional tools for {compiler.name}")
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True).source
    comparison = compare_chunks(original, compiler.compile(recovered))
    assert comparison.status == "exact", (comparison, recovered)
    for program in (source, recovered):
        assert execute(command, driver.replace("SOURCE", program).encode()) == (b"", b"")
    return recovered


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize("family,release", (("target", RELEASES["5.1"][0]), ("lnum", "lnum32")))
def test_record_field_ending_in_empty_table(family: str, release: str, mode: str) -> None:
    recovered = _check(
        Compiler(family, release, mode),
        """return function(list, map, name, alt)
    list[#list + 1] = {id = name, value = map[alt or name] or map[name] or {}}
end""",
        """local store = (function()
SOURCE
end)()
local rows, hits, known = {}, "", {}
local map = setmetatable({}, {__index = function(_, key)
    hits = hits .. key
    if key == "y" then return known end
    return false
end})
store(rows, map, "x", "y")
assert(hits == "y" and rows[1].id == "x" and rows[1].value == known)
store(rows, map, "y", "x")
assert(hits == "yxy" and rows[2].id == "y" and rows[2].value == known)
store(rows, map, "x", false)
assert(hits == "yxyxx" and next(rows[3].value) == nil)
""",
    )
    assert re.search(r"\{id = \w+, value = ", recovered)
    assert not re.search(r"\.value\s*=", recovered)


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize("version", ("5.4", "5.5"))
def test_record_field_with_guarded_call(version: str, mode: str) -> None:
    recovered = _check(
        Compiler("target", RELEASES[version][0], mode),
        """return function(a, b, c, f)
    return {x = a and a.x or "u", y = b and b.y or a and a.z or "u", w = f(a and a.w) or 0}
end""",
        """local build = (function()
SOURCE
end)()
local hits = ""
local a = setmetatable({}, {__index = function(_, key)
    hits = hits .. key
    if key == "w" then return "arg" end
    return key
end})
local b = setmetatable({}, {__index = function(_, key)
    hits = hits .. key
    return false
end})
local row = build(a, b, nil, function(value)
    assert(value == "arg")
    hits = hits .. "f"
    return false, "ignored"
end)
assert(hits == "xyzwf" and row.x == "x" and row.y == "z" and row.w == 0 and #row == 0)
row = build(false, nil, nil, function(value)
    assert(value == false)
    return 7, 9
end)
assert(row.x == "u" and row.y == "u" and row.w == 7 and #row == 0)
""",
    )
    assert "return {" in recovered
    assert not re.search(r"\.w\s*=", recovered)


@pytest.mark.parametrize("version", ("5.1", "5.4"))
def test_record_remains_separate_after_publication(version: str) -> None:
    recovered = _check(
        Compiler("target", RELEASES[version][0], "strip"),
        """return function(publish, lookup, flag)
    local row = {id = 1}
    publish(row)
    row.value = lookup(flag or row.id) or {}
    return row
end""",
        """local build = (function()
SOURCE
end)()
local shared, seen_key, seen_value
local row = build(function(table)
    shared = table
    table.id = 2
    setmetatable(table, {__newindex = function(_, key, value)
        seen_key, seen_value = key, value
    end})
end, function(value)
    assert(value == 2 and shared.value == nil)
    return false
end, false)
assert(row == shared and row.id == 2 and row.value == nil)
assert(seen_key == "value" and next(seen_value) == nil)
""",
    )
    assert re.search(r"\.value\s*=", recovered)


@pytest.mark.parametrize("version", ("5.1", "5.4"))
def test_record_hash_hint_does_not_require_later_write(version: str) -> None:
    recovered = _check(
        Compiler("target", RELEASES[version][0], "strip"),
        """return function(a, f)
    local row = {x = a.x, y = a.y, z = a.z}
    row.w = f(a and a.w) or 0
    return row
end""",
        """local build = (function()
SOURCE
end)()
local inputs = {x = 1, y = 2, z = 3, w = 4}
local row = build(inputs, function(value)
    assert(value == 4)
    inputs.x = 5
    return false
end)
assert(row.x == 1 and row.y == 2 and row.z == 3 and row.w == 0 and inputs.x == 5)
""",
    )
    assert re.search(r"\.w\s*=", recovered)
