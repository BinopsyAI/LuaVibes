"""Preserve the live array border of an empty dumped LuaJIT template."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, load, reconstruct


@pytest.mark.parametrize("profile", ["luajit-v2.0", "luajit-fr1", "luajit-2.0-2024-01-fr1"])
@pytest.mark.parametrize(
    ("fields", "keys", "lengths"),
    [
        ("nil, a, b", (2, 3), (0, 2, 0, 3)),
        ("a, b, nil", (1, 2), (0, 1, 2, 2)),
        ("nil, [4] = a, [2] = b", (4, 2), (0, 0, 0, 0)),
    ],
)
def test_empty_numeric_tdup_live_length(
    profile: str, fields: str, keys: tuple[int, int], lengths: tuple[int, ...]
) -> None:
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("optional LuaJIT compiler")
    writer = Compiler("luajit", profile, "strip")
    writer.provenance()
    raw = writer.dump(f"return function(a, b) return {{{fields}}} end")
    chunk = load(raw)
    ops = listing(chunk)["functions"][1]["instructions"]
    assert [op["name"] for op in ops] == ["TDUP", "TSETB", "TSETB", "RET1"]
    assert ops[0]["template"]["array_slots"] == ops[0]["template"]["hash_entries"] == 0
    assert tuple(op["c"] for op in ops[1:3]) == keys

    result = reconstruct(chunk, strict=True)
    assert "[0] = nil" in result.source
    assert compare_chunks(chunk, writer.compile(result.source)).status == "exact"

    binary = "".join(f"\\{b:03d}" for b in raw)
    harness = f"""
local original = assert(loadstring("{binary}"))()
local restored = (function() {result.source} end)()
local lengths = {{{", ".join(map(str, lengths))}}}
for mask = 0, 3 do
  local a, b = mask % 2 == 1 and 7 or nil, mask >= 2 and 9 or nil
  local x, y = original(a, b), restored(a, b)
  assert(#x == lengths[mask + 1])
  assert(#x == #y and x[0] == nil and y[0] == nil)
  assert(x[{keys[0]}] == a and y[{keys[0]}] == a)
  assert(x[{keys[1]}] == b and y[{keys[1]}] == b)
  local previous
  repeat
    local k, v = next(x, previous)
    local m, w = next(y, previous)
    assert(k == m and v == w)
    previous = k
  until previous == nil
end
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")


@pytest.mark.parametrize(
    "fields",
    ["nil, a, ...", "function() end, (produce()), nil"],
)
def test_empty_numeric_tdup_keeps_open_tail_or_later_object(
    fields: str,
) -> None:
    profile = "luajit-fr1"
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("optional LuaJIT compiler")
    writer = Compiler("luajit", profile, "strip")
    writer.provenance()
    chunk = writer.compile(f"return function(a, ...) return {{{fields}}} end")
    result = reconstruct(chunk, strict=True)
    assert "[0] = nil" not in result.source
    assert compare_chunks(chunk, writer.compile(result.source)).status == "exact"


@pytest.mark.parametrize("profile", ["luajit-v2.0", "luajit-fr1"])
def test_empty_numeric_tdup_precedes_child_object(profile: str) -> None:
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("optional LuaJIT compiler")
    writer = Compiler("luajit", profile, "strip")
    writer.provenance()
    raw = writer.dump(
        'return function(make) return {nil, function() return "marker" end, (make())} end'
    )
    chunk = load(raw)
    ops = listing(chunk)["functions"][1]["instructions"]
    assert [op["name"] for op in ops[:2]] == ["TDUP", "FNEW"]
    result = reconstruct(chunk, strict=True)
    assert "[0] = nil" in result.source
    assert compare_chunks(chunk, writer.compile(result.source)).status == "exact"

    binary = "".join(f"\\{b:03d}" for b in raw)
    harness = f"""
local original = assert(loadstring("{binary}"))()
local restored = (function() {result.source} end)()
for _, f in ipairs({{original, restored}}) do
  local calls = 0
  local t = f(function() calls = calls + 1; return nil, true end)
  assert(calls == 1 and #t == 2 and t[2]() == "marker" and t[3] == nil and t[4] == nil)
end
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")
