"""Preserve the serialized node order in stripped LuaJIT 2.0 templates."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from runtime_compare import prepare
from validate import execute

from luavibes import compare_chunks, load, reconstruct
from luavibes.jit.reader import Table

PROFILES = ("luajit-v2.0", "luajit-2.0-2024-01-fr1")


@pytest.fixture(params=PROFILES)
def writer(request: pytest.FixtureRequest) -> Compiler:
    profile = request.param
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("optional LuaJIT 2.0 compiler")
    compiler = Compiler("luajit", profile, "strip")
    compiler.provenance()
    return compiler


def test_sorted_pairs_can_require_different_source_order(writer: Compiler) -> None:
    raw = writer.dump("return {priority=1,letter=2}")
    chunk = load(raw)
    template = next(obj for obj in chunk.main.objects if isinstance(obj, Table))
    assert template.pairs == ((b"letter", 2), (b"priority", 1))
    assert compare_chunks(chunk, writer.compile("return {letter=2,priority=1}")).status == (
        "structural"
    )
    result = reconstruct(chunk, strict=True)
    assert writer.dump(result.source) == raw
    assert any(d.code == "template-order" and d.pc == 1 for d in result.diagnostics)


def test_externally_iterated_table_can_target_loaded_order(writer: Compiler) -> None:
    raw = writer.dump("return {priority=1,letter=2}")
    chunk = load(raw)
    result = reconstruct(chunk, strict=True)
    live = reconstruct(chunk, strict=True, jit_live_tables=True)
    assert writer.dump(result.source) == raw
    assert result.source != live.source
    assert any(d.code == "template-iteration" and d.pc == 1 for d in result.diagnostics)
    pair = prepare(raw, "main", module=True, jit_live_tables=True)
    assert pair.jit_live_tables and not pair.needs_padding
    assert pair.source == (live.source + "\n").encode()
    pair.packets([])
    binary = "".join(f"\\{b:03d}" for b in raw)
    harness = f"""
local function keys(t)
  local s = ""
  for k in pairs(t) do s = s .. k .. "," end
  return s
end
local loaded = assert(loadstring("{binary}"))()
assert(keys(loaded) ~= keys((function() {result.source} end)()))
assert(keys(loaded) == keys((function() {live.source} end)()))
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")


@pytest.mark.parametrize(
    "consumer",
    [
        "return next(t)",
        "local alias=t; return next(alias)",
        "for k in pairs(t) do return k end",
        "for k in next,t do return k end",
        "local iterate=pairs; for k in iterate(t) do return k end",
    ],
)
def test_visible_iteration_preserves_loader_order(writer: Compiler, consumer: str) -> None:
    raw = writer.dump("local t={priority=1,letter=2}; " + consumer)
    result = reconstruct(load(raw), strict=True)
    assert any(d.code == "template-iteration" for d in result.diagnostics)
    binary = "".join(f"\\{b:03d}" for b in raw)
    harness = f"""
local first = assert(loadstring("{binary}"))()
assert(first == "letter")
assert(first == (function() {result.source} end)())
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")


def test_mixed_template_keeps_saved_reservations_and_evaluation_order(writer: Compiler) -> None:
    source = """
return function(a, produce, other)
    return {chosen=other(a), dynamic=produce(a), y=1, bonus=2}
end
"""
    raw = writer.dump(source)
    chunk = load(raw)
    child = chunk.main.children[0]
    template = next(obj for obj in child.objects if isinstance(obj, Table))
    if writer.release == "luajit-v2.0":
        assert template.pairs == ((b"bonus", 2), (b"dynamic", None), (b"chosen", None), (b"y", 1))
    else:
        assert template.pairs == ((b"bonus", 2), (b"y", 1))
    result = reconstruct(chunk, strict=True)
    assert writer.dump(result.source) == raw
    assert any(d.code == "template-order" and d.function == "main.0" for d in result.diagnostics)
    assert result.source == reconstruct(chunk, source_map=False).source

    binary = "".join(f"\\{b:03d}" for b in raw)
    harness = f"""
local original = assert(loadstring("{binary}"))()
local restored = (function() {result.source} end)()
local function run(fn, input)
  local log = ""
  local t = fn(input,
    function(a) log = log .. "P"; return a end,
    function(a) log = log .. "O"; return a and a + 1 end)
  assert(log == "OP" and t.y == 1 and t.bonus == 2)
  assert(t.dynamic == input and t.chosen == (input and input + 1))
end
for _, f in ipairs({{original, restored}}) do
  run(f, nil)
  run(f, 4)
end
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")


def test_later_write_remains_separate(writer: Compiler) -> None:
    raw = writer.dump("local t={priority=1,letter=2}; t.dynamic=make(); return t")
    chunk = load(raw)
    result = reconstruct(chunk, strict=True)
    assert ".dynamic = make()" in result.source
    assert writer.dump(result.source) == raw
