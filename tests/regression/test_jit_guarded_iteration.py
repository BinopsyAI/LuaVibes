"""Use loaded LuaJIT iteration order when an iterator or state is guarded."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import listing, load, reconstruct, references


@pytest.fixture
def writer() -> Compiler:
    if not (OUT / "luajit-v2.0" / "build.json").is_file():
        pytest.skip("optional LuaJIT v2.0 compiler")
    compiler = Compiler("luajit", "luajit-v2.0", "strip")
    compiler.provenance()
    return compiler


@pytest.mark.parametrize(
    ("body", "alternate"),
    [
        ("local f = flag and next or alt; return f(t)", "alternate"),
        ("local f; if flag then f = next else f = alt end; return f(t)", "alternate"),
        ("local v = flag and t or other; return next(v)", "fallback"),
        ("local v = flag and t or other; for k in pairs(v) do return k end", "fallback"),
    ],
)
def test_guarded_iteration_prefers_loaded_order(
    writer: Compiler, body: str, alternate: str
) -> None:
    raw = writer.dump(
        "return function(flag,alt,other) local t = {mass=1,priority=2}; " + body + " end"
    )
    chunk = load(raw)
    result = reconstruct(chunk, strict=True)
    live = reconstruct(chunk, jit_live_tables=True, strict=True)
    assert result.source == live.source
    assert result.source == reconstruct(chunk, source_map=False).source

    fn = listing(chunk)["functions"][1]
    alloc = next(op for op in fn["instructions"] if op["name"] == "TDUP")
    notes = [d for d in result.diagnostics if d.code == "template-iteration"]
    assert [(d.function, d.pc) for d in notes] == [("main.0", alloc["pc"])]
    assert notes[0].message.startswith("targeted loaded LuaJIT iteration order")
    assert result.source_map
    mapping = next(
        row for row in result.source_map["lines"] if row["function"] == "main.0" and row["pc"] == 1
    )
    assert mapping["offset"] == alloc["offset"]
    native_refs = references(chunk, function="main.0")["functions"][0]["references"]
    assert any(
        row["op"] == "TDUP" and row["role"] == "use" and row["pc"] == mapping["pc"]
        for row in native_refs
    )

    binary = "".join(f"\\{byte:03d}" for byte in raw)
    harness = f"""
local original = assert(loadstring("{binary}"))()
local recovered = (function() {result.source} end)()
local function other() return "alternate" end
for _, f in ipairs({{original, recovered}}) do
  assert(f(true, other, {{fallback = true}}) == "priority")
  assert(f(false, other, {{fallback = true}}) == "{alternate}")
end
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")


def test_preallocated_writes_recover_order_unavailable_to_literal(writer: Compiler) -> None:
    raw = writer.dump("return {orange=1,date=2,speed=3,red=4,blue=5}")
    chunk = load(raw)
    result = reconstruct(chunk, jit_live_tables=True, strict=True)
    assert writer.dump(reconstruct(chunk, strict=True).source) == raw
    restored = writer.compile(result.source)
    ops = listing(restored)["functions"][0]["instructions"]
    assert ops[0]["name"] == "TNEW" and ops[0]["allocation"]["hash_slots"] == 8
    assert sum(op["name"] == "TSETV" for op in ops) == 5
    notes = [d for d in result.diagnostics if d.code == "template-iteration"]
    assert len(notes) == 1
    assert notes[0].pc == 1 and notes[0].function == "main"
    assert "computed keys" in notes[0].message
    binary = "".join(f"\\{byte:03d}" for byte in raw)
    harness = f"""
local loaded = assert(loadstring("{binary}"))()
local recovered = (function() {result.source} end)()
local last
repeat
  local k,v = next(loaded,last)
  local other,value = next(recovered,last)
  assert(k == other and v == value)
  last = k
until last == nil
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")
