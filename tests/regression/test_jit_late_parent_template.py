"""Recover an older LuaJIT parent template interned after its child."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from runtime_compare import prepare
from validate import execute

from luavibes import compare_chunks, listing, load, reconstruct, references

PROFILE = "luajit-2.0-2024-01-fr1"


@pytest.fixture
def writer() -> Compiler:
    if not (OUT / PROFILE / "build.json").is_file():
        pytest.skip("optional historical LuaJIT v2.0 compiler")
    compiler = Compiler("luajit", PROFILE, "strip")
    compiler.provenance()
    return compiler


@pytest.mark.parametrize("fields", ["a=#x,b=#x", "a=read(x,1),b=read(x,2)"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_late_parent_preserves_nested_object_slots(
    writer: Compiler, fields: str, wrapped: bool
) -> None:
    returns = "return 200,{data=x,info=t}" if wrapped else "return t"
    raw = writer.dump(
        "local make,read=Make,Read; return function(a,b,c) local x=make(); "
        f"local t={{outer={{zero=0,{fields}}}}}; {returns} end"
    )
    chunk = load(raw)
    result = reconstruct(chunk, strict=True)
    assert "{outer = {zero = 0" in result.source
    assert writer.dump(result.source) == raw

    ops = listing(chunk)["functions"][1]["instructions"]
    first_parent, first_child = [op for op in ops if op["name"] == "TDUP"][:2]
    assert (first_parent["pc"], first_parent["d"], first_child["pc"], first_child["d"]) == (
        3,
        3,
        4,
        0,
    )
    native_refs = references(chunk, function="main.0")["functions"][0]["references"]
    assert [
        (row["pc"], row["target"])
        for row in native_refs
        if row["op"] == "TDUP" and row["role"] == "use"
    ][:2] == [(3, "GC3"), (4, "GC0")]

    binary = "".join(f"\\{byte:03d}" for byte in raw)
    harness = f"""
local x, log, value = {{7, 8}}
function Make() log = log .. "M"; return x end
function Read(t, i)
  assert(t == x)
  log = log .. i
  if i == 1 then return value, 99 end
  return false, 99
end
local original = assert(loadstring("{binary}"))()
local recovered = (function() {result.source} end)()
for _, input in ipairs({{0, false, "__nil"}}) do
  if input == "__nil" then value = nil else value = input end
  for _, f in ipairs({{original,recovered}}) do
    log = ""
    local first, t = f()
    if {str(wrapped).lower()} then
      assert(first == 200 and t.data == x)
      t = t.info
    else
      assert(t == nil)
      t = first
    end
    assert(t.outer.zero == 0)
    if {str(fields.startswith("a=read")).lower()} then
      assert(log == "M12" and t.outer.a == value and t.outer.b == false)
    else
      assert(log == "M" and t.outer.a == 2 and t.outer.b == 2)
    end
  end
end
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")


@pytest.mark.parametrize(
    "consumer",
    [
        "for k,v in pairs(t.outer) do consume(k,v) end; return t",
        "local alias=t; for k,v in pairs(alias.outer) do consume(k,v) end; return t",
        "local h={info=t}; for k,v in pairs(h.info.outer) do consume(k,v) end; return h",
        "report(t); return t",
    ],
)
def test_late_parent_keeps_observed_child_stores(writer: Compiler, consumer: str) -> None:
    raw = writer.dump("local x=get(); local t={outer={zero=0,a=#x,b=#x}}; " + consumer)
    chunk = load(raw)
    result = reconstruct(chunk, strict=True)
    assert ".outer =" in result.source
    assert compare_chunks(chunk, writer.compile(result.source)).passed
    binary = "".join(f"\\{byte:03d}" for byte in raw)
    harness = f"""
local log
function get() return {{7, 8}} end
function consume(k, v) log = log .. k .. "=" .. v .. ";" end
function report(t) assert(t.outer.a == 2); log = log .. "reported" end
local original = assert(loadstring("{binary}"))
local recovered = function() {result.source} end
log = ""
original()
local expected = log
log = ""
recovered()
assert(log == expected)
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")


def test_late_parent_keeps_stores_in_live_mode(writer: Compiler) -> None:
    raw = writer.dump("local x=get(); return {outer={zero=0,a=#x,b=#x}}")
    chunk = load(raw)
    literal = reconstruct(chunk, strict=True)
    live = reconstruct(chunk, jit_live_tables=True, strict=True)
    assert ".outer =" in live.source and ".outer =" not in literal.source
    for rec in (literal, live):
        assert any(d.code == "template-nesting" for d in rec.diagnostics)
    pair = prepare(raw, "main", module=True, jit_live_tables=True)
    assert pair.jit_live_tables and not pair.needs_padding
    assert pair.source == (live.source + "\n").encode()
