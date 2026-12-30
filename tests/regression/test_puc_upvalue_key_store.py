"""Keep a computed key before the captured receiver read in PUC Lua stores."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, load, reconstruct, references
from luavibes.analysis import analyze
from luavibes.opcodes.tables import TABLES


@pytest.fixture(params=["5.4.0", "5.4.8", "5.5.0"])
def writer(request: pytest.FixtureRequest) -> Compiler:
    compiler = Compiler("puc", request.param, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional PUC Lua patch compiler")
    return compiler


@pytest.mark.parametrize(
    ("body", "effect"),
    [
        ("t[x.key] = x", "key"),
        ("t[x.key] = {value=x.a}", "key,a"),
        ("t[x.key] = x.a", "key,a"),
        ("if x.flag then t[x.key] = x end", "flag,key"),
        ("if not x.flag then t[x.key] = {value=x.a} end", "flag,key,a"),
    ],
)
def test_key_lookup_precedes_saved_upvalue(writer: Compiler, body: str, effect: str) -> None:
    raw = writer.dump(
        "return function(initial) local t=initial; "
        "local function rebind(value) t=value end; "
        f"local function write(x) {body} end; return write,rebind end"
    )
    chunk = load(raw)
    result = reconstruct(chunk, strict=True)
    assert compare_chunks(chunk, writer.compile(result.source)).status == "exact"
    assert result.source == reconstruct(chunk, source_map=False).source

    path = "main.0.1"
    ops = listing(chunk, function=path)["functions"][0]["instructions"]
    base = next(op for op in ops if op["name"] == "GETUPVAL")
    key = ops[base["pc"] - 2]
    store = next(op for op in ops if op["name"] == "SETTABLE")
    assert key["name"] == "GETFIELD" and key["a"] == base["a"] + 1
    assert (store["a"], store["b"]) == (base["a"], key["a"])
    proto = chunk.main.children[0].children[1]
    ssa = analyze(proto, chunk.version, TABLES[chunk.version], header=chunk.header)
    reads = ssa.reads[store["pc"] - 1]
    assert reads[store["a"]] == ssa.writes[base["pc"] - 1][base["a"]]
    assert reads[store["b"]] == ssa.writes[key["pc"] - 1][key["a"]]
    native_refs = references(chunk, function=path)["functions"][0]["references"]
    assert any(
        row["pc"] == base["pc"] and row["role"] == "read" and row["target"] == "U0"
        for row in native_refs
    )
    assert result.source_map
    assert any(
        row["function"] == path
        and row["kind"] == "assign"
        and row["start_pc"] <= key["pc"] < base["pc"] < store["pc"] <= row["end_pc"]
        for row in result.source_map["lines"]
    )

    binary = "".join(f"\\{byte:03d}" for byte in raw)
    want = str(not body.startswith("if not")).lower()
    harness = f"""
local original = assert(load("{binary}"))()
local recovered = (function() {result.source} end)()
local function exercise(factory, flag, effect)
  local before, chosen, after = {{}}, {{}}, {{}}
  local write, rebind = factory(before)
  local log = {{}}
  local x = setmetatable({{}}, {{__index=function(_, field)
    log[#log+1] = field
    if field == "flag" then return flag end
    if field == "key" then rebind(chosen); return "written" end
    assert(field == "a")
    rebind(after)
    return 42
  end}})
  write(x)
  assert(table.concat(log, ",") == effect)
  assert(next(before) == nil and next(after) == nil)
  if not effect:find("key", 1, true) then
    assert(next(chosen) == nil)
  elseif effect:find(",a", 1, true) then
    if {str("{value=" in body).lower()} then
      assert(chosen.written.value == 42)
    else
      assert(chosen.written == 42)
    end
  else
    assert(chosen.written == x)
  end
end
for _, make in ipairs({{original, recovered}}) do
  exercise(make, {want}, "{effect}")
  if {str(body.startswith("if")).lower()} then exercise(make, not {want}, "flag") end
end
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")


@pytest.mark.parametrize(
    "body", ["local old=t; old[x.key]=x", "t[x.key()]=x", "local k=x.key; t[k]=x", "t[x[x].key]=x"]
)
def test_saved_receiver_and_lower_key_keep_separate_steps(writer: Compiler, body: str) -> None:
    chunk = writer.compile(f"local t=...; return function(x) {body} end")
    result = reconstruct(chunk, strict=True)
    assert compare_chunks(chunk, writer.compile(result.source)).status == "exact"
    assert "local r1 = " in result.source


@pytest.mark.parametrize(
    ("condition", "value"), [('x.kind=="1"', '"1"'), ('"1"==x.kind', '"1"'), ("x.kind~=1", "2")]
)
def test_equality_guard_releases_the_receiver_slot(
    writer: Compiler, condition: str, value: str
) -> None:
    text = f"""
    local t=...
    return function(x)
      if x.key then
        if {condition} then t[x.key]=true end
      end
    end
    """
    original = writer.compile(text)
    result = reconstruct(original, strict=True)
    rebuilt = writer.compile(result.source)
    assert compare_chunks(original, rebuilt).status == "exact"
    assert original.main.children[0].stack == rebuilt.main.children[0].stack == 3
    for src in (text, result.source):
        check = f"""
        local t,log={{}},{{}}
        local fn=(function(...) {src} end)(t)
        fn(setmetatable({{}},{{__index=function(_, k)
          log[#log+1]=k
          if k=="kind" then return {value} end
          return #log
        end}}))
        assert(table.concat(log,",")=="key,kind,key")
        assert(t[1]==nil and t[3]==true)
        """
        assert execute(runtime(writer), check.encode()) == (b"", b"")
