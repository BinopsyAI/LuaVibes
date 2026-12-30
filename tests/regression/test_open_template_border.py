"""Preserve LuaJIT's dumped table border without closing an open call."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct


@pytest.fixture(params=NATIVE_JIT)
def compiler(request: pytest.FixtureRequest) -> Compiler:
    writer = Compiler("luajit", request.param, "strip")
    try:
        writer.provenance()
    except OSError:
        pytest.skip("optional LuaJIT compiler")
    return writer


def test_open_template_preserves_serialized_border(compiler: Compiler) -> None:
    source = """
return function(a,b,p,q,observe)
  return observe(17, {"left", a, "right", b, p(), q()})
end
"""
    chunk = compiler.compile(source)
    result = reconstruct(chunk, function="main.0")
    native = listing(chunk)["functions"][1]["instructions"]
    tdup = next(op["pc"] for op in native if op["name"] == "TDUP")
    assert "[5] = nil" in result.source
    assert [(d.function, d.pc) for d in result.diagnostics if d.code == "open-template-border"] == [
        ("main.0", tdup)
    ]
    result.require_strict()
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
    assert result.source_map
    assert any(
        "[5] = nil" in text and row["start_pc"] <= tdup <= row["end_pc"]
        for text, row in zip(result.source.splitlines(), result.source_map["lines"], strict=True)
    )

    # Only the synthetic functions above execute. The original's template
    # has gone through the dump writer, while the recovered text is live.
    harness = f"""
local original = assert(loadstring(string.dump((function() {source} end)())))
local recovered = (function() {result.source} end)()
local function trial(f, a, b, tail)
  local order = ""
  local function p() order = order .. "p"; return nil end
  local function q() order = order .. "q"; return unpack(tail,1,tail.n) end
  local function observe(tag, t)
    assert(tag == 17 and t[1] == "left" and t[3] == "right")
    assert(t[2] == a and t[4] == b and t[5] == nil)
    for i=1,tail.n do assert(t[5+i] == tail[i]) end
    return #t
  end
  local border = f(a,b,p,q,observe)
  assert(order == "pq")
  return border
end
assert(trial(original,nil,nil,{{n=1}}) == 1)
assert(trial(recovered,nil,nil,{{n=1}}) == 1)
local tails = {{{{n=0}}, {{n=1}}, {{n=2,[2]=18}}, {{n=3,[1]=19,[3]=20}}}}
for _,tail in ipairs(tails) do
  for _,a in ipairs({{false,2}}) do
    for _,b in ipairs({{false,4}}) do
      assert(trial(original,a or nil,b or nil,tail) == trial(recovered,a or nil,b or nil,tail))
    end
  end
end
"""
    assert execute(runtime(compiler), harness.encode()) == (b"", b"")


@pytest.mark.parametrize("fixed", ["p", "p()", "p.value"])
@pytest.mark.parametrize("tail", ["q()", "..."])
def test_open_template_preserves_fixed_expression_and_tail(
    compiler: Compiler, fixed: str, tail: str
) -> None:
    source = f"""return function(a,b,p,q,...)
  return #{{"left", a, "right", b, {fixed}, {tail}}}
end"""
    chunk = compiler.compile(source)
    result = reconstruct(chunk, function="main.0")
    assert "[5] = nil" in result.source
    assert any(d.code == "open-template-border" for d in result.diagnostics)
    result.require_strict()
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"

    init = {"p": "nil", "p()": "function() return nil end", "p.value": "{}"}[fixed]
    harness = f"""
local original = assert(loadstring(string.dump((function() {source} end)())))
local recovered = (function() {result.source} end)()
local p = {init}
local function trial(f, a, b, values, count)
  local function tail() return unpack(values, 1, count) end
  return f(a, b, p, tail, tail())
end
assert(trial(original, nil, nil, {{}}, 1) == 1)
assert(trial(recovered, nil, nil, {{}}, 1) == 1)
local values = {{[2] = 8, [4] = 13}}
for count = 0, 8 do
  for _, a in ipairs({{false, 2}}) do
    for _, b in ipairs({{false, 4}}) do
      assert(trial(original, a or nil, b or nil, values, count) ==
        trial(recovered, a or nil, b or nil, values, count))
    end
  end
end
"""
    assert execute(runtime(compiler), harness.encode()) == (b"", b"")


@pytest.mark.parametrize(
    "fields",
    [
        '"left", a, "right", b, p(), (q())',
        '"left", "middle", "right", b, p(), q()',
        '"left", a, "right", b, p(), a, b, q()',
        '"left", a, "right", b, p(), named=1, q()',
        '"left", a, "right", b, q()',
    ],
)
def test_open_template_border_requires_matching_evidence(compiler: Compiler, fields: str) -> None:
    chunk = compiler.compile(f"return function(a,b,p,q,...) return {{{fields}}} end")
    result = reconstruct(chunk, function="main.0")
    assert not any(d.code == "open-template-border" for d in result.diagnostics)


@pytest.mark.parametrize(
    ("prefix", "fields", "order"),
    [
        ("local alias = p", "alias(), (alias())", "pp"),
        ("", "obj.value, (obj:tail())", "xq"),
        ("", "obj.value, (...)", "x"),
    ],
)
def test_closed_template_preserves_indexed_fields(
    compiler: Compiler, prefix: str, fields: str, order: str
) -> None:
    left = "stored left field with a long literal"
    right = "stored right field with a long literal"
    source = f"""
return function(active,a,b,p,obj,observe,...)
  {prefix}
  if active then
    return observe({{"{left}", a, "{right}", b, {fields}}})
  else
    return -1
  end
end
"""
    chunk = compiler.compile(source)
    result = reconstruct(chunk, function="main.0")
    ops = listing(chunk)["functions"][1]["instructions"]
    tdup = next(op["pc"] for op in ops if op["name"] == "TDUP")
    assert [d.pc for d in result.diagnostics if d.code == "closed-template-border"] == [tdup]
    result.require_strict()
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
    assert result.source_map
    rows = list(zip(result.source.splitlines(), result.source_map["lines"], strict=True))
    for slot in (4, 5, 6):
        store = next(op["pc"] for op in ops if op["name"] == "TSETB" and op["c"] == slot)
        assert any(
            f"[{slot}] = " in text and row["start_pc"] <= store <= row["end_pc"]
            for text, row in rows
        )

    harness = f"""
local original = assert(loadstring(string.dump((function() {source} end)())))
local recovered = (function() {result.source} end)()
local expected_order = "{order}"
local function trial(f, active, a, b, x, y)
  local order = ""
  local function p()
    order = order .. "p"
    if order == "p" then return x, 99 end
    return y, 99
  end
  local obj = setmetatable({{}}, {{__index=function(self, key)
    if key == "value" then order = order .. "x"; return x end
    assert(key == "tail")
    return function(receiver)
      assert(receiver == self)
      order = order .. "q"
      return y, 99
    end
  end}})
  local function observe(t)
    assert(t[1] == "{left}" and t[2] == a and t[3] == "{right}")
    assert(t[4] == b and t[5] == x and t[6] == y and t[7] == nil)
    return #t
  end
  local border = f(active,a,b,p,obj,observe,y,99)
  assert(order == (active and expected_order or ""))
  return border
end
assert(trial(original, true) == 1)
assert(trial(recovered, true) == 1)
assert(trial(recovered, false) == -1)
for vector = 0, 15 do
  local values = {{}}
  for i = 1, 4 do
    if math.floor(vector / 2^(i-1)) % 2 == 1 then values[i] = i end
  end
  assert(trial(original,true,unpack(values,1,4)) ==
    trial(recovered,true,unpack(values,1,4)))
end
"""
    assert execute(runtime(compiler), harness.encode()) == (b"", b"")


@pytest.mark.parametrize("extra", ["", ", get(6)"])
@pytest.mark.parametrize("tail", ["...", "send(...)"])
def test_reservation_precedes_non_nil_values_and_survives_nil_tails(
    compiler: Compiler, extra: str, tail: str
) -> None:
    source = f"""
return function(a, b, get, send, ...)
  return {{1, a, 3, b, get(5){extra}, {tail}}}
end"""
    chunk = compiler.compile(source)
    result = reconstruct(chunk, function="main.0", strict=True)
    assert result.source.index("[5] = nil") < result.source.index("(5)")
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
    n = 5 + int(bool(extra))
    harness = f"""
local original = assert(loadstring(string.dump((function() {source} end)())))
local restored = (function() {result.source} end)()
local function check(fn, mask, count)
  local at = 4
  local function get(i)
    assert(i == at + 1)
    at = i
    if bit.band(mask, bit.lshift(1, i - 3)) ~= 0 then return i, "discard" end
  end
  local function send(...) assert(at == {n}); return ... end
  local args = {{[1] = false, [3] = 11, [7] = 15}}
  local t = fn(bit.band(mask, 1) > 0 and 2 or nil, bit.band(mask, 2) > 0 and 4 or nil,
               get, send, unpack(args, 1, count))
  assert(at == {n})
  for i = 5, at do
    local expected = bit.band(mask, bit.lshift(1, i - 3)) ~= 0 and i or nil
    assert(t[i] == expected)
  end
  for i = 1, count do assert(t[at+i] == args[i]) end
  return #t
end
for mask = 0, 15 do
  for count = 0, 10 do assert(check(original, mask, count) == check(restored, mask, count)) end
end
"""
    assert execute(runtime(compiler), harness.encode()) == (b"", b"")
