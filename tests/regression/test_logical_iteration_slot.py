"""Recover a private TESTSET operand across a lower table allocation."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=["luajit-v2.0", "luajit-v2.1"])
def compiler(request):
    writer = Compiler("luajit", request.param, "strip")
    try:
        writer.provenance()
    except FileNotFoundError:
        pytest.skip("optional LuaJIT compiler")
    return writer


def check_round_trip(compiler, source, harness):
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True).source
    assert compare_chunks(original, compiler.compile(recovered)).status == "exact"
    vm = runtime(compiler)
    before = execute(vm, harness.replace("SOURCE", source).encode())
    assert execute(vm, harness.replace("SOURCE", recovered).encode()) == before
    return recovered


def test_call_result_then_constructor_and_iteration(compiler):
    source = """
local handle = ...
return function(path, filter, a, b)
  local list, out = nil
  list = lookup.get(path) or {}
  out = {}
  for _, v in pairs(list) do
    if not filter or filter(v) then
      out[v] = handle(path .. "." .. v, a, b)
    end
  end
  return out
end
"""
    harness = """
local trace = {}
lookup = { get = function(path)
  trace[#trace + 1] = path
  if path == "root" then return { "yes", "no" } end
  return false
end }
local f = (function(...)
SOURCE
end)(function(path, a, b)
  trace[#trace + 1] = path
  return a + b
end)
local out = f("root", function(v) return v == "yes" end, 3, 4)
assert(out.yes == 7 and out.no == nil)
assert(next(f("empty", nil, 0, 0)) == nil)
assert(table.concat(trace, ",") == "root,root.yes,empty")
print(table.concat(trace, ","))
"""
    assert "= lookup.get(arg1) or {}" in check_round_trip(compiler, source, harness)


@pytest.mark.parametrize("operator", ["and", "or"])
@pytest.mark.parametrize("constructor", ["{}", "{5}"])
def test_private_operand(compiler, operator, constructor):
    source = f"""
return function(input)
  local a, b = nil
  a = fetch(input) {operator} fallback()
  b = {constructor}
  return inspect(a, b)
end
"""
    harness = """
local calls = {}
function fetch(value) calls[#calls + 1] = "fetch"; return value, 99 end
function fallback() calls[#calls + 1] = "fallback"; return "fallback" end
function inspect(a, b) return a, b[1] end
local f = (function() SOURCE end)()
for _, value in ipairs({true, false}) do
  local a, b = f(value)
  if a == "fallback" then
    assert(table.concat(calls, ",") == "fetch,fallback")
  else
    assert(a == value and table.concat(calls, ",") == "fetch")
  end
  print(a, b)
  calls = {}
end
"""
    assert f"fetch(arg1) {operator} fallback()" in check_round_trip(compiler, source, harness)


@pytest.mark.parametrize(
    ("tail", "expected_saved"),
    [
        ("return inspect(a, b)", "nil"),
        ("return inspect(a, b, saved)", "value"),
        ("local capture = function() return saved end; return inspect(a, b, capture())", "value"),
    ],
)
def test_persistent_operand(compiler, tail, expected_saved):
    source = f"""
return function(input)
  local a, b = nil
  local saved = fetch(input)
  a = saved or {{}}
  b = {{}}
  {tail}
end
"""
    harness = """
local calls = 0
function fetch(value) calls = calls + 1; return value end
function inspect(a, b, saved) return a, b, saved end
local f = (function() SOURCE end)()
for _, value in ipairs({true, false}) do
  local a, b, saved = f(value)
  assert(saved == EXPECTED and a ~= b)
  if value then assert(a == true) else assert(type(a) == "table") end
  assert(type(b) == "table" and next(b) == nil)
end
assert(calls == 2)
""".replace("EXPECTED", expected_saved)
    assert "local r3 = fetch(arg1)" in check_round_trip(compiler, source, harness)
