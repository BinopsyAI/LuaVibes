"""Fold LuaJIT method receivers after their short-circuit join."""

import pytest
from build_dialects import NATIVE_JIT, OUT
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.mark.parametrize("version", NATIVE_JIT)
@pytest.mark.parametrize(
    "body",
    (
        "return tonumber((registry.lookup('x') or ''):match('y')) or 'fallback'",
        "return tonumber(((registry.lookup('x') or ''):match('y')))",
        "return pick(prefix(), (registry.lookup('x') or ''):match('y', start()))",
        "return prefix(), (registry.lookup('x') or ''):match('y', start())",
        "return tonumber((registry.lookup('x') and fallback()):match('y'))",
        "return tonumber((registry.lookup('x') or ''):match('y'):match('z'))",
        "local r = registry.lookup('x') or ''; return tonumber(r:match('y')), r",
        "local r = registry.lookup('x') or ''; observe(r); return tonumber(r:match('y'))",
        "local r = registry.lookup('x') or ''; local function save() return r end; "
        "observe(save); return tonumber(r:match('y')), save",
        "local f = tonumber; local r = registry.lookup('x') or ''; "
        "mutate(); return f(r:match('y'))",
    ),
)
def test_joined_method_receiver_recompiles_exactly(version: str, body: str) -> None:
    compiler = Compiler("luajit", version, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    original = compiler.compile(f"return function() {body} end")
    rebuilt = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(rebuilt.source)).status == "exact"


def test_method_preserves_callee_lookup_and_open_results() -> None:
    engine = OUT / "luajit-fr1" / "luajit"
    if not engine.is_file():
        pytest.skip("optional interpreter unavailable")
    source = """return function()
  return accept((lookup() or fallback()):method(argument())) or alternative()
end"""
    compiler = Compiler("luajit", "luajit-fr1", "strip")
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(rebuilt.source)).status == "exact"
    harness = """
local function report(...)
  print(select("#", ...), ...)
end
local function target(label)
  return setmetatable({}, {__index = function(_, name)
    print("index", label, name)
    return function(_, ...)
      print("method", select("#", ...), ...)
      return false, nil, 17
    end
  end})
end
local mode
function lookup()
  print("lookup")
  rawset(_G, "accept", function() error("callee was read after the receiver") end)
  if mode == 1 then return nil end
  if mode == 2 then return false end
  return target("truthy")
end
function fallback() print("fallback"); return target("fallback") end
function argument() print("argument"); return 4, nil end
function alternative() print("alternative"); return "done" end
setmetatable(_G, {__index = function(_, key)
  assert(key == "accept")
  print("callee")
  return function(...)
    report(...)
    return mode == 3 and 0 or false
  end
end})
for i = 1, 3 do
  rawset(_G, "accept", nil)
  mode = i
  print(run())
end
"""
    expected = (
        b"callee\nlookup\nfallback\nindex\tfallback\tmethod\nargument\n"
        b"method\t2\t4\tnil\n3\tfalse\tnil\t17\nalternative\ndone\n"
    ) * 2 + (
        b"callee\nlookup\nindex\ttruthy\tmethod\nargument\n"
        b"method\t2\t4\tnil\n3\tfalse\tnil\t17\n0\n"
    )
    for text in source, rebuilt.source:
        data = ("local run = (function()\n" + text + "\nend)()\n" + harness).encode()
        assert execute([str(engine), "-"], data) == (expected, b"")
