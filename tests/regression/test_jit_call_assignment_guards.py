"""Recover LuaJIT fallback operands released before a lower-slot comparison."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

DRIVER = """
local source = io.read("*a")
for _, value in ipairs({"x", "y", false}) do
  local events = {}
  local function event(name)
    events[#events + 1] = name
  end
  local env = {
    lib = setmetatable({}, {__index = function(_, key)
      event(key)
      return function(name)
        event(name)
        return value, "extra"
      end
    end}),
    k = setmetatable({}, {__concat = function(left)
      event(left)
      return left .. "key"
    end}),
    t = setmetatable({}, {__index = function(_, key)
      event(key)
      return value
    end}),
    print = event,
  }
  local a, b, c = setfenv(assert(loadstring(source)), env)()
  print(a, b, c, table.concat(events, ","))
end
"""


@pytest.mark.parametrize("release", NATIVE_JIT)
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize(
    ("operand", "events"),
    [('lib.get("name")', b"get,name"), ('t["p"..k]', b"p,pkey")],
    ids=["call", "computed-index"],
)
@pytest.mark.parametrize("saved", [False, True], ids=["inline", "saved"])
def test_fallback_before_comparison(
    release: str, mode: str, operand: str, events: bytes, saved: bool
) -> None:
    compiler = Compiler("luajit", release, mode)
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"Optional compiler unavailable for {compiler.name}")
    assignment = f"local saved = {operand}; a = saved or 'd'" if saved else f"a = {operand} or 'd'"
    source = f"""
      local a,b,c
      {assignment}
      if a=="x" then b="X" elseif a=="y" then b="Y" else b="Z" end
      print(b)
      return a,b,c
    """
    chunk = compiler.compile(source)
    result = reconstruct(chunk, strict=True)
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
    assert result.source.count("local ") == 1 + saved

    command = [*runtime(compiler)[:-1], "-e", DRIVER]
    expected = b"".join(
        a + b"\t" + b + b"\tnil\t" + events + b"," + b + b"\n"
        for a, b in [(b"x", b"X"), (b"y", b"Y"), (b"d", b"Z")]
    )
    assert execute(command, source.encode()) == (expected, b"")
    assert execute(command, result.source.encode()) == (expected, b"")
