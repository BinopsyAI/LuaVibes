"""Verify guarded LuaJIT concatenations in fixed-result predicate calls."""

import pytest
from build_dialects import NATIVE_JIT, OUT
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=NATIVE_JIT)
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    compiler = Compiler("luajit", request.param, mode)
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("local LuaJIT compiler unavailable")
    return compiler


def recover_exact(compiler: Compiler, source: str) -> str:
    original = compiler.compile(source)
    assert original.stripped == (compiler.mode == "strip")
    rebuilt = reconstruct(original, strict=True).source
    assert compare_chunks(original, compiler.compile(rebuilt)).status == "exact"
    if original.stripped:
        assert compiler.dump(source) == compiler.dump(rebuilt)
    return rebuilt


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    "source, expression",
    [
        (
            """return function(a, b)
              if lib.test((b or env.field) .. a .. '.tag') then return a .. '.tag' end
              return a
            end""",
            "if lib.test(",
        ),
        (
            """return function(a, o)
              if not o:test('z') and o:test('prefix' .. (a or 'x')) then
                local first, second = o:test('a')
                return first, second
              end
            end""",
            ':test("prefix" .. (',
        ),
        (
            """return function(a, b, o)
              if o:test('first', (a or env.field) .. b, 'last') and b then return a end
              return b
            end""",
            ':test("first", (',
        ),
        (
            """return function(a, b, o)
              if o.test(o, 'prefix' .. (a or env.field)) then return a end
              return b
            end""",
            ".test(",
        ),
    ],
)
def test_cat_recovers_fixed_predicate(compiler: Compiler, source: str, expression: str) -> None:
    assert expression in recover_exact(compiler, source)


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_cat_retains_prior_bindings(compiler: Compiler) -> None:
    source = """return function(a, o)
      local chosen = a or env.field
      local callee = o.test
      if callee(o, 'prefix' .. chosen) then return chosen end
      return a
    end"""
    rebuilt = recover_exact(compiler, source)
    assert rebuilt.count("local ") == 2
    assert ":test(" not in rebuilt
    assert rebuilt.index(" or env.field") < rebuilt.index(".test") < rebuilt.index("if ")


LOOKUP_ORDER = """
return function(skip, receiver, first, a, fallback, tail)
  if not skip and receiver():pick(first() .. (a or fallback()), (tail())) then
    return "taken", nil
  end
  return "skip", nil
end
"""


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_cat_predicate_preserves_lookup_and_operand_order(compiler: Compiler) -> None:
    rebuilt = recover_exact(compiler, LOOKUP_ORDER)
    assert ":pick(" in rebuilt
    harness = """
for mode = 1, 3 do
  local events = {}
  local function log(s) events[#events + 1] = s end
  local actual
  local receiver_value
  actual = setmetatable({}, {__index = function(self, key)
    assert(self == actual and key == "pick")
    log("lookup")
    return function(passed, ...)
      assert(passed == actual and select("#", ...) == 2)
      local joined, tail = ...
      assert(joined == (mode == 2 and "left/right" or "left/fallback") and tail == "tail")
      log("method")
      return true, false
    end
  end})
  receiver_value = actual
  local function receiver() log("receiver"); return receiver_value end
  local function first()
    log("first")
    receiver_value = {}
    rawset(actual, "pick", function() error("method was read twice") end)
    return setmetatable({}, {__concat = function(_, right)
      log("concat")
      return "left/" .. right
    end})
  end
  local function fallback() log("fallback"); return "fallback", "extra" end
  local function tail() log("tail"); return "tail" end
  local function check(...)
    assert(select("#", ...) == 2)
    local selected, second = ...
    assert(selected == (mode == 1 and "skip" or "taken") and second == nil)
  end
  local a = mode == 2 and "right" or false
  check(run(mode == 1, receiver, first, a, fallback, tail))
  local expected = ({
    "",
    "receiver,lookup,first,concat,tail,method",
    "receiver,lookup,first,fallback,concat,tail,method",
  })[mode]
  assert(table.concat(events, ",") == expected)
end
"""
    engine = OUT / compiler.release / "luajit"
    for source in (LOOKUP_ORDER, rebuilt):
        program = "local run = (function()\n" + source + "\nend)()\n" + harness
        assert execute([str(engine), "-joff", "-"], program.encode()) == (b"", b"")
