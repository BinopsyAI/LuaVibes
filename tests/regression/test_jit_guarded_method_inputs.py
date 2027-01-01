"""Check fixed LuaJIT method calls whose arguments cross lazy joins."""

import pytest
from build_dialects import NATIVE_JIT, OUT
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

LOOKUP_ORDER = """
return function(receiver, first, second, fallback)
  local selected = receiver():pick("tag", first() or fallback("first"),
    second() and fallback("second"))
  return selected, nil
end
"""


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
    return rebuilt


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    "source, method",
    [
        (
            """local t = {}
            t.out = lib:format("name", tonumber(get("x")) or 0, tonumber(get("y")) or 0)
            return t""",
            "format",
        ),
        (
            """return function(o, d, f)
              local t = d.x or {}
              local a = o:pick(t.y or {}) or {}
              local k = f(a, o)
              return k, nil
            end""",
            "pick",
        ),
        (
            """local t = {}
            t.out = lib:format("first", a and 1 or 2, "middle", b and 3 or 4, "last")
            return t""",
            "format",
        ),
        (
            """local t = {}
            t.out = (lib or alternate()):format(a or 0, b or 0)
            return t""",
            "format",
        ),
        (
            """local result = (receiver() or alternative()):pick(a or 0, b or 0) or false
            return result, nil""",
            "pick",
        ),
        (
            """return function(o, a, b)
              local first, second = o:pick(a() or 1, b() or 2)
              return second, first
            end""",
            "pick",
        ),
        (
            """return function(o, a, b)
              o:pick(a() or 1, b() or 2)
            end""",
            "pick",
        ),
    ],
)
def test_fixed_method_has_one_ordered_argument_window(
    compiler: Compiler, source: str, method: str
) -> None:
    assert f":{method}(" in recover_exact(compiler, source)


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    "source",
    [
        """return function(o, a, b)
          local selected = o.pick(o, a() or 1, b() or 2)
          return selected, nil
        end""",
        """return function(o, a, b, other)
          local selected = o.pick(other, a() or 1, b() or 2)
          return selected, nil
        end""",
        """return function(o, a, b)
          local saved = o
          local method = o.pick
          local x = a() or 1
          local y = b() or 2
          local selected = method(saved, x, y)
          return selected, x, y
        end""",
    ],
)
def test_ordinary_call_does_not_claim_method_syntax(compiler: Compiler, source: str) -> None:
    assert ":pick(" not in recover_exact(compiler, source)


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_fixed_method_preserves_lookup_order_laziness_and_result_count(compiler: Compiler) -> None:
    rebuilt = recover_exact(compiler, LOOKUP_ORDER)
    assert ":pick(" in rebuilt
    harness = """
for mode = 1, 2 do
  local events = {}
  local function log(s) events[#events + 1] = s end
  local borrowed = {}
  local obj
  obj = setmetatable({}, {__index = function(self, key)
    assert(self == obj and key == "pick")
    log("lookup")
    return function(passed, ...)
      assert(passed == obj and select("#", ...) == 3)
      local tag, first, second = ...
      assert(tag == "tag")
      if mode == 1 then
        assert(first == "first" and second == false)
      else
        assert(first == 0 and second == "second")
      end
      log("method")
      return "result", borrowed
    end
  end})
  local function receiver() log("receiver"); return obj end
  local function first()
    log("first")
    rawset(obj, "pick", function() error("method was read twice") end)
    if mode == 1 then return false end
    return 0
  end
  local function second() log("second"); return mode == 2 end
  local function fallback(which) log("fallback " .. which); return which, borrowed end
  local function check(...)
    assert(select("#", ...) == 2)
    local first, second = ...
    assert(first == "result" and second == nil)
  end
  check(run(receiver, first, second, fallback))
  local expected = mode == 1 and "receiver,lookup,first,fallback first,second,method"
    or "receiver,lookup,first,second,fallback second,method"
  assert(table.concat(events, ",") == expected)
end
"""
    engine = OUT / compiler.release / "luajit"
    for text in LOOKUP_ORDER, rebuilt:
        program = "local run = (function()\n" + text + "\nend)()\n" + harness
        assert execute([str(engine), "-joff", "-"], program.encode()) == (b"", b"")
