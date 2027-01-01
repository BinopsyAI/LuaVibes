"""Recover Lua 5.1 TESTSET operands across a single-instruction guard exit."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.mark.parametrize(
    ("body", "checks"),
    [
        (
            'x = lib.get(x) or "default"; if not x then return end; return lib.more(x) or nil',
            'assert(f(false) == "default")',
        ),
        (
            "x = lib.get(x) or false; if not x then return end; return lib.more(x) or nil",
            'assert(select("#", f(false)) == 0)',
        ),
        (
            "while active() do x = lib.get(x) or false; if not x then break end; x = lib.more(x) end; return x",
            "assert(f(false) == false)",
        ),
        (
            'local saved = lib.get(x); x = saved or "default"; if not x then return end; return lib.more(x) or nil',
            'assert(f(false) == "default")',
        ),
        (
            'local saved = lib.get(x); x = saved or "default"; if x then return saved end; return false',
            "assert(f(false) == false)",
        ),
        (
            "local saved = lib.get(x); x = saved or false; if not x then return saved end; return lib.more(x) or nil",
            "assert(f(false) == false)",
        ),
        (
            """
          local function observe() return x end
          local saved = lib.get(x, observe)
          x = saved or "default"
          if not x then return end
          return lib.more(x, observe) or nil
         """,
            'assert(f(false) == "default" and saved_observer() == "default")',
        ),
        (
            """
          local function observe() return x end
          x = lib.get(x, observe) or false
          if not x then return end
          return lib.more(x, observe) or nil
         """,
            'assert(select("#", f(false)) == 0 and saved_observer() == false)',
        ),
    ],
)
def test_guarded_operand(body, checks):
    compiler = Compiler("puc", "5.1.5", "strip")
    source = f"return function(x) {body} end"
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True).source
    assert compare_chunks(original, compiler.compile(rebuilt)).status == "exact"

    harness = """
local runs = 0
function active()
  runs = runs + 1
  return runs == 1
end
lib = {
  get = function(x, observe)
    if observe then assert(observe() == x); saved_observer = observe end
    print("get", x)
    return x
  end,
  more = function(x, observe)
    if observe then assert(observe() == x) end
    print("more", x)
    return x
  end
}
local f = (function() SOURCE end)()
CHECKS
assert(f(true) == true)
"""
    vm = runtime(compiler)
    template = harness.replace("CHECKS", checks)
    before = execute(vm, template.replace("SOURCE", source).encode())
    assert before[0].startswith(b"get\tfalse")
    assert execute(vm, template.replace("SOURCE", rebuilt).encode()) == before
