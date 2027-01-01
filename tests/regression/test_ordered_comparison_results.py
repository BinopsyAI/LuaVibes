"""Exercise the source order of short-circuit operands feeding a comparison."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=[("puc", "5.1.5"), ("lnum", "lnum32"), ("puc", "5.4.8")])
def compiler(request, mode):
    target = Compiler(*request.param, mode)
    try:
        target.provenance()
    except (OSError, ValueError):
        pytest.skip(f"optional compiler unavailable for {target.name}")
    return target


def _roundtrip(compiler: Compiler, source: str, setup: str, checks: str) -> str:
    original = compiler.compile(source)
    recovered = reconstruct(original).source
    assert compare_chunks(original, compiler.compile(recovered)).status == "exact", recovered
    command = runtime(compiler)
    for body in (source, recovered):
        program = f"{setup}\nlocal make = function()\n{body}\nend\n{checks}"
        assert execute(command, program.encode()) == (b"", b"")
    return recovered


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    ("operator", "first", "second"),
    [
        (">", "false", "false"),
        (">=", "false", "true"),
        ("<", "true", "false"),
        ("<=", "true", "true"),
    ],
)
def test_comparison_reuses_value_slot(compiler, operator, first, second):
    if compiler.version == "5.1":
        lhs, rhs = "a.score", "b.score"
    else:
        lhs, rhs = "weight(a)", "weight(b)"
    source = f"return function(a,b) return ({lhs} or 0) {operator} ({rhs} or 0) end"
    setup = """
local calls = ""
local function observe(item)
  calls = calls .. item.name
  return item.weight
end
weight = observe
local mt = {__index = function(item, key)
  assert(key == "score")
  return observe(item)
end}
local left = setmetatable({name="L", weight=false}, mt)
local right = setmetatable({name="R", weight=4}, mt)
"""
    checks = f"""
local compare = make()
assert(compare(left, right) == {first})
assert(calls == "LR")
calls, left.weight, right.weight = "", 0, false
assert(compare(left, right) == {second})
assert(calls == "LR")
"""
    recovered = _roundtrip(compiler, source, setup, checks)
    assert f" {operator} " in recovered
    assert "  local " not in recovered


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_negated_comparison_with_captured_fallback(compiler):
    source = """
return function(weight, fallback)
  return function(a,b)
    return not ((weight(a) or fallback(a)) >= (weight(b) or fallback(b)))
  end
end
"""
    setup = """
local calls = ""
local function read(key)
  calls = calls .. key
  if key == "R" then return 0 end
  return false
end
local function substitute(key)
  calls = calls .. ":" .. key .. ":"
  return -2
end
"""
    checks = """
local compare = make()(read, substitute)
assert(compare("L", "R"))
assert(calls == "L:L:R")
"""
    recovered = _roundtrip(compiler, source, setup, checks)
    assert "not " in recovered and " >= " in recovered


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("captured", [False, True])
def test_comparison_keeps_earlier_local(compiler, captured):
    setup = """
local calls = ""
weight = function(value, mutate)
  calls = calls .. tostring(value)
  if mutate then mutate() end
  return value
end
"""
    if captured:
        source = """
return function(a,b)
  local saved = weight(a) or 0
  local function replace() saved = 42 end
  return (weight(b, replace) or 0) < saved
end
"""
        expect = "true"
    else:
        source = """
return function(a,b)
  local saved = weight(a) or 0
  return (weight(b) or 0) < saved
end
"""
        expect = "false"
    checks = f"""
local compare = make()
assert(compare(1, 2) == {expect})
assert(calls == "12")
"""
    recovered = _roundtrip(compiler, source, setup, checks)
    assert "  local " in recovered and " < " in recovered


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_materialized_comparison_captures_its_result(compiler):
    source = """
return function(a,b)
  local result = (weight(a) or 0) >= (weight(b) or 0)
  return function() return result end
end
"""
    setup = "weight = function(n) return n end"
    checks = """
local compare = make()
local first, second = compare(0, 1), compare(2, 2)
assert(not first() and second())
"""
    _roundtrip(compiler, source, setup, checks)


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_comparison_can_overwrite_existing_local(compiler, mode):
    source = """
return function(a,b)
  local saved = weight(a) or 0
  saved = (weight(b) or 0) < saved
  return saved
end
"""
    setup = """
local calls = ""
weight = function(n)
  calls = calls .. tostring(n)
  return n
end
"""
    checks = """
local compare = make()
assert(compare(2, 1))
assert(calls == "21")
"""
    recovered = _roundtrip(compiler, source, setup, checks)
    # A stripped 5.1 return can have the same bytecode as a fresh comparison.
    if mode == "debug" or compiler.version != "5.1":
        assert "  local " in recovered and " < " in recovered
