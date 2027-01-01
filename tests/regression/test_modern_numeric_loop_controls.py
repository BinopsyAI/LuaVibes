"""Keep short-circuit numeric-for operands in their native control slots."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, listing, reconstruct


@pytest.fixture(params=("5.4", "5.5"))
def version(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture(params=("strip", "debug"))
def compiler(version: str, request: pytest.FixtureRequest) -> Compiler:
    writer = Compiler("target", RELEASES[version][0], request.param)
    try:
        writer.provenance()
    except FileNotFoundError:
        pytest.skip(f"optional Lua {version} compiler unavailable")
    return writer


def test_optional_numeric_loop_limit(compiler: Compiler) -> None:
    source = """
local take, wait = ...
return function(a, b, count)
  local value, err
  for i = 1, count or 12 do
    value, err = take(a, b)
    if value then return value end
    wait(1)
  end
  return nil, err
end
"""
    original = compiler.compile(source)
    ops = listing(original)["functions"][1]["instructions"]
    prep = next(i for i, op in enumerate(ops) if op["name"] == "FORPREP")
    assert [(op["name"], op["a"]) for op in ops[prep - 5 : prep + 1] if op["name"] != "JMP"] == [
        ("LOADI", 5),
        ("TESTSET", 6),
        ("LOADI", 6),
        ("LOADI", 7),
        ("FORPREP", 5),
    ]
    assert any(op["name"] == "FORLOOP" and op["a"] == 5 for op in ops[prep + 1 :])
    recovered = reconstruct(original, strict=True)
    assert not recovered.generated_functions
    assert any(" or 12 do" in line and " = 1, " in line for line in recovered.source.splitlines())
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"


@pytest.mark.parametrize(
    ("header", "expected"),
    (
        (
            "start(), (n and m) or fallback(), stride()",
            ('"start,step,1,2"', '"start,fallback,step,1,2,3"', '"start,step"'),
        ),
        (
            "n or start(), m or fallback(), stride()",
            ('"step,1,2"', '"start,fallback,step,1,2,3"', '"step"'),
        ),
        (
            "start(), m or fallback(), n or stride()",
            ('"start,1,2"', '"start,fallback,step,1,2,3"', '"start"'),
        ),
    ),
)
def test_numeric_loop_evaluates_controls_in_order(
    compiler: Compiler, header: str, expected: tuple[str, ...]
) -> None:
    source = f"""
local start, fallback, stride, sink = ...
return function(n, m)
  for i = {header} do
    sink(function() return i end)
  end
end
"""
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True)
    assert " or " in next(line for line in recovered.source.splitlines() if "for " in line)
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    harness = """
local traces, captures = {}, {}
local function event(name, value)
  return function()
    traces[#traces + 1] = name
    return value, 99
  end
end
local function sink(read) captures[#captures + 1] = read end
local fn = (function(...)
SOURCE
end)(event("start", 1), event("fallback", 3), event("step", 1), sink)
local function check(n, m, expected)
  traces, captures = {}, {}
  fn(n, m)
  for _, read in ipairs(captures) do traces[#traces + 1] = read() end
  assert(table.concat(traces, ",") == expected, table.concat(traces, ","))
end
check(1, 2, EXPECTED1)
check(false, nil, EXPECTED2)
check(1, 0, EXPECTED3)
"""
    for index, trace in enumerate(expected, 1):
        harness = harness.replace(f"EXPECTED{index}", trace)
    vm = runtime(compiler)
    assert execute(vm, harness.replace("SOURCE", source).encode()) == execute(
        vm, harness.replace("SOURCE", recovered.source).encode()
    )


@pytest.mark.parametrize("limit", ("saved", "saved or fallback()"))
def test_saved_limit_remains_a_captured_local(compiler: Compiler, limit: str) -> None:
    source = f"""
local fallback, sink = ...
return function(n)
  local saved = n or fallback()
  for i = 1, {limit} do
    sink(function() return saved, i end)
  end
  return saved
end
"""
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True)
    assert any(
        line.lstrip().startswith("local ") and " or " in line
        for line in recovered.source.splitlines()
    )
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"


def test_generic_for_keeps_its_existing_recovery(compiler: Compiler) -> None:
    source = """
return function(next_item, state)
  for k, v in next_item, state do
    state[k] = v
  end
end
"""
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True)
    assert " in " in recovered.source
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"


def test_lua53_keeps_regular_numeric_loop() -> None:
    writer = Compiler("target", RELEASES["5.3"][0], "strip")
    try:
        writer.provenance()
    except FileNotFoundError:
        pytest.skip("optional Lua 5.3 compiler unavailable")
    original = writer.compile("""
return function(n, fallback, sink)
  local limit = n or fallback
  for i = 1, limit do sink(i, limit) end
end
""")
    recovered = reconstruct(original, strict=True)
    assert compare_chunks(original, writer.compile(recovered.source)).status == "exact"
