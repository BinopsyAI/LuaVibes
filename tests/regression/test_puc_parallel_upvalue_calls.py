"""The Lua 5.1 parser encounters assignment destinations before the two call operands."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(scope="module")
def compiler():
    stock = Compiler("target", RELEASES["5.1"][0], "strip")
    try:
        stock.provenance()
    except FileNotFoundError:
        pytest.skip("optional Lua 5.1 compiler unavailable")
    return stock


def rebuild(compiler, source):
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True).source
    comparison = compare_chunks(original, compiler.compile(recovered))
    assert comparison.status == "exact", (recovered, comparison.details)
    return recovered


def program(body):
    return (
        "local a,b,adapt,fallback=...\n"
        "return function(self,x,y)\n"
        f"  {body}\n"
        "end, function() return a,b end\n"
    )


@pytest.mark.parametrize(
    "body, recovered_assignment",
    (
        ("a,b=adapt(x),adapt(y)", "r0, r1 = r2(arg2), r2(arg3)"),
        ("a,b=adapt(x),adapt(y or 1)", "r0, r1 = r2(arg2), r2(arg3 or 1)"),
        ("a,b=adapt(x),fallback(y)", "r0, r1 = r2(arg2), r3(arg3)"),
        (
            "a,b=adapt(x or fallback()),adapt(y or fallback())",
            "r0, r1 = r2(arg2 or r3()), r2(arg3 or r3())",
        ),
        ("if self then a,b=adapt(x),adapt(y or 1) end", "r0, r1 = r2(arg2), r2(arg3 or 1)"),
    ),
)
def test_parallel_call_results(compiler, body, recovered_assignment):
    recovered = rebuild(compiler, program(body))
    assert recovered_assignment in recovered


def test_reported_three_capture_reproducer(compiler):
    recovered = rebuild(
        compiler,
        "local a,b,adapt=...;return function(self,x,y) a,b=adapt(x),adapt(y or 1) end",
    )
    assert "r0, r1 = r2(arg2), r2(arg3 or 1)" in recovered


@pytest.mark.parametrize(
    "body, parallel_writes",
    (
        ("local x1,y1=adapt(x),adapt(y or 1); b=y1; a=x1", 0),
        ("local x1,y1=adapt(x),adapt(y or fallback()); b=y1; a=x1; return x1,y1", 0),
        (
            "a,b=adapt(x),adapt(y or 1); local x1,y1=adapt(x),adapt(y); b=y1; a=x1; return x1,y1",
            1,
        ),
    ),
)
def test_preserve_separate_local_initializers(compiler, body, parallel_writes):
    recovered = rebuild(compiler, program(body))
    assert recovered.count("r0, r1 = ") == parallel_writes
    assert "  r1 = r4\n  r0 = r3" in recovered


RUNTIME = """
local run, read
local trace = {}
local function record(label)
  local a, b = read()
  trace[#trace + 1] = tostring(label) .. ":" .. tostring(a) .. "," .. tostring(b)
end
local function adapt(...)
  assert(select("#", ...) == 1)
  local v = ...
  record(v)
  if v == "outer" then
    local first, second = run(nil, "inner", false)
    assert(first == "inner" and second == "fallback")
  end
  return v, nil, "extra result"
end
local function fallback()
  record("fallback()")
  return "fallback", nil, "extra argument"
end
run, read = make("initial-a", "initial-b", adapt, fallback)
local function pack(...)
  return {n=select("#", ...), ...}
end
local first = pack(run(nil, nil, false))
assert(first.n == 2 and first[1] == nil and first[2] == "fallback" and first[3] == nil)
local second = pack(run(nil, "outer", "present"))
assert(second.n == 2 and second[1] == "outer" and second[2] == "present" and second[3] == nil)
assert(table.concat(trace, "|") ==
  "nil:initial-a,initial-b|fallback():initial-a,initial-b|fallback:initial-a,initial-b|" ..
  "outer:nil,fallback|inner:nil,fallback|fallback():nil,fallback|fallback:nil,fallback|" ..
  "present:inner,fallback")
"""


@pytest.mark.parametrize(
    "assignment",
    (
        "a,b=adapt(x),adapt(y or fallback()); return a,b",
        "local x1,y1=adapt(x),adapt(y or fallback()); b=y1; a=x1; return x1,y1",
    ),
)
def test_results_holes_lazy_fallback_and_reentry(compiler, assignment):
    source = program(assignment)
    recovered = rebuild(compiler, source)
    for snippet in (source, recovered):
        script = "local function make(...)\n" + snippet + "\nend\n" + RUNTIME
        assert execute(runtime(compiler), script.encode()) == (b"", b"")
