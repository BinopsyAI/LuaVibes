"""Retain updates that use a local below the returned expression window."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

PUC = ("target", "5.1.5")
LNUM = ("lnum", "lnum32")
JIT = ("luajit", "luajit-v2.0")


def compiler(spec, mode):
    result = Compiler(*spec, mode)
    try:
        result.provenance()
    except FileNotFoundError:
        pytest.skip(f"optional {result.release} compiler unavailable")
    return result


def recover_exact(engine, source):
    original = engine.compile(source)
    recovered = reconstruct(original, strict=True).source
    comparison = compare_chunks(original, engine.compile(recovered))
    assert comparison.status == "exact", (recovered, comparison.details)
    return recovered


def run_examples(engine, source, recovered, runner):
    for candidate in (source, recovered):
        wrapped = "local function subject(...)\n" + candidate + "\nend\n" + runner
        assert execute(runtime(engine), wrapped.encode()) == (b"", b"")


METHOD_UPDATE = """
local picker = ...
local value = nil
local step = picker:pick("first")
value = value or step:read()
step = picker:pick("second")
value = value or step:read()
return value
"""

METHOD_RUNTIME = """
local function pack(...) return {n = select("#", ...), ...} end
local function run(first, second, expected, trace)
  local events = {}
  local picker = {pick = function(self, key)
    events[#events + 1] = key
    local step = {}
    function step:read()
      assert(self == step)
      events[#events + 1] = "read:" .. key
      if key == "first" then return first, "extra" end
      return second, "extra"
    end
    return step
  end}
  local result = pack(subject(picker))
  assert(result.n == 1 and result[1] == expected)
  assert(table.concat(events, ",") == trace)
end
run("saved", "unused", "saved", "first,read:first,second")
run(false, "fallback", "fallback", "first,read:first,second,read:second")
run(nil, false, false, "first,read:first,second,read:second")
run(nil, nil, nil, "first,read:first,second,read:second")
"""


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize("spec", (PUC, LNUM))
def test_return_after_repeated_local_method_updates(spec, mode):
    engine = compiler(spec, mode)
    rebuilt = recover_exact(engine, METHOD_UPDATE)
    assert rebuilt.count(":read()") == 2
    assert " or " not in rebuilt.strip().splitlines()[-1]
    run_examples(engine, METHOD_UPDATE, rebuilt, METHOD_RUNTIME)


CONCAT_UPDATE = """
local read, prefix = ...
return function(a, b)
  local value = nil
  if b then value = read(a, b) end
  value = value or (prefix .. a .. "/")
  return value
end
"""

CONCAT_RUNTIME = """
local events = {}
local prefix = setmetatable({}, {__concat = function(_, rhs)
  events[#events + 1] = "concat:" .. rhs
  return "prefix:" .. rhs
end})
local compute = subject(function(a, mode)
  events[#events + 1] = "read:" .. a .. ":" .. mode
  if mode == "existing" then return "saved", "extra" end
  if mode == "false" then return false, "extra" end
  return nil, "extra"
end, prefix)
assert(compute("one", "existing") == "saved")
assert(compute("two", "false") == "prefix:two/")
assert(compute("three", "nil") == "prefix:three/")
assert(compute("four", false) == "prefix:four/")
assert(table.concat(events, ",") ==
  "read:one:existing,read:two:false,concat:two/,read:three:nil,concat:three/,concat:four/")
"""


@pytest.mark.parametrize("mode", ("strip", "debug"))
def test_return_after_concat_updates_local(mode):
    engine = compiler(JIT, mode)
    rebuilt = recover_exact(engine, CONCAT_UPDATE)
    assert all(" or " not in line for line in rebuilt.splitlines() if "return" in line)
    run_examples(engine, CONCAT_UPDATE, rebuilt, CONCAT_RUNTIME)


@pytest.mark.parametrize("spec", (PUC, LNUM, JIT))
@pytest.mark.parametrize("operator", ("and", "or"))
def test_captured_local_rebound_during_fallback(spec, operator):
    engine = compiler(spec, "strip")
    source = """
local initial, rhs = ...
local value = initial
local function exchange(new)
  local old = value
  value = new
  return old
end
value = value OP rhs(exchange)
return value
""".replace("OP", operator)
    recovered = recover_exact(engine, source)
    initial = "nil" if operator == "or" else '"original"'
    skipped_truths = ('"original"', "0") if operator == "or" else ("nil", "false")
    run_examples(
        engine,
        source,
        recovered,
        """
local calls = 0
assert(subject(INITIAL, function(exchange)
  calls = calls + 1
  assert(exchange("temporary") == INITIAL)
  assert(exchange("secondary") == "temporary")
  return "assigned", "extra"
end) == "assigned")
local function fail() error("skipped operand ran") end
assert(subject(SKIP_FIRST, fail) == SKIP_FIRST)
assert(subject(SKIP_SECOND, fail) == SKIP_SECOND)
assert(calls == 1)
""".replace("INITIAL", initial)
        .replace("SKIP_FIRST", skipped_truths[0])
        .replace("SKIP_SECOND", skipped_truths[1]),
    )


@pytest.mark.parametrize("spec", (PUC, LNUM, JIT))
@pytest.mark.parametrize(
    "body",
    (
        "return first() or second()",
        "local saved = first(); return saved or second()",
        "local saved = first(); return saved or second(), nil",
        'return first() or (second .. "suffix")',
        'local saved = first(); return saved or (second .. "suffix")',
    ),
)
def test_fresh_return_expression_does_not_become_a_local_update(spec, body):
    engine = compiler(spec, "strip")
    recovered = recover_exact(engine, "local first, second = ...\n" + body)
    assert " or " in recovered.strip().splitlines()[-1]
