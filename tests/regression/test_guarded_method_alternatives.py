import pytest
from pattern_compilers import Compiler
from runtime_engines import engine_path
from validate import execute

import luavibes

PROFILE = "lnum32-float"
SOURCE = """
local name = ...
return function(self, k)
  return lib:get(k, name or "fallback") or lib:get(k, "fallback")
end
"""
CAPTURED_RECEIVER = """
local name, receiver = ...
return function(self, k)
  return receiver:get(k, name or "fallback") or receiver:get(k, "fallback")
end
"""
EXPLICIT_LOOKUP = """
local name = ...
return function(self, k)
  local receiver = lib
  local getter = receiver.get
  return getter(receiver, k, name or "fallback") or lib:get(k, "fallback")
end
"""
EFFECTFUL_ARGUMENT = SOURCE.replace('name or "fallback"', "name or value()")


@pytest.fixture(scope="module")
def compiler():
    compiler = Compiler("lnum", PROFILE, "strip")
    compiler.provenance()
    return compiler


def recover_exact(compiler, source):
    original = compiler.compile(source)
    recovered = luavibes.decompile(original)
    verification = luavibes.compare_chunks(original, compiler.compile(recovered))
    assert verification.status == "exact", verification
    return recovered


@pytest.mark.parametrize(
    ("source", "method"),
    [
        (SOURCE, "lib"),
        (SOURCE.replace('or lib:get(k, "fallback")', 'and lib:get(k, "fallback")'), "lib"),
        (CAPTURED_RECEIVER, "r1"),
    ],
)
def test_guarded_argument_in_first_logical_method(compiler, source, method):
    recovered = recover_exact(compiler, source)
    assert f'return {method}:get(arg2, r0 or "fallback")' in recovered


def test_guarded_method_in_logical_assignment(compiler):
    source = SOURCE.replace(
        'return lib:get(k, name or "fallback") or lib:get(k, "fallback")',
        'local result = lib:get(k, name or "fallback") or lib:get(k, "fallback")\n'
        "  return result, result",
    )
    recovered = recover_exact(compiler, source)
    assert '= lib:get(arg2, r0 or "fallback") or lib:get(arg2, "fallback")' in recovered


def test_explicit_lookup_keeps_saved_function_and_receiver(compiler):
    recovered = recover_exact(compiler, EXPLICIT_LOOKUP)
    assert ".get\n" in recovered
    assert recovered.count(":get(") == 1


@pytest.mark.parametrize(
    ("name", "first_result", "events"),
    [
        ('"name"', "11", "lookup:initial,call:initial:key:name\n"),
        (
            '"name"',
            "false",
            "lookup:initial,call:initial:key:name,lookup:initial,call:initial:key:fallback\n",
        ),
        (
            "nil",
            "false",
            "lookup:initial,value,call:initial:key:chosen,"
            "lookup:replacement,call:replacement:key:fallback\n",
        ),
    ],
)
def test_lookup_order_saved_receiver_fallback_and_arity(compiler, name, first_result, events):
    recovered = recover_exact(compiler, EFFECTFUL_ARGUMENT)
    script = r"""
local events = {}
local function push(event)
  events[#events + 1] = event
end
local function object(label)
  local receiver = {}
  return setmetatable(receiver, {
    __index = function(self, field)
      assert(self == receiver and field == "get")
      push("lookup:" .. label)
      return function(self, k, name, ...)
        assert(self == receiver and select("#", ...) == 0)
        push("call:" .. label .. ":" .. k .. ":" .. name)
        if name == "fallback" then return 12, "discarded" end
        return FIRST_RESULT, "discarded"
      end
    end
  })
end
lib = object("initial")
function value()
  push("value")
  lib = object("replacement")
  return "chosen", "discarded"
end
local fn = assert(loadstring([==[PROGRAM]==]))(NAME)
local function check(...)
  assert(select("#", ...) == 1)
  assert((...) == (FIRST_RESULT or 12))
end
check(fn(nil, "key"))
print(table.concat(events, ","))
"""
    script = script.replace("FIRST_RESULT", first_result).replace("NAME", name)
    engine = str(engine_path(PROFILE))
    for program in (EFFECTFUL_ARGUMENT, recovered):
        stdout, stderr = execute([engine, "-"], script.replace("PROGRAM", program).encode())
        assert not stderr
        assert stdout.decode() == events
