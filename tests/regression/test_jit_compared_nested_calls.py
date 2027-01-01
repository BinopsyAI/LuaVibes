"""Recover completed arguments of fixed LuaJIT calls used in comparisons."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT, OUT
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

ARGUMENT = '(api.get("label", {"key"}) or {}).key or "fallback"'


@pytest.fixture(params=NATIVE_JIT)
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    writer = Compiler("luajit", request.param, mode)
    try:
        writer.provenance()
    except OSError:
        pytest.skip("local LuaJIT compiler unavailable")
    return writer


def program(call: str, bindings: str = "") -> str:
    return f"""
local gate, api = ...
return function(options)
  local selected = false
  if gate.enabled("label") then
    {bindings}
    selected = {call} == "yes"
  end
  if not selected and options.nested.value then return true end
  return selected
end
"""


def recover_exact(compiler: Compiler, source: str) -> str:
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True).source
    assert compare_chunks(original, compiler.compile(recovered)).status == "exact", recovered
    if compiler.mode == "strip":
        assert compiler.dump(recovered) == compiler.dump(source)
    return recovered


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize(
    ("call", "spelling"),
    [
        (f"api.read({ARGUMENT})", ".read("),
        (f"api:read({ARGUMENT})", ":read("),
        (f"api.read({{{ARGUMENT}}})", ".read({"),
        (f"api:read({{name = {ARGUMENT}}})", ":read({"),
        (f'api:read(api.before(), {ARGUMENT}, "last")', ":read("),
        (f"api.read(api, {ARGUMENT})", ".read("),
    ],
    ids=("call", "method", "list", "record-method", "ordered-arguments", "explicit-receiver"),
)
def test_compared_call_rejoins_completed_argument(
    compiler: Compiler, call: str, spelling: str
) -> None:
    recovered = recover_exact(compiler, program(call))
    assert spelling in recovered
    assert recovered.count("local ") == 2


@pytest.mark.parametrize("mode", ("strip", "debug"))
def test_compared_call_retains_explicit_bindings(compiler: Compiler) -> None:
    source = program("callee(argument)", f"local callee = api.read; local argument = {ARGUMENT}")
    recovered = recover_exact(compiler, source)
    assert recovered.count("local ") == 4
    assert ".read(" not in recovered and ":read(" not in recovered
    assert recovered.index(".read") < recovered.index(".get(") < recovered.index(' or "fallback"')


@pytest.mark.parametrize("mode", ("strip", "debug"))
def test_compared_call_with_later_operand(compiler: Compiler) -> None:
    source = f"""
return function(api, options)
  if api.read({ARGUMENT}) < 3 and options.ready then return true end
  return false
end
"""
    recovered = recover_exact(compiler, source)
    assert "< 3" in recovered


@pytest.mark.parametrize("mode", ("strip", "debug"))
def test_compared_call_retains_shared_result(compiler: Compiler) -> None:
    source = f"""
return function(api, options)
  local value = api.read({ARGUMENT})
  if value == "yes" then options.hit() end
  return value
end
"""
    recovered = recover_exact(compiler, source)
    assert recovered.count("local ") == 1
    assert recovered.index(".read(") < recovered.index("if ")


CALLBACKS = """
for mode = 1, 4 do
  local events = {}
  local function log(event)
    events[#events + 1] = event
  end
  local gate = {enabled = function(label)
    assert(label == "label")
    log("gate")
    return mode ~= 1
  end}
  local api
  api = setmetatable({}, {__index = function(self, key)
    assert(self == api)
    log("lookup " .. key)
    if key == "read" then
      return function(receiver, ...)
        assert(receiver == api and select("#", ...) == 1)
        local arg = ...
        assert(arg == (mode == 4 and "named" or "fallback"))
        log("read")
        return mode == 4 and "yes" or "no", "ignored"
      end
    end
    assert(key == "get")
    return function(...)
      assert(select("#", ...) == 2)
      local label, fields = ...
      assert(label == "label" and #fields == 1 and fields[1] == "key")
      log("get")
      rawset(api, "read", function() error("lookup was delayed") end)
      if mode == 2 then return nil, "ignored" end
      return setmetatable({}, {__index = function(_, field)
        assert(field == "key")
        log("field")
        if mode == 4 then return "named" end
        return false
      end}), "ignored"
    end
  end})
  local options = setmetatable({}, {__index = function(_, key)
    assert(key == "nested")
    log("option")
    return {value = mode == 3}
  end})
  local run = make(gate, api)
  assert(run(options) == (mode >= 3))
  local expected = ({
    "gate,option",
    "gate,lookup read,lookup get,get,read,option",
    "gate,lookup read,lookup get,get,field,read,option",
    "gate,lookup read,lookup get,get,field,read",
  })[mode]
  assert(table.concat(events, ",") == expected)
end
"""


@pytest.mark.parametrize("mode", ("strip",))
@pytest.mark.parametrize("method", (True, False), ids=("method", "explicit-receiver"))
def test_compared_call_preserves_callback_order(compiler: Compiler, method: bool) -> None:
    call = f"api:read({ARGUMENT})" if method else f"api.read(api, {ARGUMENT})"
    source = program(call)
    recovered = recover_exact(compiler, source)
    assert (":read(" in recovered) == method
    command = [str(OUT / compiler.release / "luajit"), "-joff", "-"]
    for text in source, recovered:
        script = f"local function make(...)\n{text}\nend\n{CALLBACKS}"
        assert execute(command, script.encode()) == (b"", b"")
