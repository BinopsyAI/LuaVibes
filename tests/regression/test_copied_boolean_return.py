"""Preserve the operand copied by TESTSET alongside Boolean return values."""

import pytest
from pattern_compilers import Compiler
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct

PREFIX = "local get, cast = ...; return function(x) local s, code = get('prefix' .. cast(x)); "


@pytest.fixture(params=("debug", "strip"))
def compiler(request: pytest.FixtureRequest) -> Compiler:
    compiler = Compiler("target", RELEASES["5.4"][0], request.param)
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    return compiler


@pytest.mark.parametrize(
    "body",
    (
        "return code == 0 and s and s:match('a') ~= nil",
        "return code == 0 and s and s:match('a', function(v) return cast(v) end) ~= nil",
        "return code == 0 and (s or fallback() ~= nil)",
        "return not not code and s and fallback() == nil",
        "return not code and (s or fallback() ~= nil)",
        "return code == 0 and s and fallback() ~= nil, s",
        "local value = code == 0 and s and fallback() ~= nil; return value",
        "return code == 0 and s and fallback()",
    ),
)
def test_copied_boolean_return_recompiles_exactly(compiler: Compiler, body: str) -> None:
    original = compiler.compile(PREFIX + body + " end")
    result = reconstruct(original, strict=True)
    assert "goto " not in result.source
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"


def test_copied_boolean_return_keeps_values_and_nested_callback_order(compiler: Compiler) -> None:
    vm = ARTIFACTS / "x86_64" / "5.4" / "lua"
    if not vm.is_file():
        pytest.skip("optional interpreter unavailable")
    source = (
        PREFIX
        + "return code == 0 and s and s:match('a', function(v) return cast(v) end) ~= nil end"
    )
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    harness = """
local mode
local receiver = setmetatable({}, {
  __index = function(_, key)
    print("lookup", key)
    return function(_, text, callback)
      print("call", text)
      callback("child")
      if mode == 4 then return nil end
      if mode == 5 then return false end
      return 17
    end
  end
})
local function get(s)
  print("get", s)
  if mode == 1 then return receiver, 1 end
  if mode == 2 then return nil, 0 end
  if mode == 3 then return false, 0 end
  return receiver, 0
end
local function cast(x) print("cast", x); return x end
local run = factory(get, cast)
for i = 1, 6 do mode = i; print("result", run("arg")) end
"""
    prefix = b"cast\targ\nget\tprefixarg\n"
    called = b"lookup\tmatch\ncall\ta\ncast\tchild\n"
    expected = (
        prefix
        + b"result\tfalse\n"
        + prefix
        + b"result\tnil\n"
        + prefix
        + b"result\tfalse\n"
        + prefix
        + called
        + b"result\tfalse\n"
        + (prefix + called + b"result\ttrue\n") * 2
    )
    for text in source, result.source:
        data = ("local factory = (function(...)\n" + text + "\nend)\n" + harness).encode()
        assert execute([str(vm), "-"], data) == (expected, b"")


def test_truthy_copied_operand_remains_a_non_boolean(compiler: Compiler) -> None:
    vm = ARTIFACTS / "x86_64" / "5.4" / "lua"
    if not vm.is_file():
        pytest.skip("optional interpreter unavailable")
    source = PREFIX + "return not not code and (s or cast('fallback') ~= nil) end"
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    harness = """
local object = {}
local mode
local function get()
  if mode == 1 then return object, nil end
  if mode == 2 then return nil, true end
  if mode == 3 then return false, true end
  return object, true
end
local function cast(x) print(x); return x end
local run = factory(get, cast)
for i = 1, 4 do
  mode = i
  local result = run("arg")
  print(result == object and "object" or result)
end
"""
    expected = b"arg\nfalse\narg\nfallback\ntrue\narg\nfallback\ntrue\narg\nobject\n"
    for text in source, result.source:
        data = ("local factory = (function(...)\n" + text + "\nend)\n" + harness).encode()
        assert execute([str(vm), "-"], data) == (expected, b"")
