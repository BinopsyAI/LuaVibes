import luavibes
from luavibes.verify import compare_chunks

# isort: split
import pytest
from pattern_compilers import Compiler
from runtime_engines import engine_path
from validate import execute

SIMPLE_GUARD = """
return function(x)
  local t = lib()
  local y = t:get("a", "b", "c")
  if y == "yes" and x ~= "skip" then remote.client.ui.send("pass") end
end
"""

NESTED_BRANCHES = """
return function(x, old)
  if x ~= old then
    lib:set("a", "b", "c", x)
    note()
    local y = lib:get("a", "b", "c")
    if y == "yes" then
      if x == "yes" then lib:set("a", "b", "c", 1)
      else lib:set("a", "b", "c", 2) end
    end
  end
end
"""

MUTATION_AND_CAPTURE = """
return function(x, t)
  local y = t:get("a", "b", "c")
  if y < "yes" and x then
    t:send(x)
    x = "changed"
    return function() return x end
  end
end
"""

CAPTURE_TESTED_VALUE = """
return function(x, t)
  local y = t:get("a", "b", "c")
  if y == "yes" and x then
    return function() return y end
  end
end
"""

MUTATE_TESTED_VALUE = """
return function(x, t)
  local y = t:get("a", "b", "c")
  if y == "yes" and x then
    t:send(x)
    y = "changed"
  end
  return y
end
"""

SIMPLE_TEMPORARY = """
return function(x)
  local t = lib()
  if t:get("a", "b", "c") == "yes" and x ~= "skip" then
    remote.client.ui.send("pass")
  end
end
"""

NESTED_TEMPORARY = """
return function(x, old)
  if x ~= old then
    lib:set("a", "b", "c", x)
    note()
    if lib:get("a", "b", "c") == "yes" then
      if x == "yes" then lib:set("a", "b", "c", 1)
      else lib:set("a", "b", "c", 2) end
    end
  end
end
"""

BOOLEAN_VALUE = """
return function(x, t)
  return t:get("a", "b", "c") == "yes" and x ~= "skip"
end
"""


@pytest.fixture(scope="module")
def compiler():
    compiler = Compiler("lnum", "lnum32-float", "strip")
    compiler.provenance()
    return compiler


def recover(compiler, source):
    original = compiler.compile(source)
    recovered = luavibes.decompile(original, strict=True)
    result = compare_chunks(original, compiler.compile(recovered))
    assert result.status == "exact", (recovered, result)
    return recovered


@pytest.mark.parametrize(
    "source",
    [
        SIMPLE_GUARD,
        NESTED_BRANCHES,
        MUTATION_AND_CAPTURE,
        CAPTURE_TESTED_VALUE,
        MUTATE_TESTED_VALUE,
    ],
)
def test_retain_method_result(compiler, source):
    recovered = recover(compiler, source)
    assert any("local " in line and ":get(" in line for line in recovered.splitlines())


@pytest.mark.parametrize("source", [SIMPLE_TEMPORARY, NESTED_TEMPORARY, BOOLEAN_VALUE])
def test_inline_temporary_method_result(compiler, source):
    recovered = recover(compiler, source)
    assert all("local " not in line for line in recovered.splitlines() if ":get(" in line)


def run(source, setup, calls):
    script = setup + "\nlocal target = assert(loadstring([==[" + source + "]==]))()\n" + calls
    return execute([str(engine_path("lnum32-float")), "-"], script.encode())[0].decode()


SIMPLE_SETUP = """
local response
local t = {}
function t:get(a, b, c)
  assert(self == t and a == "a" and b == "b" and c == "c")
  print("get", response)
  return response
end
function lib()
  print("lib")
  return t
end
remote = { client = { ui = { send = print } } }
function scenario(target, reply, x)
  response = reply
  target(x)
end
"""

SIMPLE_CALLS = """
scenario(target, "yes", "ok")
scenario(target, "yes", "skip")
scenario(target, "no", "ok")
"""

NESTED_SETUP = """
local response
lib = {}
function lib:get(a, b, c)
  assert(self == lib and a == "a" and b == "b" and c == "c")
  print("get", response)
  return response
end
function lib:set(a, b, c, value)
  assert(self == lib and a == "a" and b == "b" and c == "c")
  print("set", value)
end
function note()
  print("note")
end
function scenario(target, reply, x, old)
  response = reply
  target(x, old)
end
"""

NESTED_CALLS = """
scenario(target, "yes", "yes", "old")
scenario(target, "yes", "no", "old")
scenario(target, "no", "yes", "old")
scenario(target, "yes", "same", "same")
"""

CAPTURE_SETUP = """
local t = {}
function t:get(a, b, c)
  assert(self == t and a == "a" and b == "b" and c == "c")
  print("get")
  return "ok"
end
function t:send(value)
  assert(self == t)
  print("send", value)
end
function scenario(target)
  local fn = target("first", t)
  print("capture", fn())
  print("skip", (target(false, t)))
end
"""


@pytest.mark.parametrize(
    ("source", "setup", "calls", "expected"),
    [
        (
            SIMPLE_GUARD,
            SIMPLE_SETUP,
            SIMPLE_CALLS,
            "lib\nget\tyes\npass\nlib\nget\tyes\nlib\nget\tno\n",
        ),
        (
            NESTED_BRANCHES,
            NESTED_SETUP,
            NESTED_CALLS,
            "set\tyes\nnote\nget\tyes\nset\t1\nset\tno\nnote\nget\tyes\nset\t2\nset\tyes\nnote\nget\tno\n",
        ),
        (
            MUTATION_AND_CAPTURE,
            CAPTURE_SETUP,
            "scenario(target)",
            "get\nsend\tfirst\ncapture\tchanged\nget\nskip\tnil\n",
        ),
    ],
)
def test_method_result_runtime(compiler, source, setup, calls, expected):
    recovered = recover(compiler, source)
    assert run(source, setup, calls) == run(recovered, setup, calls) == expected
