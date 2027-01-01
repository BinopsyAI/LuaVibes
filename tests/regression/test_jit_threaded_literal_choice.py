import build_dialects
import pytest
from pattern_compilers import Compiler
from validate import execute

import luavibes

STRING_CHOICE = """
return function(a, t)
  local r
  local on, off = "on", "off"
  if t.v ~= nil then
    t.k = t.v and on or off
    r = t.v and "on" or "off"
  else
    t.k = t.z == "on" and on or off
  end
  r = t.z or r
  return r, t
end
"""

ELSEIF_CHOICE = """
return function(v)
  if type(v) == "boolean" then
    v = v and 1 or 0
  elseif type(v) == "table" then
    v = v[1]
  end
  return v
end
"""

CALL_CHOICE = """
return function(gate, v, probe)
  if gate then
    v = probe(v) and 0 or {fallback}
  else
    v = "skip"
  end
  return v
end
"""

SCOPED_CHOICE = """
return function(gate, v, observe)
  if gate then
    local first, second
    observe(first, second)
    first = observe(v) and 1 or 0
  else
    v = 2
  end
  return v
end
"""

PRIVATE_CHOICE = """
return function(gate, v, probe)
  if gate then
    local x = probe(v) and 1 or false
  else
    v = 2
  end
  return v
end
"""

EXPLICIT_CHOICE = ELSEIF_CHOICE.replace("v = v and 1 or 0", "if v then v = 1 else v = 0 end")
FALSY_FIRST = CALL_CHOICE.format(fallback="1").replace(
    "v = probe(v) and 0 or 1", "if probe(v) then v = false else v = 1 end"
)


@pytest.fixture(scope="module")
def compiler():
    compiler = Compiler("luajit", "luajit-fr1", "strip")
    compiler.provenance()
    return compiler


def recover_exact(compiler, source):
    original = compiler.dump(source)
    recovered = luavibes.decompile(luavibes.load(original))
    assert compiler.dump(recovered) == original, recovered
    return recovered


@pytest.mark.parametrize(
    "source,expression",
    [
        (STRING_CHOICE, 'and "on") or "off"'),
        (ELSEIF_CHOICE, "and 1) or 0"),
        (CALL_CHOICE.format(fallback="false"), "and 0) or false"),
        (CALL_CHOICE.format(fallback="nil"), "and 0) or nil"),
        (
            CALL_CHOICE.format(fallback="false").replace("probe(v)", "(not not probe(v))"),
            "not not ",
        ),
        (SCOPED_CHOICE, "and 1) or 0"),
        (PRIVATE_CHOICE, "and 1) or false"),
    ],
)
def test_literal_choices_recompile_exactly(compiler, source, expression):
    assert expression in recover_exact(compiler, source)


@pytest.mark.parametrize("source", [EXPLICIT_CHOICE, FALSY_FIRST])
def test_explicit_branch_stays_explicit(compiler, source):
    recovered = recover_exact(compiler, source)
    assert "\n    if " in recovered
    assert " or " not in recovered


@pytest.mark.parametrize("fallback", ["false", "nil"])
def test_choice_evaluates_predicate_once_and_preserves_value(compiler, fallback):
    source = CALL_CHOICE.format(fallback=fallback)
    recovered = recover_exact(compiler, source)
    driver = f"""
local choose = assert(loadstring(io.read("*a")))()
local count = 0
local probe = function(v)
  count = count + 1
  return v, "ignored"
end
assert(choose(false, true, probe) == "skip" and count == 0)
assert(choose(true, nil, probe) == {fallback} and count == 1)
assert(choose(true, false, probe) == {fallback} and count == 2)
assert(choose(true, 0, probe) == 0 and count == 3)
assert(choose(true, "", probe) == 0 and count == 4)
"""
    command = [str(build_dialects.OUT / compiler.release / "luajit"), "-joff", "-e", driver]
    for program in (source, recovered):
        execute(command, program.encode())


def test_field_predicate_preserves_access_order(compiler):
    recovered = recover_exact(compiler, STRING_CHOICE)
    driver = """
local choose = assert(loadstring(io.read("*a")))()
local events = {}
local count = 0
local t = setmetatable({}, {
  __index = function(_, key)
    events[#events + 1] = key
    if key == "v" then
      count = count + 1
      return count ~= 3
    end
    return false
  end,
  __newindex = function(tab, key, value)
    events[#events + 1] = key
    rawset(tab, key, value)
  end
})
local value, same = choose(nil, t)
assert(value == "off" and same == t and t.k == "on")
assert(table.concat(events, ",") == "v,v,k,v,z")
"""
    command = [str(build_dialects.OUT / compiler.release / "luajit"), "-joff", "-e", driver]
    for program in (STRING_CHOICE, recovered):
        execute(command, program.encode())
