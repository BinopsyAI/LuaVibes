"""PUC Lua 5.4/5.5 guarded field recovery checked on the reference VM."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct

HEADER = """
local api = ...
return function(a, b)
  local obj = api.read(a, b)
"""

HARNESS = """
local events, generation
local function mark(event)
  events[#events+1] = event
end
local functions = {tonumber=tonumber, tostring=tostring, choose=function(x) return x end}
local env = setmetatable({}, {
  __index=function(_, name)
    mark("get:"..name..":"..generation)
    local captured = generation
    return function(value)
      mark("call:"..name..":"..captured..":"..tostring(value))
      return functions[name](value), "extra result"
    end
  end
})
local api = setmetatable({
  read=function(mode, arg)
    assert(arg == "input")
    mark("read")
    if mode == 1 then return nil end
    if mode == 2 then return false end
    return setmetatable({}, {
      __index=function(_, key)
        mark("field:"..key)
        generation = generation + 1
        if (mode == 3 and key == "x") or (mode == 4 and key == "y") then return VALUE end
        if mode == 4 then return false end
        return nil
      end
    })
  end,
  before=function() mark("before"); return 10 end,
  after=function() mark("after"); return 30 end
}, {
  __index=function(_, name)
    assert(name == "accept")
    mark("callee")
    return function(left, result, right)
      assert(left == 10 and right == 30)
      mark("accept")
      return result
    end
  end
})
local run = assert(load([==[SOURCE]==], "=guarded-fields", "t", env))(api)
for mode=1,4 do
  events, generation = {}, 0
  local result = run(mode, "input")
  print(tostring(result.first), tostring(result.second), table.concat(events,","))
end
"""


@pytest.fixture(params=["5.4.9", "5.5.0"])
def compiler(request):
    def get(mode):
        c = Compiler("puc", request.param, mode)
        try:
            c.provenance()
        except FileNotFoundError:
            pytest.skip(f"optional Lua {request.param} compiler")
        return c

    return get


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    ("condition", "opcode", "chosen", "fallback", "value", "getter", "backup"),
    [
        ("tonumber(obj.{field} or '0') == 1", "EQI", "1", "0", "'1'", "tonumber", "0"),
        ("tostring(obj.{field} or '') == 'yes'", "EQK", "0", "false", "'yes'", "tostring", ""),
        ("'yes' == tostring(obj.{field} or '')", "EQK", "true", "nil", "'yes'", "tostring", ""),
        ("choose(obj.{field} or false)", "TEST", "1", "nil", "'yes'", "choose", "false"),
    ],
    ids=["immediate", "constant", "constant-left", "truth-test"],
)
@pytest.mark.parametrize("argument", [False, True], ids=["local", "argument"])
def test_guarded_fields(
    compiler, mode, condition, opcode, chosen, fallback, value, getter, backup, argument
):
    fields = ", ".join(
        f"{key} = obj and {condition.format(field=field)} and {chosen} or {fallback}"
        for key, field in (("first", "x"), ("second", "y"))
    )
    if argument:
        body = f"return api.accept(api.before(), {{{fields}}}, (api.after()))"
    else:
        body = f"local result = {{{fields}}}; return result"
    program = HEADER + body + "\nend"
    c = compiler(mode)
    original = c.compile(program)
    ops = listing(original)["functions"][1]["instructions"]
    assert sum(op["name"] == opcode for op in ops) >= 2

    result = reconstruct(original, strict=True)
    assert "goto " not in result.source and "::" not in result.source
    assert result.source.index("first =") < result.source.index("second =")
    assert compare_chunks(original, c.compile(result.source)).status == "exact", result.source

    vm = runtime(c)
    harness = HARNESS.replace("VALUE", value)
    original_output = execute(vm, harness.replace("SOURCE", program).encode())
    assert execute(vm, harness.replace("SOURCE", result.source).encode()) == original_output
    lines = original_output[0].decode().splitlines()
    begin = "read,callee,before" if argument else "read"
    end = ",after,accept" if argument else ""
    assert lines[:2] == [f"{fallback}\t{fallback}\t{begin}{end}"] * 2
    for line, x, y, x_out, y_out in (
        (lines[2], value[1:-1], backup, chosen, fallback),
        (lines[3], backup, value[1:-1], fallback, chosen),
    ):
        assert line == (
            f"{x_out}\t{y_out}\t{begin},get:{getter}:0,field:x,call:{getter}:0:{x},"
            f"get:{getter}:1,field:y,call:{getter}:1:{y}{end}"
        )


def test_guarded_assignment_keeps_other_reads_and_shared_jump(compiler):
    program = (
        HEADER
        + """
      local result = {}
      local selected = "unset"
      if a == 1 then goto done end
      if obj then
        if tonumber(obj.x or "0") == 1 then
          selected = "selected"
          if selected then goto done end
        end
      end
      selected = false
      ::done::
      result.first = selected
      result.second = selected
      return result
    end
    """
    )
    c = compiler("debug")
    original = c.compile(program)
    result = reconstruct(original, strict=True)
    assert "goto " in result.source
    vm = runtime(c)
    harness = HARNESS.replace("VALUE", "'1'")
    expected = execute(vm, harness.replace("SOURCE", program).encode())
    assert execute(vm, harness.replace("SOURCE", result.source).encode()) == expected
    assert [line.split(b"\t")[:2] for line in expected[0].splitlines()] == [
        [b"unset", b"unset"],
        [b"false", b"false"],
        [b"selected", b"selected"],
        [b"false", b"false"],
    ]
