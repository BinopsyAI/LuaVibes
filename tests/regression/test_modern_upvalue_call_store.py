"""Recover closed call results for consecutive upvalue field assignments."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=["5.4", "5.5"])
def writer(request, mode):
    compiler = Compiler("target", RELEASES[request.param][0], mode)
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional PUC target compiler")
    return compiler


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("saved", [False, True], ids=["direct", "saved"])
def test_upvalue_field_call_capture_order(writer, saved):
    first = "local value=builder(); target.x=value" if saved else "target.x=builder()"
    source = f"""
local builder, target, extra = ...
local function write()
  {first}
  target.y=extra.make()
end
local function rebind(replacement)
  target=replacement
end
return write,rebind
"""
    original = writer.compile(source)
    result = reconstruct(original, strict=True)
    assert [u.index for u in original.main.children[0].upvalues] == (
        [0, 1, 2] if saved else [1, 0, 2]
    )
    diff = compare_chunks(original, writer.compile(result.source))
    assert diff.status == "exact", (result.source, diff.details)
    if not saved:
        assert any(
            row["function"] == "main.0"
            and row["kind"] == "assign"
            and row["start_pc"] == 1
            and row["end_pc"] == 3
            for row in result.source_map["lines"]
        )

    for text in (source, result.source):
        harness = f"""
local before, after = {{}}, {{}}
local rebind
local events = {{}}
local function builder()
  events[#events+1] = "builder"
  rebind(after)
  return "first", "discard"
end
local extra = setmetatable({{}}, {{__index=function(_, key)
  assert(key == "make" and after.x == "first")
  events[#events+1] = "lookup"
  return function()
    events[#events+1] = "make"
    rebind(before)
    return "second", "discard"
  end
end}})
local write
write, rebind = (function(...)
{text}
end)(builder, before, extra)
write()
assert(next(after) == "x" and after.y == nil and before.x == nil and before.y == "second")
assert(table.concat(events, ",") == "builder,lookup,make")
"""
        assert execute(runtime(writer), harness.encode()) == (b"", b"")
