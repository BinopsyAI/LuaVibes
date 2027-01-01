"""LuaJIT forwards a branch-local close over the sibling iterator arm."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

RELEASES = ("luajit-fr1", "luajit-2024-01-fr1", "luajit-v2.0", "luajit-v2.1")

BODY = """
    if row.ok then
      local state = {}
      for j, item in iter(row.items) do
        hook:visit(item.children or {}, function(key, replacement)
          if replacement then state = replacement end
          state[key] = j
          return state
        end)
      end
      row.children = state
    else
      row.size = #row
    end
"""

DRIVER = """
local kept, inputs = {}, {}
local hook = {}
function hook:visit(children, callback)
  kept[#kept + 1] = callback
  inputs[#inputs + 1] = children
  callback('visit' .. #kept)
end
local run = (function(...) SOURCE end)(hook, ipairs)
local children = {'provided'}
local first = {ok = true, items = {{children = children}, {}}}
local skipped = {10, 20}
local last = {ok = true, items = {{}}}
local empty = {ok = true, items = {}}
local rows = {first, skipped, last, empty}
run(rows)
assert(#kept == 3 and inputs[1] == children and #inputs[2] == 0)
assert(skipped.size == 2 and skipped.children == nil)
assert(first.children.visit1 == 1 and first.children.visit2 == 2)
assert(last.children.visit3 == 1 and last.children.visit1 == nil)
assert(empty.children ~= first.children and next(empty.children) == nil)
for _, row in ipairs(rows) do
  assert((row.done == true) == EXPECT_DONE)
end

assert(kept[1]('original') == first.children and first.children.original == 1)
local rebound = {}
assert(kept[2]('rebound', rebound) == rebound and rebound.rebound == 2)
assert(kept[1]('shared') == rebound and rebound.shared == 1)
assert(first.children.rebound == nil and first.children.shared == nil)
assert(kept[3]('separate') == last.children and last.children.separate == 1)
assert(last.children.rebound == nil and rebound.separate == nil)
"""


@pytest.mark.parametrize("release", RELEASES)
@pytest.mark.parametrize("tail", [False, True], ids=["join_at_latch", "join_before_latch"])
def test_guard_local_captured_in_nested_iterator(release: str, tail: bool) -> None:
    source = (
        "local hook, iter = ...\n"
        "return function(rows)\n"
        "  for _, row in iter(rows) do\n"
        + BODY
        + ("    row.done = true\n" if tail else "")
        + "  end\n"
        "end"
    )
    writer = Compiler("luajit", release, "strip")
    writer.provenance()
    original = writer.compile(source)
    rebuilt = reconstruct(original, strict=True)
    for body in (source, rebuilt.source):
        driver = DRIVER.replace("SOURCE", body).replace("EXPECT_DONE", str(tail).lower())
        assert execute(runtime(writer), driver.encode()) == (b"", b"")
    assert "local captured_" in rebuilt.source and "_cell" not in rebuilt.source
    assert grade(writer, original, rebuilt) == "exact", rebuilt.source


def test_guard_local_under_unrecognized_loop_retains_cell() -> None:
    source = (
        "local hook, iter = ...\n"
        "return function(rows)\n"
        "  local i = 1\n"
        "  while rows[i] do\n"
        "    local row = rows[i]\n" + BODY + "    row.done = true\n"
        "    i = i + 1\n"
        "  end\n"
        "end"
    )
    writer = Compiler("luajit", "luajit-fr1", "strip")
    writer.provenance()
    original = writer.compile(source)
    rebuilt = reconstruct(original, strict=True)
    for body in (source, rebuilt.source):
        driver = DRIVER.replace("SOURCE", body).replace("EXPECT_DONE", "true")
        assert execute(runtime(writer), driver.encode()) == (b"", b"")
    assert "_cell" in rebuilt.source
    assert grade(writer, original, rebuilt) == "structural", rebuilt.source
