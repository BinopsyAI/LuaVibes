"""Recover loop boundaries and to-be-closed lifetimes across branches."""

from __future__ import annotations

import pytest
from targets import RELEASES
from test_review import compare

GUARD = """
local function guard(name)
  return setmetatable({}, {__close = function() print("closed", name) end})
end
"""


@pytest.mark.parametrize("version", RELEASES)
def test_iterator_closures_retain_values_after_exit(version: str) -> None:
    compare(
        version,
        GUARD
        + """
local function iterate()
  local function step(_, previous)
    print("step", previous)
    if previous == nil then return false, nil, 42, nil end
    if previous == false then return 2, nil, 43, nil end
    return nil, "ignored"
  end
  return step, nil, nil, guard("iterator")
end
for _, early in ipairs({false, true}) do
  local saved = {}
  for key, hole, value, tail in iterate() do
    for i = 1, 2 do
      local function capture()
        return function() return key, hole, value, tail, i end
      end
      saved[#saved + 1] = capture()
    end
    hole = key
    if early then break end
  end
  for _, read in ipairs(saved) do print(read()) end
end
""",
    )


@pytest.mark.parametrize("version", ("5.1", "5.2"))
@pytest.mark.parametrize(
    ("header", "initializer"),
    (
        ("0, nil", "25"),
        ("nil, nil", "x == 1"),
        ("0, {tag = 1}", "x + 1"),
        ("0, extra(1), extra(2)", "extra(x)"),
        ("0, nil, nil", "x"),
        ("0, extra(1) and 2", "25"),
        ("0, ...", "x + 1"),
    ),
)
def test_legacy_iterator_leading_locals(version: str, header: str, initializer: str) -> None:
    compare(
        version,
        f"""
local function iter(state, i)
  i = i or 0
  if i < 3 then return i + 1 end
end
local function extra(n) print("extra", n) return n end
for x in iter, true, {header} do
  local a, b = {initializer}, 25
  local function read() return x, a, b end
  print(read())
end
""",
    )


@pytest.mark.parametrize("version", ("5.2", "5.3", "5.4", "5.5"))
@pytest.mark.parametrize("header", ("for i = 1, 2 do", "for _, i in ipairs({1, 2}) do"))
def test_goto_restarts_whole_for(version: str, header: str) -> None:
    compare(
        version,
        f"""
local n = 0
::restart::
{header}
  n = n + 1
  if n < 3 then goto restart end
  print(i, n)
end
""",
    )


@pytest.mark.parametrize("version", ("5.4", "5.5"))
@pytest.mark.parametrize(
    "loop",
    (
        "for i = 1, 0 do return end",
        "for i = 1, 1 do return end",
        "for k, v in ipairs({}) do return end",
        "for k, v in ipairs({1}) do return end",
    ),
)
def test_loop_return_inside_close_scope(version: str, loop: str) -> None:
    compare(version, GUARD + 'local x <close> = guard("x")\n' + loop + '\nprint("after")')


@pytest.mark.parametrize("version", ("5.4", "5.5"))
def test_backward_goto_only_closes_on_taken_edge(version: str) -> None:
    compare(
        version,
        GUARD
        + """
local n = 0
::again::
n = n + 1
local x <close> = guard(n)
if n < 2 then goto again end
print("body")
""",
    )


@pytest.mark.parametrize("version", ("5.4", "5.5"))
@pytest.mark.parametrize("exit_stmt", ("do return end", "goto done"))
def test_dead_repeat_condition_after_close(version: str, exit_stmt: str) -> None:
    compare(
        version,
        GUARD
        + f"""
do
  local x <close> = guard("x")
  repeat
    local y <close> = guard("y")
    {exit_stmt}
  until run_again
end
::done::
print("done")
""",
    )


@pytest.mark.parametrize("version", ("5.4", "5.5"))
def test_nested_scopes_share_exit(version: str) -> None:
    compare(
        version,
        GUARD
        + """
for _, leave in ipairs({false, true}) do
  local n = 0
  while n < 1 do
    n = n + 1
    local outer <close> = guard("outer")
    while n < 2 do
      local inner <close> = guard("inner")
      n = n + 1
      if leave then goto done end
    end
    print("after inner")
  end
  ::done::
  print("done")
end
""",
    )


def test_debug_52_keeps_original_iterator_frame() -> None:
    from targets import ARTIFACTS
    from validate import execute, trusted

    from luavibes import decompile, load

    compiler = [str(ARTIFACTS / "x86_64/5.2/luac"), "-o", "-", "-"]
    source = trusted()["legacy_excess"][1]
    original = load(execute(compiler, source)[0])
    recovered = decompile(original)
    rebuilt = load(execute(compiler, recovered.encode())[0])
    # Reintroducing temporaries before the loop or the first declaration
    # can change the values observed on early 5.2 builds.
    assert rebuilt.main.stack == original.main.stack
    assert rebuilt.main.code == original.main.code
