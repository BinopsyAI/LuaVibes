"""Lua 5.1 assignments that save receivers before collecting multiple results."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(scope="module", params=[("target", RELEASES["5.1"][0]), ("lnum", "lnum32")])
def compiler(request):
    compiler = Compiler(*request.param, "strip")
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip(f"optional {compiler.release} compiler unavailable")
    return compiler


def rebuild(compiler, source):
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True).source
    comparison = compare_chunks(original, compiler.compile(recovered))
    assert comparison.status == "exact", (recovered, comparison.details)
    return recovered


SOURCE = """
local new, fill, get, other, check, cb = ...
return function(v)
  if v then
    local t = new()
    fill(v, t)
    t.left.x, t.right.x = get(t)
    t.left.y, t.right.y = other()
    local ok, err = check(t)
    if ok then return t end
    v:note(lib.format("k", cb, err))
  end
  return nil
end
"""


RUNTIME = """
local trace = {}
local function record(event) trace[#trace + 1] = event end
local function destination(label, onwrite)
  return setmetatable({}, {__newindex = function(_, key, value)
    record(label .. "." .. key .. "=" .. tostring(value))
    if onwrite then onwrite() end
  end})
end
local current = {}
local left2 = destination("left2")
local right2 = destination("right2", function() current.left = {} end)
local left1 = destination("left1")
local right1 = destination("right1", function() current.left = left2 end)
current.left, current.right = left1, right1
local root = setmetatable({}, {__index = function(_, key)
  record("read:" .. key)
  return current[key]
end})
local receiver = {note = function(_, ...)
  assert(select("#", ...) == 2)
  local caption, extra = ...
  assert(caption == "k:callback:reason" and extra == "extra")
  record("note")
end}
lib = {format = function(prefix, callback, err)
  return prefix .. ":" .. callback .. ":" .. err, "extra"
end}
local run = make(
  function() record("new"); return root end,
  function(v, t) assert(v == receiver and t == root); record("fill") end,
  function(t)
    assert(t == root)
    record("get")
    current.left, current.right = {}, right2
    return false, nil, "unused"
  end,
  function() record("other"); return nil, 7 end,
  function(t) assert(t == root); record("check"); return false, "reason" end,
  "callback"
)
assert(run(false) == nil and #trace == 0)
assert(run(receiver) == nil)
assert(table.concat(trace, "|") ==
  "new|fill|read:left|read:right|get|right1.x=nil|left1.x=false|" ..
  "read:left|read:right|other|right2.y=7|left2.y=nil|check|note")
"""


def test_saved_receivers_and_reused_call_base(compiler):
    recovered = rebuild(compiler, SOURCE)
    assert ".left.x," in recovered and ".right.x =" in recovered
    assert ".left.y," in recovered and ".right.y =" in recovered
    for source in (SOURCE, recovered):
        script = "local function make(...)\n" + source + "\nend\n" + RUNTIME
        assert execute(runtime(compiler), script.encode()) == (b"", b"")


@pytest.mark.parametrize(
    "body, target, count",
    (
        (
            "t.left.x,t.middle.y,t.right.z=f(t,'arg'); sink(t)",
            "arg1.left.x, arg1.middle.y, arg1.right.z =",
            1,
        ),
        ("t[4][5],t[6][7]=f(t); sink(t)", "arg1[4][5], arg1[6][7] =", 1),
        (
            "t.left.inventory.x,t.right.events[6].y=f(t); sink(t)",
            "arg1.left.inventory.x, arg1.right.events[6].y =",
            1,
        ),
        ("t.left.x,t.right.y=...; sink(t)", "arg1.left.x, arg1.right.y =", 1),
        ("t.left.x,t.right.y=f(t or fallback()); sink(t)", "arg1.left.x, arg1.right.y =", 1),
        (
            "t.left.x,t.right.x=f(t); t.left.x,t.right.x=f(t); t.left.x,t.right.x=f(t); sink(t)",
            "arg1.left.x, arg1.right.x =",
            3,
        ),
    ),
)
def test_constant_addresses_and_multiple_results(compiler, body, target, count):
    source = f"local f,sink,fallback=...; return function(t,...) {body} end"
    assert rebuild(compiler, source).count(target) == count


@pytest.mark.parametrize(
    "body",
    (
        "local l,r=t.left,t.right; l.x,r.x=f(t); sink(t)",
        "local l,r=t.left,t.right; l.x,r.x=f(t); sink(l,r); return l,r",
        "local l,r=t.left,t.right; local x,y=f(t); l.x=x; r.x=y; return t",
    ),
)
def test_preserve_explicit_receivers(compiler, body):
    source = f"local f,sink=...; return function(t,...) {body} end"
    recovered = rebuild(compiler, source)
    assert "= arg1.left" in recovered and "= arg1.right" in recovered


def test_repeated_destination_is_evaluated_and_written_twice(compiler):
    source = """
local f, sink = ...
return function(t)
  t.left.x, t.left.x = f(t)
  sink(t)
end
"""
    recovered = rebuild(compiler, source)
    assert "arg1.left.x, arg1.left.x =" in recovered
    harness = """
local trace = {}
local function record(event) trace[#trace + 1] = event end
local left = setmetatable({}, {__newindex = function(_, key, value)
  assert(key == "x")
  record(value)
end})
local root = setmetatable({}, {__index = function(_, key)
  assert(key == "left")
  record("read")
  return left
end})
local run = make(
  function(t) assert(t == root); record("rhs"); return "first", "second" end,
  function(t) assert(t == root); record("next") end
)
run(root)
assert(table.concat(trace, "|") == "read|read|rhs|second|first|next")
"""
    for snippet in (source, recovered):
        script = "local function make(...)\n" + snippet + "\nend\n" + harness
        assert execute(runtime(compiler), script.encode()) == (b"", b"")


def test_computed_index_keeps_its_value_across_a_call(compiler):
    source = """
local f, key = ...
local function set(value) key = value end
return function(t)
  t.left[key], t.right[key] = f(set)
end
"""
    recovered = rebuild(compiler, source)
    assert "[" in recovered and "] =" in recovered
    harness = """
local root = {left = {}, right = {}}
local run = make(function(set)
  set("new")
  return "left-value", "right-value"
end, "old")
run(root)
assert(root.left.old == "left-value" and root.right.old == "right-value")
assert(root.left.new == nil and root.right.new == nil)
"""
    for snippet in (source, recovered):
        script = "local function make(...)\n" + snippet + "\nend\n" + harness
        assert execute(runtime(compiler), script.encode()) == (b"", b"")
