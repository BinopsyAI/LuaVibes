"""Preserve captured arguments and private constructor field order."""

import pytest
from build_dialects import HISTORICAL, NATIVE_JIT, OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, load, reconstruct


@pytest.fixture(params=[*HISTORICAL, *NATIVE_JIT])
def jit(request):
    release = request.param
    if not (OUT / release / "build.json").is_file():
        pytest.skip("optional LuaJIT compiler")
    compiler = Compiler("luajit", release, "strip")
    compiler.provenance()
    return compiler


@pytest.mark.parametrize(
    ("condition", "active_value", "active_key", "active_events"),
    [
        ('output.active and output.n or "fallback"', "field", "metamethod", "run,active,n,call"),
        (
            'output.active and update("callback") or "fallback"',
            "callback",
            "callback",
            "run,active,call",
        ),
    ],
)
def test_private_conditional_record_keeps_captured_argument(
    jit, condition, active_value, active_key, active_events
):
    source = f"""
local key, output = ...
local function remember() return key end
local function update(next_key) key = next_key; return next_key end
stage(update)
sink.run(key, {{x = "one", y = "two", before = key, z = {condition}, after = key}})
return remember
"""
    original_bytes = jit.dump(source)
    chunk = load(original_bytes)
    rebuilt = reconstruct(chunk, strict=True).source
    assert compare_chunks(chunk, jit.compile(rebuilt)).status == "exact"

    original_literal = "".join(f"\\{byte:03d}" for byte in original_bytes)
    for producer in (f'assert(loadstring("{original_literal}"))', f"(function(...) {rebuilt} end)"):
        harness = f"""
local update
function stage(setter) update = setter end
for _, active in ipairs({{false, true}}) do
  local events = {{}}
  local output = setmetatable({{}}, {{__index = function(_, field)
    events[#events + 1] = field
    if field == "active" then
      if active then update("active") end
      return active
    end
    assert(field == "n")
    update("metamethod")
    return "field"
  end}})
  sink = setmetatable({{}}, {{__index = function(_, name)
    assert(name == "run")
    events[#events + 1] = name
    update("callee")
    return function(key, record)
      events[#events + 1] = "call"
      assert(key == "callee")
      assert(record.x == "one" and record.y == "two")
      assert(record.before == "callee")
      assert(record.z == (active and "{active_value}" or "fallback"))
      assert(record.after == (active and "{active_key}" or "callee"))
    end
  end}})
  local remember = {producer}("initial", output)
  assert(remember() == (active and "{active_key}" or "callee"))
  assert(table.concat(events, ",") == (active and "{active_events}" or "run,active,call"))
end
"""
        assert execute(runtime(jit), harness.encode()) == (b"", b"")


def test_published_record_stores_remain_separate(jit):
    source = """
local key, output = ...
local record = {x = "one", y = "two"}
stage(record)
record.z = output.active and output.n or "fallback"
record.after = key
return record
"""
    chunk = jit.compile(source)
    rebuilt = reconstruct(chunk, strict=True).source
    assert compare_chunks(chunk, jit.compile(rebuilt)).status == "exact"
    for body in (source, rebuilt):
        harness = f"""
local published
function stage(record)
  assert(record.x == "one" and record.y == "two")
  assert(record.z == nil and record.after == nil)
  published = record
end
local output = setmetatable({{}}, {{__index = function(_, field)
  assert(published and published.z == nil and published.after == nil)
  if field == "active" then return true end
  assert(field == "n")
  return "field"
end}})
local result = (function(...) {body} end)("published-key", output)
assert(result == published and result.z == "field" and result.after == "published-key")
"""
        assert execute(runtime(jit), harness.encode()) == (b"", b"")
