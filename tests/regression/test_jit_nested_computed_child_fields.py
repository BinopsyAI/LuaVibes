"""Recover nested records when a LuaJIT writer erases dynamic TDUP names."""

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import load, reconstruct


@pytest.fixture(
    params=[
        "luajit-2024-01-fr1",
        "luajit-2024-01-fr2",
        "luajit-beta3-fr1",
        "luajit-2.0-2024-01-fr1",
    ]
)
def writer(request):
    release = request.param
    if not (OUT / release / "build.json").is_file():
        pytest.skip("optional LuaJIT compiler")
    compiler = Compiler("luajit", release, "strip")
    compiler.provenance()
    return compiler


def program(body):
    return f"""
return function(self, k, field, a, b, c, observe)
  {body}
  return a, b, c
end
"""


def check_behavior(writer, raw, recovered, checks):
    binary = "".join(f"\\{byte:03d}" for byte in raw)
    harness = f"""
local original = assert(loadstring("{binary}"))()
local recovered = (function() {recovered} end)()
for _, run in ipairs({{original, recovered}}) do
  local log = ""
  local data = {{}}
  local map = setmetatable({{}}, {{__newindex = function(_, key, value)
    assert(key == "fixed")
    log = log .. "write,"
    data[key] = value
  end}})
  local proxy = setmetatable({{}}, {{__index = function(_, key)
    assert(key == "map")
    log = log .. "read,"
    return map
  end}})
  local observed
  local function observe(value)
    assert(not observed)
    observed = value
    log = log .. "observe,"
  end
  local a, b, c = run(proxy, "fixed", "fixed", 4, false, nil, observe)
  assert(a == 4 and b == false and c == nil)
  local value = data.fixed
  {checks}
end
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")


@pytest.mark.parametrize(
    ("constructor", "checks"),
    [
        (
            "{[field]={x=a,y=b,z=c}}",
            "assert(value.fixed.x == 4 and value.fixed.y == false and value.fixed.z == nil)",
        ),
        (
            "{first={x=a},second={y=b},third={z=c}}",
            "assert(value.first.x == 4 and value.second.y == false and next(value.third) == nil)",
        ),
        (
            "{[field]={x=a},fixed={y=b},[k]={z=c}}",
            "assert(next(value.fixed) == nil)",
        ),
        (
            "{[field]={x=a},[k]={y=b},[a]={z=c}}",
            "assert(value.fixed.y == false and next(value[4]) == nil)",
        ),
    ],
)
def test_nested_record_publication(writer, constructor, checks):
    source = program(f"self.map[k] = {constructor}")
    raw = writer.dump(source)
    restored = reconstruct(load(raw), strict=True).source
    assert ".map[arg2] = {" in restored
    assert writer.dump(restored) == raw
    check_behavior(writer, raw, restored, checks + '\nassert(log == "read,write,")')


@pytest.mark.parametrize(
    ("body", "checks"),
    [
        (
            """
local map = self.map
local value = {[field]={x=a}}
local child = {y=b}
observe(child)
value[k] = child
map[k] = value
""",
            """
assert(value.fixed == observed and observed.y == false)
assert(log == "read,observe,write,")
""",
        ),
        (
            """
local map = self.map
local value = {fixed={y=b}}
value.attached = {x=a}
map[k] = value
""",
            """
assert(value.fixed.y == false and value.attached.x == 4)
assert(log == "read,write,")
""",
        ),
        (
            """
local map = self.map
local value = {[field]={x=a}}
value[k] = {y=b}
map[k] = value
""",
            """
assert(value.fixed.y == false)
assert(log == "read,write,")
""",
        ),
    ],
)
def test_adjacent_updates_stay_separate(writer, body, checks):
    raw = writer.dump(program(body))
    restored = reconstruct(load(raw), strict=True).source
    assert ".map[arg2] = {" not in restored
    check_behavior(writer, raw, restored, checks)


def test_saved_adjacent_child_keeps_its_slot(writer):
    raw = writer.dump(
        program("""
local map = self.map
local value = {first={x=a},second={y=b},third={z=c}}
local child = {extra=b}
value[k] = child
map[k] = value
""")
    )
    restored = reconstruct(load(raw), strict=True).source
    assert ".map[arg2] = {" not in restored
    if writer.version == "2.1":
        assert writer.dump(restored) == raw
    check_behavior(
        writer,
        raw,
        restored,
        """
assert(value.fixed.extra == false and value.first.x == 4)
assert(log == "read,write,")
""",
    )


def test_live_mode_keeps_the_individual_child_writes(writer):
    raw = writer.dump(program("self.map[k] = {[field]={x=a,y=b,z=c}}"))
    restored = reconstruct(load(raw), strict=True, jit_live_tables=True).source
    assert ".map[arg2] = {" not in restored
    assert ".x = arg4" in restored
    check_behavior(
        writer,
        raw,
        restored,
        """
assert(value.fixed.x == 4 and value.fixed.y == false and value.fixed.z == nil)
assert(log == "read,write,")
""",
    )
