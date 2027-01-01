"""A historical LuaJIT 2.0 dump can omit all constructor field reservations."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import listing, reconstruct

RECORD = """
local ops = {
    base = base,
    first = function(v) return base+v end,
    second = function(v) return v end,
    last = function() return 42 end
}
return ops
"""
CHECKS = """
local token = {}
local ops, other = run(5), run(8)
assert(ops ~= other and ops.first ~= other.first)
assert(ops.first ~= ops.second and ops.second ~= ops.last)
assert(ops.base == 5 and other.base == 8)
assert(ops.first(4) == 9 and other.first(4) == 12)
assert(ops.second(token) == token and ops.last() == 42)
ops.base = token
assert(ops.first(4) == 9 and other.base == 8)
"""


@pytest.fixture(params=["strip", "debug"])
def writer(request):
    compiler = Compiler("luajit", "luajit-2.0-2024-01-fr1", request.param)
    compiler.provenance()
    return compiler


@pytest.mark.parametrize("nested", [False, True], ids=["main", "nested"])
def test_return_private_closure_record(writer, nested):
    source = (
        "return function(base) local before=base*2; touch(before); " + RECORD + "end"
        if nested
        else "local base=...; " + RECORD
    )
    driver = (
        "function touch(value) assert(value == 10 or value == 16) end\n"
        "local run=(function() SOURCE end)()\n"
        if nested
        else "local run=function(...) SOURCE end\n"
    )
    original = writer.compile(source)
    ops = listing(original, raw=True)["functions"][int(nested)]["instructions"]
    start = next(i for i, op in enumerate(ops) if op["name"] == "TDUP")
    template, initial = ops[start : start + 2]
    assert template["template"]["hash_entries"] == 0
    assert initial["name"] == "TSETS" and initial["a"] < template["a"]
    for position in range(start + 2, start + 8, 2):
        child, field = ops[position : position + 2]
        assert child["name"] == "FNEW" and field["name"] == "TSETS"
        assert child["objects"][0] < field["objects"][0]

    recovered = reconstruct(original, strict=True)
    assert "local function " in recovered.source and ".first = " in recovered.source
    assert grade(writer, original, recovered) == "exact", recovered.source
    for body in (source, recovered.source):
        assert execute(runtime(writer), (driver.replace("SOURCE", body) + CHECKS).encode()) == (
            b"",
            b"",
        )


@pytest.mark.parametrize("publish", [False, True], ids=["separate-stores", "publication"])
def test_keep_separate_closure_stores(writer, publish):
    source = """
local base,publish=...
local ops={nil}
ops.base=base
PUBLISH
ops.first=function(v) return base+v end
ops.second=function(v) return v end
ops.last=function() return 42 end
return ops
""".replace("PUBLISH", "publish(ops)" if publish else "")
    driver = """
local function create(...) SOURCE end
local published
local function run(base)
    local out = create(base,function(t)
        assert(t.base == base and t.first == nil and t.second == nil and t.last == nil)
        published = t
    end)
    if PUBLISHED then assert(out == published) else assert(published == nil) end
    return out
end
""".replace("PUBLISHED", str(publish).lower())
    original = writer.compile(source)
    recovered = reconstruct(original, strict=True)
    assert ".base =" in recovered.source and ".first =" in recovered.source
    assert grade(writer, original, recovered) == "exact", recovered.source
    for body in (source, recovered.source):
        assert execute(runtime(writer), (driver.replace("SOURCE", body) + CHECKS).encode()) == (
            b"",
            b"",
        )


def test_keep_debug_local_closure_binding(writer):
    source = """
local base=...
local ops={nil}
ops.base=base
local child=function(v) return base+v end
ops.first=child
return ops
"""
    original = writer.compile(source)
    recovered = reconstruct(original, strict=True)
    if writer.mode == "debug":
        assert (
            "local function child" in recovered.source and "ops.first = child" in recovered.source
        )
    assert grade(writer, original, recovered) == "exact", recovered.source


def test_live_mode_keeps_original_store_order(writer):
    source = "local base=...; " + RECORD
    recovered = reconstruct(writer.compile(source), strict=True, jit_live_tables=True)
    assert ".base =" in recovered.source and ".first =" in recovered.source
    original = "".join(f"\\{byte:03d}" for byte in writer.dump(source))
    driver = f"""
local original=assert(loadstring("{original}"))
local run=function(...) {recovered.source} end
local function order(ops)
    local keys={{}}
    for k in pairs(ops) do keys[#keys+1]=k end
    return table.concat(keys,',')
end
assert(order(original(5)) == order(run(5)))
{CHECKS}
"""
    assert execute(runtime(writer), driver.encode()) == (b"", b"")


def test_same_empty_template_from_both_writers(writer):
    source = """
local base=...
local ops={nil}
ops.base=base
local saved=function(v) return base+v end
ops.first=saved
saved=function(v) return v end
ops.second=saved
saved=function() return 42 end
ops.last=saved
return ops
"""
    modern = Compiler("luajit", "luajit-v2.0", writer.mode)
    modern.provenance()
    if writer.mode == "strip":
        assert writer.dump("local base=...;" + RECORD) == modern.dump(source)
    original = modern.compile(source)
    recovered = reconstruct(original, strict=True)
    assert grade(modern, original, recovered) == "exact", recovered.source
    for body in (source, recovered.source):
        driver = "local run=function(...) " + body + " end\n" + CHECKS
        assert execute(runtime(modern), driver.encode()) == (b"", b"")


def test_reassigned_capture_before_private_record(writer):
    source = (
        """
local base,watch=...
local function snapshot() return base end
watch(snapshot)
base=base+10
"""
        + RECORD
    )
    driver = """
local create=function(...) SOURCE end
local function run(value)
    local saved
    local ops=create(value,function(snapshot)
        assert(snapshot() == value)
        saved=snapshot
    end)
    assert(saved() == value+10 and ops.base == value+10)
    assert(ops.first(4) == value+14)
    assert(ops.second(saved) == saved and ops.last() == 42)
    return ops
end
local a,b=run(5),run(8)
assert(a ~= b and a.first ~= b.first)
assert(a.first(4) == 19 and b.first(4) == 22)
"""
    original = writer.compile(source)
    recovered = reconstruct(original, strict=True)
    assert grade(writer, original, recovered) == "exact", recovered.source
    for body in (source, recovered.source):
        assert execute(runtime(writer), driver.replace("SOURCE", body).encode()) == (b"", b"")
