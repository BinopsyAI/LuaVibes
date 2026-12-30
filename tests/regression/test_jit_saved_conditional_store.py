"""A store's saved receiver and lazy result must release their shared window."""

import pytest
from build_dialects import HISTORICAL, NATIVE_JIT, OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct, references


@pytest.fixture(params=[*NATIVE_JIT, *HISTORICAL])
def jit(request):
    if not (OUT / request.param / "build.json").is_file():
        pytest.skip("optional LuaJIT writer")
    return Compiler("luajit", request.param, "strip")


@pytest.mark.parametrize("upvalue", [False, True])
@pytest.mark.parametrize("address", ["t[a][b]", "t[a].child"])
def test_saved_receiver_and_lazy_value_release_slots(jit, upvalue, address):
    prefix = "local t={}; return function(a,b)" if upvalue else "return function(t,a,b)"
    source = (
        f"{prefix} t[a]=t[a] or {{}}; {address}={address} or {{}}; "
        f"do local x={address}; observe(function() return x end) end; "
        f"return {address} end"
    )
    original = jit.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, jit.compile(result.source)).status == "exact"
    frame = references(original)["functions"][1]
    captures = {x["target"] for x in frame["references"] if x["role"] == "capture"}
    assert captures == ({"R2"} if upvalue else {"R3"})
    # Compare the closure's value and the next result to exercise the reuse.
    args = '"a","child"' if upvalue else '{}, "a","child"'
    for text in (source, result.source):
        harness = f"""
local sink
function observe(fn) sink=fn end
local f=(function()
{text}
end)()
local got=f({args})
assert(type(got)=="table" and sink()==got)
"""
        assert execute(runtime(jit), harness.encode()) == (b"", b"")


def test_saved_receiver_is_read_before_rhs(jit):
    source = """
return function(t,a,b)
    t[a][b]=t[a][b] or fallback()
    local x=t[a][b]
    return function() return x end
end
"""
    original = jit.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, jit.compile(result.source)).status == "exact"
    for text in (source, result.source):
        harness = f"""
local first,second,third,events,result={{}},{{}},{{}},{{}},{{}}
function fallback()
    events[#events+1]="fallback"
    return result
end
local reads=0
local proxy=setmetatable({{}},{{__index=function()
    reads=reads+1
    events[#events+1]=reads
    return ({{first,second,third}})[reads]
end}})
third.child=7
local f=(function()
{text}
end)()
local read=f(proxy,"branch","child")
assert(first.child==result and second.child==nil and read()==7)
assert(table.concat(events,",")=="1,2,fallback,3")
"""
        assert execute(runtime(jit), harness.encode()) == (b"", b"")


def test_saved_receiver_that_outlives_store(jit):
    source = """
return function(t,a,b)
    local saved=t[a]
    saved[b]=t[a][b] or {}
    observe(saved)
    return saved
end
"""
    original = jit.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, jit.compile(result.source)).status == "exact"
    for text in (source, result.source):
        harness = f"""
local original={{}}
function observe(x) assert(x==original) end
local f=(function()
{text}
end)()
local saved=f({{branch=original}},"branch","child")
assert(saved==original and type(saved.child)=="table")
"""
        assert execute(runtime(jit), harness.encode()) == (b"", b"")
