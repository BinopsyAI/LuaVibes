"""LuaJIT can reuse a closed register for a new call and its captured result."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.mark.parametrize("release", ["luajit-v2.0", "luajit-v2.1", "luajit-fr1"])
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("two", [False, True])
def test_call_after_close_before_later_capture(release, mode, two):
    compiler = Compiler("luajit", release, mode)
    source = """
local t={}
do
    local x={}
    t.first=function()return x end
    READER_A
end
do
    local y=make({}, {kind='key', f=function(a,b)return a end})
    t.second=function()return y end
    READER_B
end
return t
""".replace("READER_A", "t.a=function()return x end" if two else "").replace(
        "READER_B", "t.b=function()return y end" if two else ""
    )
    chunk = compiler.compile(source)
    recovered = reconstruct(chunk, strict=True)
    assert "make({}, {" in recovered.source
    assert compare_chunks(chunk, compiler.compile(recovered.source)).status == "exact"
    driver = """
local count=0
function make(t,opt)
    count=count+1
    assert(opt.kind=='key')
    t.result=opt.f(7,12)
    return t, true
end
local t=(function() SOURCE end)()
assert(count==1 and t.first()~=t.second())
assert(t.first()==t.first() and t.second().result==7)
assert(not t.a or t.a()==t.first())
assert(not t.b or t.b()==t.second())
print(t.second().result)
"""
    for program in (source, recovered.source):
        assert execute(runtime(compiler), driver.replace("SOURCE", program).encode()) == (
            b"7\n",
            b"",
        )


@pytest.mark.parametrize("release", ["luajit-v2.0", "luajit-v2.1", "luajit-fr1"])
def test_open_capture_keeps_the_saved_function(release):
    compiler = Compiler("luajit", release, "strip")
    original = """
local call=make
local function current() return call end
call=call({}, {reader=current, f=function(x)return x end})
return call,current
"""
    out = reconstruct(compiler.compile(original), strict=True)
    harness = """
function make(t,options)
    assert(options.reader()==make)
    t.n=options.f(42)
    return t
end
local result,read=(function() SOURCE end)()
assert(read()==result and result.n==42)
print(result.n)
"""
    for program in (original, out.source):
        assert execute(runtime(compiler), harness.replace("SOURCE", program).encode()) == (
            b"42\n",
            b"",
        )
