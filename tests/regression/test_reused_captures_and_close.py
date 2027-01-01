"""Distinguish a later recursive closure from its closed predecessor."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct


@pytest.mark.parametrize("release", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_later_recursive_function_sharing_a_closed_register(release, mode):
    source = """
local t=...
do
    local function a(n)return n+1 end
    local function b(n)return n+2 end
    t.read=function()return a,b end
end
do
    local function a(n) if n==0 then return 1 end return a(n-1) end
    local function b(n) if n==0 then return a(0) end return b(n-1) end
    t.recurse=function()return a,b end
end
return t
"""
    compiler = Compiler("luajit", release, mode)
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True)
    assert recovered.generated_functions == 0
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    driver = """
local create=function(...) SOURCE end
local t=create({})
local a,b=t.read()
local x,y=t.recurse()
assert(a~=x and b~=y)
assert(a(9)==10 and b(9)==11)
assert(x(5)==1 and y(5)==1)
assert(a(9)==10 and b(9)==11)
"""
    for s in (source, recovered.source):
        assert execute(runtime(compiler), driver.replace("SOURCE", s).encode()) == (b"", b"")


@pytest.mark.parametrize("release", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
def test_open_cell_is_updated_in_place(release):
    source = """
local current=function()return "first" end
local read=function()return current end
local saved=read()
current=function(n)
   if n==0 then return "new" end
   return current(n-1)
end
return read,saved,current
"""
    compiler = Compiler("luajit", release, "strip")
    recovered = reconstruct(compiler.compile(source), strict=True)
    driver = """
local read,saved,now=(function() SOURCE end)()
assert(read()==now and saved~=now)
assert(saved()=="first" and now(4)=="new")
"""
    for s in (source, recovered.source):
        assert execute(runtime(compiler), driver.replace("SOURCE", s).encode()) == (b"", b"")


@pytest.mark.parametrize("release", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
@pytest.mark.parametrize("size", [16, 138])
def test_early_native_key_after_a_large_rhs(release, size):
    cc = Compiler("luajit", release, "strip")
    entries = ",".join(f'k{i}=f("v{i}")' for i in range(size))
    source = "local t={}; t.self=function()return t end; t.members={" + entries + "};return t"
    chunk = cc.compile(source)
    recovered = reconstruct(chunk, strict=True)
    assert compare_chunks(chunk, cc.compile(recovered.source)).status == "exact"
    codes = listing(chunk)["functions"][0]["instructions"]
    assert codes[-3]["name"] == "TSETS"
    harness = """
local count=0
function f(x)
   assert(x=="v"..count)
   count=count+1
   return x
end
local t=(function() SOURCE end)()
assert(t.self()==t and t.members.k0=="v0" and count==SIZE)
"""
    for program in (source, recovered.source):
        assert execute(
            runtime(cc), harness.replace("SOURCE", program).replace("SIZE", str(size)).encode()
        ) == (b"", b"")


@pytest.mark.parametrize(
    "compiler",
    [
        Compiler("puc", "5.1.5", "strip"),
        Compiler("lnum", "lnum32", "strip"),
        Compiler("puc", "5.1.5", "debug"),
    ],
)
@pytest.mark.parametrize("outer", ["local outer=1", ""])
def test_final_explicit_close_before_implicit_return(compiler, outer):
    source = outer + "\ndo local value=2; get=function() return value end end"
    chunk = compiler.compile(source)
    recovered = reconstruct(chunk, strict=True)
    assert compare_chunks(chunk, compiler.compile(recovered.source)).status == "exact"
    rows = recovered.source_map["lines"]
    assert any(row["kind"] == "end" and row["pc"] == len(chunk.main.code) - 1 for row in rows)
    for program in (source, recovered.source):
        harness = "local init=function() " + program + " end; init(); assert(get()==2)"
        assert execute(runtime(compiler), harness.encode()) == (b"", b"")
