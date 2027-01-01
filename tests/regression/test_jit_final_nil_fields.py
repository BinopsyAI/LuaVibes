"""Parallel nil fields whose native keys were interned in source order."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(params=["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
def release(request):
    return request.param


def check(release, source, test):
    for mode in ("strip", "debug"):
        compiler = Compiler("luajit", release, mode)
        compiler.provenance()
        original = compiler.compile(source)
        recovered = reconstruct(original, strict=True)
        assert grade(compiler, original, recovered) == "exact", recovered.source
        if mode == "strip":
            assert compiler.dump(source) == compiler.dump(recovered.source)
        for body in (source, recovered.source):
            snippet = f"local function make(...)\n{body}\nend\n{test}"
            assert execute(runtime(compiler), snippet.encode()) == (b"", b"")
    return recovered.source


@pytest.mark.parametrize("scope", ["", "local ", "captured"])
def test_clear_fields_before_append(release, scope):
    loop = """for k,row in pairs(rows) do
 row.key=k
 row.low,row.high=nil,nil
 target[#target+1]=row
end
return target"""
    if scope == "captured":
        source = "local target=...;return function() " + loop + " end"
        run = "make({})()"
    else:
        source = scope + "target={};" + loop
        run = "make()"
    check(
        release,
        source,
        f"""
local trace={{}}
local row=setmetatable({{}},{{__newindex=function(t,k,v)
 trace[#trace+1]=k
 rawset(t,k,v)
end}})
rows={{item=row}}
local result={run}
assert(#result==1 and result[1]==row and row.key=="item")
assert(table.concat(trace,",")=="key,high,low")
""",
    )


@pytest.mark.parametrize("clear", ["t.a,t.b=nil", "t.a,t.b=nil,nil", "t.a,t.b,t.c=nil"])
def test_final_store_order_and_arity(release, clear):
    expected = "c,b,a" if "t.c" in clear else "b,a"
    check(
        release,
        f"return function(t) {clear} end",
        f"""
local trace={{}}
local t=setmetatable({{}},{{__newindex=function(self,k,v)
 assert(v==nil)
 trace[#trace+1]=k
end}})
assert(select("#",make()(t))==0)
assert(table.concat(trace,",")=="{expected}")
""",
    )


@pytest.mark.parametrize("tail", ["", "return x,y"])
def test_sequential_nil_writes_remain_separate(release, tail):
    source = f"return function(t) local x,y; t.b=y; t.a=x; {tail} end"
    result = check(
        release,
        source,
        f"""
local seen={{}}
local t=setmetatable({{}},{{__newindex=function(_,k,v)
 assert(v==nil)
 seen[#seen+1]=k
end}})
assert(select("#",make()(t))=={2 if tail else 0})
assert(table.concat(seen,",")=="b,a")
""",
    )
    assert ".a," not in result


def test_aliased_receivers_and_mutation_during_first_write(release):
    source = """return function(t,other)
 local function swap(v) t=v end
 observe(swap)
 t.a,other.b=nil,nil
 return t
end"""
    check(
        release,
        source,
        """
local swap
function observe(f) swap=f end
local replacement={a=3}
local t=setmetatable({},{__newindex=function(_,k,v)
 assert(k=="b" and v==nil)
 swap(replacement)
end})
assert(make()(t,t)==replacement and replacement.a==nil)
""",
    )
