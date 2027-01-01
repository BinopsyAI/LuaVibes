"""Parallel LuaJIT field assignments ending in a short-circuit expression."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(params=["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
def release(request):
    return request.param


def check(release, source, harness):
    for mode in ("strip", "debug"):
        writer = Compiler("luajit", release, mode)
        writer.provenance()
        original = writer.compile(source)
        result = reconstruct(original, strict=True)
        assert grade(writer, original, result) == "exact", result.source
        if mode == "strip":
            assert writer.dump(source) == writer.dump(result.source)
        for body in (source, result.source):
            script = f"local function make(...)\n{body}\nend\n{harness}\n"
            assert execute(runtime(writer), script.encode()) == (b"", b"")
    return result.source


@pytest.mark.parametrize("last", ["c or 1", "c and 1", "c or 'x'", "c and 1 or 0", "c or supply()"])
def test_reverse_writes_and_lazy_last_result(release, last):
    s = f"return function(t,a,b,c) t.left,t.middle,t.right=a,b,{last};return t end"
    check(
        release,
        s,
        f"""
local apply=make()
for i=1,4 do
 local c=({{false,0,true}})[i]
 local calls=0
 function supply() calls=calls+1;return 42,nil,'ignored' end
 local expected={last}
 local times=calls
 calls=0
 local order={{}}
 local t=setmetatable({{}},{{__newindex=function(self,key,x)
  order[#order+1]=key
  rawset(self,key,x)
 end}})
 assert(apply(t,false,'mid',c)==t)
 assert(t.left==false and t.middle=='mid' and t.right==expected)
 assert(calls==times and table.concat(order,',')=='right,middle,left')
end
""",
    )


def test_callback_sees_unassigned_table_after_earlier_values_were_saved(release):
    source = """return function(t,a,b,c)
 register(function() a=3; b=4 end)
 t.left,t.middle,t.right=a,b,c or next_item()
 return t
end"""
    check(
        release,
        source,
        """
local mutate
local t={}
function register(f) mutate=f end
function next_item() assert(next(t)==nil);mutate();return 5,6 end
assert(make()(t,1,2,false)==t)
assert(t.left==1 and t.middle==2 and t.right==5)
""",
    )


def test_standalone_writes_with_live_locals(release):
    source = """return function(t,a,b,c)
 local x,y=a,b
 t.right=c or 1
 t.middle=y
 t.left=x
 return x,y
end"""
    out = check(
        release,
        source,
        """
local t={}
local x,y=make()(t,2,3,nil)
assert(x==2 and y==3 and t.right==1 and t.left==2 and t.middle==3)
""",
    )
    assert ".left," not in out
