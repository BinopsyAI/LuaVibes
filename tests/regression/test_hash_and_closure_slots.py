"""Lua 5.1 hash order and closed result slots before later recursive declarations."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(
    params=[
        (family, release, mode)
        for family, release in (("puc", "5.1.5"), ("lnum", "lnum32"))
        for mode in ("debug", "strip")
    ]
)
def writer(request):
    return Compiler(*request.param)


def exercise(cc, source, checks, exact=True):
    chunk = cc.compile(source)
    recovered = reconstruct(chunk, strict=True)
    if exact:
        assert compare_chunks(chunk, cc.compile(recovered.source)).status == "exact"
    for version in (source, recovered.source):
        program = "local run=function(...)\n" + version + "\nend\n" + checks
        assert execute(runtime(cc), program.encode()) == (b"", b"")
    return recovered.source


def test_mixed_hash_stores_keep_last_value(writer):
    source = """return function(t,k,p)
        return {literal=f(1),[k]=f(2),fixed=f(3),[p]=f(4)}
    end"""
    exercise(
        writer,
        source,
        """
local n=0
function f(v)
    n=n+1
    assert(v==n)
    return v
end
local t=run()({},'literal','fixed')
assert(t.literal==2 and t.fixed==4 and n==4)
n=0
t=run()({},'same','same')
assert(t.same==4 and t.literal==1 and t.fixed==3)
""",
    )


def test_dynamic_key_precedes_named_fields_and_remains_in_nested_list(writer):
    source = """local t,source=...
return function(arg,flag)
    local key=flag and 'a' or 'b'
    notify('c',key,t.key)
    return {{first={[t.key]=source:get(0),fixed=source:get(1),[key]=source:get(2)},second={name='n',v=source:get(arg)}}}
end"""
    exercise(
        writer,
        source,
        """
local trace={}
local keys=setmetatable({}, {__index=function(t,k) trace[#trace+1]="k" return "a" end})
function notify(k,v,w) assert(k=="c" and w=="a") end
local source={get=function(self,index)
    trace[#trace+1]=index
    return index,100
end}
local example=run(keys,source)
local value=example(3,true)
assert(table.concat(trace)=="kk0123" and #value==1)
assert(value[1].first.a==2 and value[1].first.fixed==1 and value[1].second.v==3)
trace={}
local b=example(4,false)
assert(table.concat(trace)=="kk0124" and b[1].first.a==0 and b[1].first.b==2)
""",
    )


def test_assignment_after_publication_is_not_a_constructor_field(writer):
    source = """local t={ready=make(1)}
observe(t)
t[next_key()]=make(2)
return t"""
    exercise(
        writer,
        source,
        """
local retained
function make(i)
    if i==2 then assert(retained.ready==1) end
    return i
end
function next_key() assert(retained.ready==1) return 'ready' end
function observe(t) assert(t.ready==1) retained=t end
assert(run().ready==2)
""",
        exact=False,
    )


def test_open_table_in_both_arms_precedes_recursive_local(writer):
    source = """local out=...
return function(flag,...)
    if flag then out={other(...)} else out={...} end
    if check(flag) then
        local function self(n)
            if n>0 then return self(n-1) end
            return out
        end
        save(self)
    end
end"""
    exercise(
        writer,
        source,
        """
local captures={}
function save(f) captures[#captures+1]=f end
function other(...) return "start",... end
function check()return true end
local f=run()
f(true,1,nil,3)
local v=captures[1](4)
assert(v[1]=="start"and v[2]==1 and v[3]==nil and v[4]==3)
f(false,2,nil,5)
assert(captures[1]~=captures[2])
assert(captures[1](2)==captures[2](1))
local w=captures[2](2)
assert(w~=v and w[1]==2 and w[2]==nil and w[3]==5)
""",
    )


def test_existing_mutable_closure_slot_is_not_shadowed(writer):
    exercise(
        writer,
        """
local previous
local read=function()return previous end
if ... then
    previous=function(n)
        if n==0 then return 'done' end
        return previous(n-1)
    end
end
return previous,read
""",
        """
local f,read=run(true)
assert(f==read() and f(4)=='done')
local empty,again=run(false)
assert(empty==nil and again()==nil)
""",
        exact=False,
    )


@pytest.mark.parametrize("release", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
def test_new_table_upvalue_before_numeric_loop(release):
    exercise(
        Compiler("luajit", release, "strip"),
        """
local cache={}
return function()
    cache={}
    for i=1,4 do cache[i]=0 end
    return cache
end
""",
        """
local draw=run()
local a,b=draw(),draw()
assert(a~=b and #a==4 and #b==4)
for i=1,4 do assert(a[i]==0 and b[i]==0) end
""",
    )
