"""LuaJIT parallel field clearing before a reclaimed call frame."""

import re

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

RELEASES = ["luajit-2.0-2024-01-fr1", "luajit-v2.0", "luajit-v2.1", "luajit-fr1"]
FIELD_PAIR = re.compile(r"(?m)^  \w+\.start, \w+\.stop = nil$")
PARALLEL = re.compile(r"(?m)^ +\w+(?:\.|\[).+, .+ = nil$")


@pytest.fixture(params=RELEASES)
def release(request):
    return request.param


@pytest.fixture(params=["debug", "strip"])
def compiler(request, release):
    result = Compiler("luajit", release, request.param)
    result.provenance()
    return result


def check(compiler, source, driver):
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    if compiler.mode == "strip":
        assert compiler.dump(source) == compiler.dump(rebuilt.source), rebuilt.source
    for body in (source, rebuilt.source):
        text = f"local function make(...)\n{body}\nend\n{driver}\n"
        assert execute(runtime(compiler), text.encode()) == (b"", b"")
    return rebuilt.source


@pytest.mark.parametrize(
    "before,clear,expected",
    [
        pytest.param("", "t.start,t.stop=nil", "stop,start,read", id="single-nil"),
        pytest.param("", "t.start,t.stop=nil,nil", "stop,start,read", id="multiple-nils"),
        pytest.param("", "t.start,t.stop,t.last=nil", "last,stop,start,read", id="omitted-values"),
        pytest.param(
            "local a=t.stop; local b=t.start",
            "t.start,t.stop=nil,nil",
            "stop,start,read",
            id="reused-in-reverse-order",
        ),
        pytest.param("local a=t.start", "t.stop,t.start=nil", "start,stop,read", id="one-reused"),
        pytest.param("", "t.start,t.start=nil", "start,start,read", id="repeated-key"),
        pytest.param("", "t.start,u.stop=nil,nil", "stop,start,read", id="two-receivers"),
        pytest.param("", "t[1],t[2]=nil,nil", "2,1,read", id="integer-keys"),
        pytest.param("", "t[k],t.stop=nil,nil", "stop,dynamic,read", id="local-key"),
        pytest.param(
            "local k=lib.key()",
            "t[k],t.stop=nil,nil",
            "key,stop,dynamic,read",
            id="saved-key",
        ),
        pytest.param(
            "", "t[lib.key()],t.stop=nil,nil", "key,stop,dynamic,read", id="computed-first-key"
        ),
        pytest.param(
            "", "t.start,t[lib.key()]=nil,nil", "key,dynamic,start,read", id="computed-last-key"
        ),
    ],
)
def test_parallel_nil_fields(compiler, before, clear, expected):
    source = f"""local lib=...
return function(t,u,k)
 {before}
 {clear}
 lib.read(t)
 return t
end"""
    driver = f"""
local trace={{}}
local function note(value) trace[#trace+1]=value end
local function write(_,key,value)
 assert(value==nil)
 note(tostring(key))
end
local t=setmetatable({{}},{{__newindex=write}})
local u=setmetatable({{}},{{__newindex=write}})
local run=make({{read=function(value) assert(value==t); note('read') end,
 key=function() note('key'); return 'dynamic' end}})
assert(run(t,u,'dynamic')==t)
assert(table.concat(trace,',')=='{expected}')
"""
    rebuilt = check(compiler, source, driver)
    assert PARALLEL.search(rebuilt), rebuilt


@pytest.mark.parametrize(
    "call",
    [
        pytest.param("read(t); return t", id="global-call"),
        pytest.param("return lib.read(t)", id="tail-call"),
        pytest.param("local x=lib.read(t); return {row=x}", id="call-before-record"),
    ],
)
def test_reclaimed_call_base(compiler, call):
    source = f"""local lib=...
return function(t)
 t.start,t.stop=nil,nil
 {call}
end"""
    driver = """
local t={start=2,stop=3}
local visited=0
function read(value)
 assert(value==t and value.start==nil and value.stop==nil)
 visited=visited+1
 return value
end
local result=make({read=read})(t)
assert((result==t or result.row==t) and visited==1)
"""
    assert FIELD_PAIR.search(check(compiler, source, driver))


def test_captured_table_and_key_mutate_during_first_store(compiler):
    source = """local lib=...
return function(t,k)
 local function redirect(new_t,new_k) t=new_t; k=new_k end
 lib.register(redirect)
 t[k],t.stop=nil,nil
 lib.read(t)
 return t,k
end"""
    driver = """
local redirect
local first_writes=0
local replacement={original=2,updated=3}
local original=setmetatable({}, {__newindex=function(_,key,value)
 assert(key=='stop' and value==nil)
 first_writes=first_writes+1
 redirect(replacement,'updated')
end})
local run=make({register=function(f) redirect=f end, read=function(t)
 assert(t==replacement and t.original==2 and t.updated==nil)
end})
local table_after,key_after=run(original,'original')
assert(table_after==replacement and key_after=='updated' and first_writes==1)
"""
    rebuilt = check(compiler, source, driver)
    assert PARALLEL.search(rebuilt), rebuilt


def test_computed_receiver_saved_before_first_store(compiler):
    source = """local lib=...
return function(t)
 t.obj.start,t.stop=nil,nil
 lib.read(t)
 return t
end"""
    driver = """
local nested={start=1}
local replacement={start=2}
local trace={}
local t=setmetatable({},{
 __index=function(_,key)
  assert(key=='obj')
  trace[#trace+1]='get'
  return nested
 end,
 __newindex=function(self,key,value)
  assert(key=='stop' and value==nil)
  trace[#trace+1]='clear'
  rawset(self,'obj',replacement)
 end,
})
local run=make({read=function(value)
 assert(value.obj==replacement and replacement.start==2 and nested.start==nil)
 trace[#trace+1]='read'
end})
assert(run(t)==t and table.concat(trace,',')=='get,clear,read')
"""
    rebuilt = check(compiler, source, driver)
    assert PARALLEL.search(rebuilt), rebuilt


@pytest.mark.parametrize(
    "clear,result",
    [
        pytest.param("t.stop=nil; t.start=nil", "t", id="sequential-primitive-stores"),
        pytest.param("do local x,y; t.stop=y; t.start=x end", "t", id="new-keys-in-store-order"),
        pytest.param("local x,y; t.stop=y; t.start=x", "t,x,y", id="live-nil-slots"),
    ],
)
def test_keeps_separate_field_stores(compiler, clear, result):
    source = f"""local lib=...
return function(t)
 {clear}
 lib.read(t)
 return {result}
end"""
    driver = """
local seen={}
local t=setmetatable({}, {__newindex=function(_,key,value)
 assert(value==nil)
 seen[#seen+1]=key
end})
local run=make({read=function(x) assert(x==t); seen[#seen+1]='read' end})
local out,a,b=run(t)
assert(out==t and a==nil and b==nil and table.concat(seen,',')=='stop,start,read')
"""
    rebuilt = check(compiler, source, driver)
    assert not PARALLEL.search(rebuilt), rebuilt


def test_knil_includes_adjacent_local_bindings(compiler):
    source = """local lib=...
return function(t)
 local x,y,record
 t.start,t.stop=nil
 x,y=lib.read(t)
 record={x,y}
 return record
end"""
    driver = """
local t={start=2,stop=3}
local run=make({read=function(value)
 assert(value==t and t.start==nil and t.stop==nil)
 return 'left','right'
end})
local record=run(t)
assert(#record==2 and record[1]=='left' and record[2]=='right')
"""
    assert FIELD_PAIR.search(check(compiler, source, driver))


def test_captured_nil_bindings_remain_live(compiler):
    source = """local lib=...
return function(t)
 local x,y
 local function report() return x,y end
 lib.keep(report)
 t.stop=y; t.start=x
 lib.read(t)
 return t,report
end"""
    driver = """
local seen, keep={},nil
local t=setmetatable({}, {__newindex=function(_,key,value)
 assert(value==nil)
 seen[#seen+1]=key
end})
local run=make({keep=function(f) keep=f end,read=function(value) assert(value==t) end})
local value,report=run(t)
assert(value==t and report==keep and select('#',report())==2)
local x,y=report()
assert(x==nil and y==nil and table.concat(seen,',')=='stop,start')
"""
    rebuilt = check(compiler, source, driver)
    assert not PARALLEL.search(rebuilt), rebuilt


def test_reader_with_existing_keys_and_nested_record(release):
    compiler = Compiler("luajit", release, "strip")
    compiler.provenance()
    source = """local lib=...
return function(a,b,t,c)
 local x,y
 local first=t.start
 local last=t.stop
 t.start,t.stop=nil,nil
 x,y=lib.read(a,b,t,c)
 if x==flag.ok then
  local n=#y or 0
  local out={meta={data={n=last or 0}},extra={}}
  return out,n,first
 end
end"""
    driver = """
flag={ok={}}
local t={start=13,stop=21}
local run=make({read=function(a,b,subject,c)
 assert(a==1 and b==2 and subject==t and c==3)
 assert(t.start==nil and t.stop==nil)
 return flag.ok,{1,2,3,4}
end})
local out,n,first=run(1,2,t,3)
assert(out.meta.data.n==21 and type(out.extra)=='table' and n==4 and first==13)
"""
    assert FIELD_PAIR.search(check(compiler, source, driver))
