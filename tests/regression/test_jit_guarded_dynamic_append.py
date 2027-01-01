"""LuaJIT guarded arithmetic must preserve dynamic store addresses."""

import pytest
from build_dialects import HISTORICAL, NATIVE_JIT, OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=[*NATIVE_JIT, *HISTORICAL])
def jit(request):
    if not (OUT / request.param / "build.json").is_file():
        pytest.skip("optional LuaJIT writer")
    return Compiler("luajit", request.param, "strip")


def test_guarded_dynamic_arithmetic_releases_both_slots(jit):
    source = """
return function(a,b,d,t)
    local k=lib.key()
    t[a].row[k]=(t[a].row[k] or 0)+d
    t[b].row[k]=(t[b].row[k] or 0)+d
    return t
end
"""
    original = jit.compile(source)
    rebuilt = reconstruct(original, strict=True).source
    assert compare_chunks(original, jit.compile(rebuilt)).status == "exact"
    assert rebuilt.count("] = (") == 2


def test_guarded_dynamic_arithmetic_keeps_evaluation_order(jit):
    source = """
return function(a,b,d,t)
    local k=lib.key()
    local function change(value) k=value end
    register(change)
    t[a].row[k]=(t[a].row[k] or 0)+d
    t[b].row[k]=(t[b].row[k] or 0)+d
    return t
end
"""
    original = jit.compile(source)
    rebuilt = reconstruct(original, strict=True).source
    assert compare_chunks(original, jit.compile(rebuilt)).status == "exact"
    for text in (source, rebuilt):
        harness = f"""
local events = {{}}
local function log(event) events[#events+1]=event end
local change
function register(fn) change=fn end
lib={{key=function() log("key"); return "old" end}}

local function destination(label)
    return setmetatable({{}}, {{__newindex=function(self,key,value)
        log(label..":"..key)
        rawset(self,key,value)
    end}})
end
local first, second = destination("write-a"), destination("write-b")
local sources = {{
    a=setmetatable({{}}, {{__index=function(_,key)
        log("read-a:"..key)
        change("during-read")
        return setmetatable({{}}, {{__add=function(_,delta)
            log("add")
            change("late")
            return 10+delta
        end}})
    end}}),
    b=setmetatable({{}}, {{__index=function(_,key)
        log("read-b:"..key)
        change("final")
        return false
    end}}),
}}
local destinations={{a=first,b=second}}
local counts={{a=0,b=0}}
local t=setmetatable({{}}, {{__index=function(_,key)
    counts[key]=counts[key]+1
    log(key..counts[key])
    return setmetatable({{}}, {{__index=function(_,field)
        log(field)
        return counts[key]==1 and destinations[key] or sources[key]
    end}})
end}})
local f=(function()
{text}
end)()
assert(f("a","b",3,t)==t)
assert(first.late==13 and second.final==3 and first.old==nil and second.late==nil)
assert(table.concat(events,",")==
    "key,a1,row,a2,row,read-a:old,add,write-a:late,b1,row,b2,row,read-b:late,write-b:final")
"""
        assert execute(runtime(jit), harness.encode()) == (b"", b"")


def test_guarded_dynamic_arithmetic_keeps_live_receiver_result_and_key_snapshot(jit):
    source = """
return function(a,d,t)
    local k=lib.key()
    local function change(value) k=value end
    register(change)
    local key=k
    local dst=t[a].row
    local n=t[a].row[k] or 0
    dst[key]=n+d
    return dst,n
end
"""
    original = jit.compile(source)
    rebuilt = reconstruct(original, strict=True).source
    assert compare_chunks(original, jit.compile(rebuilt)).status == "exact"
    for text in (source, rebuilt):
        harness = f"""
local change
function register(fn) change=fn end
lib={{key=function() return "old" end}}
local target={{}}
local initial=setmetatable({{}},{{__add=function(_,delta)
    change("late")
    return 5+delta
end}})
local reads=0
local t=setmetatable({{}},{{__index=function()
    reads=reads+1
    return {{row=reads==1 and target or {{old=initial}}}}
end}})
local f=(function()
{text}
end)()
local dst,n=f("a",7,t)
assert(dst==target and n==initial)
assert(reads==2 and target.old==12 and target.late==nil)
"""
        assert execute(runtime(jit), harness.encode()) == (b"", b"")


def test_guarded_dynamic_arithmetic_keeps_live_in_place_result(jit):
    original = jit.compile("""
return function(a,d,t)
    local k=lib.key()
    local dst=t[a].row
    local n=t[a].row[k] or 0
    n=n+d
    dst[k]=n
    return dst,n
end
""")
    rebuilt = reconstruct(original, strict=True).source
    assert compare_chunks(original, jit.compile(rebuilt)).status == "exact"
