"""Recover computed-table temporaries without changing the order of their lookups."""

import pytest
from pattern_compilers import Compiler
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct

SOURCES = [
    """local a,b=...
return function(row)
  if a[row.id] then b[row.id]={} end
end""",
    """local source, base = ...
return function(rows)
    for k,v in ipairs(rows) do
        v.label=source[v.key] or source[base.default]
    end
end""",
    """local lib=...
return function(row)
    row.extra=lib.read(row,function() return row.key end)
end""",
    """local backup=...
return function(x,key,record)
    local active=record.active
    record.updated=(x.map or {})[key] or backup(record)
    return record,active
end""",
    """local registry=...
return function(key,obj)
    registry.items[key]=registry.items[key] or {}
    registry.items[key]=obj
end""",
    """local registry=...
return function(key,obj)
    local old=registry.items
    old[key]=registry.items[key] or {}
    registry.items[key]=obj
    return old
end""",
    """local lib=...
return function(row)
    local result=lib.read(row,function() return row.key end)
    row.extra=result
    return result
end""",
    """local a,b=...
return function(row)
  local prior=a[row.id]
  if prior then b[row.id]={} end
  return prior
end""",
]


LOOKUP = """
local events={}
local row=setmetatable({}, {__index=function()
  events[#events+1]='read'
  return #events
end})
local a,b={[1]=8},{}
local f=make(a,b)
local r=f(row)
assert(type(b[2])=="table" and b[1]==nil and #events==2)
assert(f(row)==nil and #events==3)
"""
LOAD = """
local count=0
local data=setmetatable({}, {__index=function(_,key)
    count=count+1
    if key=='base' then return 19 end
    return false
end})
local items={{key='a'},{key='base'}}
make(data,{default="base"})(items)
assert(items[1].label==19 and items[2].label==19 and count==3)
"""
CLOSURE = """
local events={}
local row=setmetatable({key=1}, {__newindex=function(t,k,v)
    assert(k=='extra' and v==74)
    events[#events+1]='assignment'
    rawset(t,k,v)
end})
local api={read=function(t,cb)
    assert(t==row and cb()==1)
    row.key=74
    events[#events+1]='read'
    return cb(),80
end}
local answer=make(api)(row)
assert(row.extra==74 and table.concat(events,',')=='read,assignment')
"""
FALLBACK = """
local count=0
local choose=make(function(t) count=count+1;return t.other,43 end)
local a={active=true,other=9}
local b,prev=choose({map={x=0}},'x',a)
assert(a==b and b.updated==0 and count==0 and prev==true)
choose({},'x',a)
assert(a.updated==9 and count==1)
"""
SAVED = """
local first,second,third={},{},{}
local group={first,second,third}
local calls=0
local registry=setmetatable({}, {__index=function()
    calls=calls+1
    return group[calls]
end})
local old=make(registry)('key',7)
assert(type(first.key)=='table' and second.key==nil and third.key==7)
assert(calls==3)
"""
CASES = [
    (0, LOOKUP + "assert(r==nil)"),
    (1, LOAD),
    (2, CLOSURE + "assert(answer==nil)"),
    (3, FALLBACK),
    (4, SAVED + "assert(old==nil)"),
    (5, SAVED + "assert(old==first)"),
    (6, CLOSURE + "assert(answer==74)"),
    (7, LOOKUP + "assert(r==8)"),
]


@pytest.mark.parametrize("profile", ["5.4", "5.5"])
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    "number,checks",
    CASES,
    ids=[
        "tested-index",
        "alternate-index",
        "call-closure",
        "map-fallback",
        "receiver",
        "saved-receiver",
        "saved-call",
        "live-index",
    ],
)
def test_shared_result_slot(profile, mode, number, checks):
    cc = Compiler("target", RELEASES[profile][0], mode)
    cc.provenance()
    source = SOURCES[number]
    original = cc.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, cc.compile(result.source)).status == "exact", result.source
    lua = ARTIFACTS / "x86_64" / profile / "lua"
    for version in (source, result.source):
        program = f"local function make(...)\n{version}\nend\n{checks}\n"
        assert execute([str(lua), "-"], program.encode()) == (b"", b"")


SCENARIOS = [
    """local rows = ...
return function(make_value)
    rows[#rows + 1] = make_value()
end, function(other) rows = other end""",
    """local seen,out=...
return function(value)
  if not seen[value] then
    seen[value]=true
    out[#out+1]=value
  end
end""",
    """local seen,out=...
return function(value,other)
  local alias=seen
  alias[value]=other
  alias=out
  return alias
end""",
    """local seen,out=...
return function(value,other)
  local alias=seen
  alias[value]=other
  alias=out
  alias[#alias+1]=value
end""",
    """local seen,out=...
return function(key,value)
  seen[key]=value
  out[#out+1]=value
end""",
]


@pytest.mark.parametrize("profile", ["5.4", "5.5"])
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("number", [1, 4])
def test_mark_and_append_use_one_scratch_window(profile, mode, number):
    cc = Compiler("target", RELEASES[profile][0], mode)
    cc.provenance()
    body = SCENARIOS[number]
    original = cc.compile(body)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, cc.compile(result.source)).status == "exact", result.source
    lua = ARTIFACTS / "x86_64" / profile / "lua"
    for text in (body, result.source):
        program = """
local function build(...)
SOURCE
end
local events={}
local seen=setmetatable({}, {__newindex=function(t,k,v)
    events[#events+1]="set";rawset(t,k,v)
end})
local out=setmetatable({}, {__len=function(t)
    events[#events+1]="len";return 2
end,__newindex=function(t,k,v)
    events[#events+1]="append";rawset(t,k,v)
end})
build(seen,out)("x",17)
assert(table.concat(events,",")=="set,len,append")
if KIND==1 then assert(seen.x==true and out[3]=="x")
else assert(seen.x==17 and out[3]==17) end
""".replace("SOURCE", text).replace("KIND", str(number))
        assert execute([str(lua), "-"], program.encode()) == (b"", b"")


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("number", [2, 3])
def test_explicit_receiver_keeps_its_debug_binding(mode, number):
    cc = Compiler("target", RELEASES["5.4"][0], mode)
    cc.provenance()
    original = cc.compile(SCENARIOS[number])
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, cc.compile(result.source)).status == "exact"
    if mode == "debug":
        assert "local alias = seen" in result.source
