"""Reclaim result slots at a later capture, loop boundary or constant return."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

SOURCES = [
    """local make=...
return function(stream)
  local state, type1, val
  state={items={},tag=make()}
  while true do
    type1,val=stream:read()
    if type1=='pair' then
       local k,v=decode(val)
       state.items[k]=v
    elseif type1=='reset' then
       observe(state)
       state={items={},tag=make()}
    elseif type1=='end' then
       break
    end
  end
  return state
end""",
    """local cached,reader=...
return function(data)
  for k,v in pairs(data) do
     if v.key and v.key==reader() then
        cached={read=reader,first=v.a,second=v.b}
        return false
     end
  end
end, function() return cached end""",
    """return function(a,b) seen[a]=true; aliases[b]=a; return true end""",
    """return function(v,api)
  local dst
  dst={a=v.key,b=v.label,c=v.kind}
  local tag=v.details.tag
  if tag=='good' then dst.valid=true end
  return dst
end""",
    """local t,make=...
return function(x)
  local next={a=x,code=make()}
  t=next
  return false
end""",
]

NESTED = """
local source=...
return function(row)
    if row.go then
        if row.child:check('x',row.go)~='ready' then
            return row:stop(config.value,'a','b','c')
        end
        return row:save(source:values(row.go,row.child))
    end
    local result={}
    row.child:visit('x','ready',function(value) result[value]=row end)
    return row:save(result)
end
"""


CASES = [
    (
        SOURCES[0],
        """
local next_id=0
local function create()
   next_id=next_id+1
   return next_id
end
local seen={}
function observe(t) seen[#seen+1]=t end
function decode(v) return v,2*v end
local step=0
local stream={}
function stream:read()
   step=step+1
   if step==1 then return 'pair',3 end
   if step==2 then return 'reset' end
   if step==3 then return 'pair',4 end
   assert(step==4)
   return 'end'
end
local result=make(create)(stream)
assert(next_id==2 and seen[1].tag==1 and result.tag==2)
assert(seen[1].items[3]==6 and result.items[3]==nil and result.items[4]==8)
""",
    ),
    (
        SOURCES[1],
        """
local reader=function() return 'match' end
local go,fetch=make({},reader)
local count=0
local item=setmetatable({key='match'},{__index=function(t,k) count=count+1; return k..count end})
assert(go({item})==false)
local value=fetch()
assert(value.read==reader and value.first=='a1' and value.second=='b2')
""",
    ),
    (
        SOURCES[2],
        """
local actions={}
local function record(t,k,v)
   actions[#actions+1]=k
   rawset(t,k,v)
end
seen=setmetatable({},{__newindex=record})
aliases=setmetatable({},{__newindex=record})
assert(make()("key","alias")==true)
assert(table.concat(actions,",")=="key,alias" and seen.key and aliases.alias=="key")
""",
    ),
    (
        SOURCES[3],
        """
local sequence={}
local data=setmetatable({}, {__index=function(t,k)
   sequence[#sequence+1]=k
   if k=='details' then return {tag='good'} end
   return k
end})
local result=make()(data)
assert(result.valid and result.a=='key' and result.b=='label' and result.c=='kind')
assert(table.concat(sequence,",")=="key,label,kind,details")
""",
    ),
    (
        NESTED,
        """
local actions={}
local function record(t) actions[#actions+1]=t end
local row={go=true,child={}}
local source={}
function row.child:check(k,v)
    assert(self==row.child and k=='x' and v==true);record("check");return "ready"
end
function source:values(go,child)
    assert(self==source and go and child==row.child)
    record("values")
    return 4,nil,6
end
function row:save(...)
    record("save")
    assert(self==row)
    return select('#',...),...
end
function row.child:visit(x,y,f) record('visit'); f(8) end
local apply=make(source)
local n,a,b,c=apply(row)
assert(n==3 and a==4 and b==nil and c==6)
row.go=false
local m,t=apply(row)
assert(m==1 and t[8]==row)
assert(table.concat(actions,",")=="check,values,save,visit,save")
""",
    ),
]


@pytest.mark.parametrize(
    "profile",
    ["luajit-v2.0", "luajit-2.0-2024-01-fr1", "luajit-v2.1", "luajit-fr1", "luajit-2024-01-fr1"],
)
@pytest.mark.parametrize(
    "source,checks", CASES, ids=["loop-reset", "upvalue", "global", "move", "nested-method"]
)
def test_late_reuse_and_side_effects(profile, source, checks):
    cc = Compiler("luajit", profile, "strip")
    cc.provenance()
    original = cc.compile(source)
    result = reconstruct(original, strict=True)
    assert grade(cc, original, result) == "exact", result.source
    for version in (source, result.source):
        program = f"local function make(...)\n{version}\nend\n{checks}\n"
        assert execute(runtime(cc), program.encode()) == (b"", b"")


@pytest.mark.parametrize("profile", ["luajit-2024-01-fr1", "luajit-2.0-2024-01-fr1"])
@pytest.mark.parametrize("kind", ["value-retained", "alias", "readback", "distinct-fields"])
def test_published_table_is_not_moved_before_last_use(profile, kind):
    cc = Compiler("luajit", profile, "strip")
    cc.provenance()
    operations = {
        "value-retained": "keep(t); t.y=make_value()",
        "alias": "local alias=t; t.y=make_value(); keep(alias)",
        "readback": "t.y=observe(t.x); keep(t)",
        "distinct-fields": "t.y=make_value(); t.y=t.y+1; keep(t)",
    }
    src = "local dst=...; local t={x={}}; " + operations[kind] + "; dst=t; consume(dst); return dst"
    result = reconstruct(cc.compile(src), strict=True)
    for body in (src, result.source):
        program = (
            """
local held,had_y
function keep(t) held=t;had_y=t.y end
function make_value() return 8 end
function observe(t) assert(type(t)=='table');return 8 end
function consume(t) assert(t==held and t.y==EXPECTED) end
local function build(...)
SOURCE
end
assert(build({})==held and had_y==INITIAL)
""".replace("SOURCE", body)
            .replace("EXPECTED", "9" if kind == "distinct-fields" else "8")
            .replace("INITIAL", {"value-retained": "nil", "distinct-fields": "9"}.get(kind, "8"))
        )
        assert execute(runtime(cc), program.encode()) == (b"", b"")
