"""LuaJIT writers can omit the reserved names of private computed fields."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

PREFIX = """
local function make(...)
%s
end
local run = make()
local log={}
local function step(x, result)
  log[#log+1]=x
  return result, 'extra'
end
local v = {
  describe=function() return step('D', 'name') end,
  get=function() return step('G', 5) end,
  next=function() return step('N', 3) end,
  k=function() return step('K', 7) end,
  z=20, user=false
}
"""

CASES = [
    (
        "locals",
        """return function(v,a,b)
  local res={kind='x',a=a,b=b,label=v:describe(),value=v:get(),user=v.user,
             flag=v.data and v.data.foo,other=v:next()}
  return res
end""",
        """
for _,data in ipairs({false,{}, {foo=0}}) do
  v.data=data
  local res=run(v,nil,false)
  assert(res.kind=='x' and res.a==nil and res.b==false)
  assert(res.label=='name' and res.value==5 and res.user==false)
  assert(res.flag==(data and data.foo) and res.other==3)
end
assert(table.concat(log)=='DGNDGNDGN')
""",
    ),
    (
        "nested",
        """return function(v)
  local res={u={},v={},w={1,2,3},
    inner={x={a=v:next(),b=v:get()},y={b=v:get(),h=v:next()},
           z={x=v.data and v.z,q=v:k()}}}
  res.read=function()return v end
  return res
end""",
        """
v.data=true
local res=run(v)
local sub=res.inner
assert(res.u~=res.v and #res.w==3 and res.read()==v)
assert(sub.x.a==3 and sub.x.b==5 and sub.y.b==5 and sub.y.h==3)
assert(sub.z.x==20 and sub.z.q==7)
assert(table.concat(log)=='NGGNK')
""",
    ),
    (
        "constant_after_first_read",
        """return function(v)
  local res={a=v and v.one or nil,b=v and v.two or nil,c=v and v.three or nil,tag='ok'}
  return res
end""",
        """
local t=setmetatable({}, {__index=function(_,k)return step(k,k~='two' and k)end})
local a=run(t)
assert(a.a=='one' and a.b==nil and a.c=='three' and a.tag=='ok')
assert(run(false).c==nil and table.concat(log)=='onetwothree')
""",
    ),
    (
        "alternative",
        """return function(v,a,b)
  local res={first=v and 'fixed' or a.x,another=v and 'constant' or b.x,
             flag=v and b or a}
  return res
end""",
        """
local a=setmetatable({}, {__index=function()return step('a',false) end})
local b=setmetatable({}, {__index=function()return step('b',nil) end})
local yes=run(true,a,b)
local no=run(false,a,b)
assert(yes.first=='fixed' and yes.another=='constant' and yes.flag==b)
assert(no.first==false and no.another==nil and no.flag==a)
assert(table.concat(log)=='ab')
""",
    ),
    (
        "escaped",
        """return function(v)
  local res={kind='x'}
  observe(res)
  res.data=v.data and v.data.foo
  res.label=v:next()
  return res
end""",
        """
local seen
function observe(t)
  assert(t.kind=='x' and t.data==nil)
  seen=t
  setmetatable(t,{__newindex=function(tab,k,x)
    step(k)
    rawset(tab,k,x)
  end})
end
v.data={foo=8}
local res=run(v)
assert(seen==res and res.data==8 and res.label==3)
assert(table.concat(log)=='dataNlabel')
""",
    ),
    (
        "duplicate_inside_child",
        """return function(v)
  local x={a={p=v:next(),q=v:get()},b={p=v:next(),p=v:get(),q=v:next()},c={p={},q={}}}
  x.call=function()return v end
  return x
end""",
        """
local x=run(v)
assert(x.a.p==3 and x.a.q==5 and x.b.p==5 and x.b.q==3)
assert(x.c.p~=x.c.q and x.call()==v)
assert(table.concat(log)=='NGNGN')
""",
    ),
    (
        "duplicate",
        """return function(v)
  local res={kind='x'}
  res.flag=v.data and v.data.foo
  res.flag=v:next()
  return res
end""",
        """
v.data=setmetatable({}, {__index=function()return step('F',false)end})
assert(run(v).flag==3 and table.concat(log)=='FN')
""",
    ),
    (
        "retained",
        """return function(v)
  local res={kind='x'}
  local flag=v.data and v.data.foo
  res.flag=flag
  return res,flag
end""",
        """
v.data={foo={}}
local a,b=run(v)
assert(a.flag==b and b==v.data.foo)
""",
    ),
    (
        "branch",
        """return function(v)
  local res={kind='x'}
  if v.enabled then res.data=v:get() end
  res.other=v:next()
  return res
end""",
        """
local a=run(v)
v.enabled=true
local b=run(v)
assert(a.data==nil and a.other==3 and b.data==5 and b.other==3)
assert(table.concat(log)=='NGN')
""",
    ),
]


@pytest.mark.parametrize(
    "profile",
    [
        "luajit-v2.0",
        "luajit-2.0-2024-01-fr1",
        "luajit-2024-01-fr1",
        "luajit-2024-01-fr2",
        "luajit-fr1",
        "luajit-v2.1",
    ],
)
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("name,source,driver", CASES, ids=[k for k, _, _ in CASES])
def test_private_record(profile, mode, name, source, driver):
    cc = Compiler("luajit", profile, mode)
    cc.provenance()
    chunk = cc.compile(source)
    result = reconstruct(chunk, strict=True)
    assert grade(cc, chunk, result) == "exact", result.source
    live = reconstruct(chunk, strict=True, jit_live_tables=True)
    for body in {source, result.source, live.source}:
        assert execute(runtime(cc), ((PREFIX % body) + driver).encode()) == (b"", b"")
    if name == "nested":
        assert ".read = function(" in result.source
    if name == "escaped":
        assert ".label = " in result.source
        assert ".data = " in result.source
