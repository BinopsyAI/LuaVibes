"""Where a tested result stays in an existing local or initializes a fresh operand."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

SOURCES = [
    """local active,left,right,resolve,fallback=...
return function(v)
 active=((left or right or active) and resolve()) or fallback(v)
end""",
    """local active,left,right,resolve,fallback=...
return function(v)
 local temp=((left or right or active) and resolve()) or fallback(v)
 active=temp
end""",
    """local config,enabled=...
return function()
 local c=config.read()
 enabled=c:get('a','b','c')~='off'
 if not enabled then report({x=true,y=true}) end
end""",
    """return function(obj)
 local v=obj:field('a','b')or obj.options.b
 if not v or v:test('x') or v:test('y') then
   v=obj.left
   if not v then v=obj.right end
 end
 return v
end""",
    """local rows,count,seen=...
return function(item)
  rows[#rows+1]={key=tostring(count),a=item.k, flag=item.flag}
  count=count+1
  seen=true
end""",
    """local rows,notify,flag=...
return function(row,k)
  rows[#rows+1]={v=row,k=k,yes=flag=='y'}
  if #rows>20 then notify('max')end
end""",
    """local cache,level=...
return function(v)
 if (v.level or 'default')==level then
   cache=cache or v.data
 end
end""",
    """local cache,level=...
return function(v)
 local x=v.level or 'default'
 if x==level then cache=cache or v.data end
 return x
end""",
]

LOGICAL = """
local log={}
local function resolve() log[#log+1]='resolve'; return nil end
local function fallback(v) log[#log+1]='fallback'; return v end
local run=make(false,false,false,resolve,fallback)
run(true)
run(17)
assert(table.concat(log,',')=='fallback,resolve,fallback')
"""
DRIVERS = [
    LOGICAL,
    LOGICAL,
    """
local trace={}
function report(value) trace[#trace+1]=value.x end
local obj={get=function() return 'off' end}
local run=make({read=function() return obj end},true)
run()
obj.get=function() return 'on' end
run()
assert(#trace==1 and trace[1]==true)
""",
    """
local calls={}
local row={field=function() return false end,options={},left=false,right=9}
local one={test=function(self,x) calls[#calls+1]=x;return self.hit==x end}
local f=make()
assert(f(row)==9)
row.options.b=one
assert(f(row)==one)
one.hit='x'
assert(f(row)==9)
row.left=0
assert(f(row)==0)
assert(table.concat(calls,'')=='xyxx')
""",
    """
local rows={}
local write=make(rows,3,false)
write({k='k'})
write({k='m'})
assert(rows[1].key=='3' and rows[2].key=='4' and rows[2].a=='m')
""",
    """
local rows={}
local n=0
local write=make(rows,function() n=n+1 end,'y')
for i=1,22 do write(1,i) end
assert(n==2 and rows[1].yes and rows[22].k==22)
""",
    """
local order={}
local row=setmetatable({}, {__index=function(_,k) order[#order+1]=k; return k=='data' and 13 or nil end})
local run=make(nil,'default')
run(row);run(row)
assert(table.concat(order,',')=='level,data,level')
""",
    """
local row={level=false,data=27}
local run=make(nil,'x')
assert(run(row)=='default')
row.level='x'
assert(run(row)=='x')
""",
]


@pytest.mark.parametrize("profile", ["5.1.5", "lnum32", "lnum32-float", "lnum64"])
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize(
    "source,checks",
    list(zip(SOURCES, DRIVERS, strict=True)),
    ids=[
        "initial-destination",
        "temporary",
        "test-after-publication",
        "existing-receiver",
        "flag-after-counter",
        "length-guard",
        "comparison",
        "live-comparison",
    ],
)
def test_expression_boundary(profile, mode, source, checks):
    compiler = Compiler("puc" if profile == "5.1.5" else "lnum", profile, mode)
    compiler.provenance()
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    for body in (source, rebuilt.source):
        text = f"local function make(...)\n{body}\nend\n{checks}\n"
        assert execute(runtime(compiler), text.encode()) == (b"", b"")
