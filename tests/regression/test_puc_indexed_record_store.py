"""PUC Lua 5.1 reserves an address, then a key, then a private record."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

SOURCES = [
    """local out,n=...
return function(v)
  out[#out+1]={index=tostring(n),x=v.x, y=v.y or 0, active=true}
  n=n+1
end""",
    """local out,n=...
return function(v)
  out["key"..tostring(n).."."]={x=v.x,y=v.y, active=true}
  n=n+1
end""",
    """local out,n=...
return function(v)
  if v.x then
    out[#out+1]={index=tostring(n),x=v.x,y=v.y or "absent",active=true}
    n=n+1
  end
end""",
    """local out,n=...
return function(v)
  out[nextkey()]={x=v.x,y=v.y or "none"}
  n=n+1
end""",
    """local out,n=...
return function(v)
  local alias=out
  alias[#alias+1]={x=v.x,y=v.y,active=true}
  alias=other
  return alias
end""",
    """local out,n=...
return function(v)
  local key=#out+1
  out[key]={x=v.x,y=v.y,active=true}
  n=n+1
  return key
end""",
]


@pytest.fixture(params=["5.1.5", "lnum32", "lnum64", "lnum32-float"])
def profile(request):
    return request.param


def verify(profile, mode, source, exact=True):
    cc = Compiler("puc" if profile == "5.1.5" else "lnum", profile, mode)
    cc.provenance()
    chunk = cc.compile(source)
    output = reconstruct(chunk, strict=True)
    if exact:
        assert grade(cc, chunk, output) == "exact", output.source
    return cc, output.source


@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("kind", range(4))
def test_record_before_increment(profile, mode, kind):
    source = SOURCES[kind]
    cc, recovered = verify(profile, mode, source)
    for body in (source, recovered):
        program = """
local function build(...)
SOURCE
end
local t={}
local keys={}
local reads=0
local function observe(obj,key,value) keys[#keys+1]=key;rawset(obj,key,value) end
setmetatable(t,{__newindex=observe})
local f=build(t,1)
function nextkey() return 20+#keys, 100 end
local input=setmetatable({}, {__index=function(_,k)
   reads=reads+1
   if k=='x' then return 82 end
   return false
end})
f(input)
f(input)
assert(#keys==2)
local kind=KIND
local first,second=1,2
if kind==1 then first,second="key1.","key2." end
if kind==3 then first,second=20,21 end
assert(keys[1]==first and keys[2]==second)
assert(t[first].x==82 and t[first]~=t[second])
if kind==0 then assert(t[first].y==0 and t[second].index=="2") end
if kind==1 then assert(t[second].active and t[second].y==false) end
if kind==2 then assert(t[first].y=="absent" and reads==6) end
if kind==3 then assert(t[first].y=="none") end
""".replace("SOURCE", body).replace("KIND", str(kind))
        assert execute(runtime(cc), program.encode()) == (b"", b"")


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_local_used_after_record_publication(profile, mode):
    cc, recovered = verify(profile, mode, SOURCES[5])
    for body in (SOURCES[5], recovered):
        program = f"""
local t={{}}
local function build(...)
{body}
end
local f=build(t,1)
assert(f({{x=12}})==1 and f({{x=17}})==2)
assert(t[1].x==12 and t[2].x==17)
"""
        assert execute(runtime(cc), program.encode()) == (b"", b"")


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_address_and_key_survive_closure_rebinding(profile, mode):
    source = """
local t,n=...
bind(function(other) t=other end)
return function(v)
  t[key()]={a=v.a,b=v.b or 0}
  n=n+1
end
"""
    cc, recovered = verify(profile, mode, source)
    for body in (source, recovered):
        program = f"""
local setter
function bind(f) setter=f end
local function create(...)
{body}
end
local old,new,final={{}},{{}},{{}}
local f=create(old,1)
local order={{}}
function key() setter(new); order[#order+1]='key'; return 3,4 end
local arg=setmetatable({{}}, {{__index=function(_,k)
    order[#order+1]=k
    setter(final)
    if k=='a' then return 7 end
end}})
f(arg)
assert(table.concat(order,',')=='key,a,b')
assert(old[3].a==7 and old[3].b==0 and old[4]==nil and new[3]==nil and final[3]==nil)
"""
        assert execute(runtime(cc), program.encode()) == (b"", b"")


def test_named_alias_and_reassignment_stay_separate(profile):
    cc, text = verify(profile, "debug", SOURCES[4])
    assert "local alias" in text
    for body in (SOURCES[4], text):
        program = f"""
local function build(...)
{body}
end
other={{}}
local t={{}}
assert(build(t,1)({{x=1}})==other and t[1].x==1 and other[1]==nil)
"""
        assert execute(runtime(cc), program.encode()) == (b"", b"")
