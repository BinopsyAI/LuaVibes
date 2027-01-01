"""Register reuse around guards, calls and subsequent closure bindings."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

PROFILES = [
    ("puc", "5.1.5"),
    ("lnum", "lnum32"),
    ("puc", "5.2.4"),
    ("puc", "5.3.6"),
    ("puc", "5.4.8"),
    ("puc", "5.5.0"),
    ("luajit", "luajit-fr1"),
]


def check(cc, source, checks):
    cc.provenance()
    chunk = cc.compile(source)
    result = reconstruct(chunk, strict=True)
    assert grade(cc, chunk, result) == "exact", result.source
    for text in {source, result.source}:
        script = f"local function make(...)\n{text}\nend\n{checks}"
        assert execute(runtime(cc), script.encode()) == (b"", b"")


@pytest.mark.parametrize("family,profile", PROFILES)
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("choice", ["and", "or"])
def test_call_in_test_copy_arm(family, profile, mode, choice):
    source = f"""
return function(t)
 local a,b=t:read("k",0)
 return b {choice} norm(t.x or t.y)
end"""
    driver = """
local run=make()
local function grab(...) assert(select('#',...)==1);return ... end
local events={}
local function mark(name)events[#events+1]=name end
local function reader(t,k,x)
 mark('read')
 return 42,t.value
end
function norm(x)
 mark('norm')
 assert(x=='y')
 return false, 'extra'
end
local function field(t,k)
 mark(k)
 if k=='y' then return 'y' end
end
local row=setmetatable({read=reader},{__index=field})
for _,v in ipairs({false,0,'keep'}) do
 events={}
 row.value=v
 local result=grab(run(row))
 if SELECTED then
  assert(result==false and table.concat(events,':')=='read:x:y:norm')
 else
  assert(result==v and table.concat(events,':')=='read')
 end
end
""".replace("SELECTED", "v" if choice == "and" else "not v")
    check(Compiler(family, profile, mode), source, driver)


@pytest.mark.parametrize("family,profile", PROFILES)
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("choose", ["local x=f(); if not x then x=g() end", "local x=f() or g()"])
def test_tested_update_or_initializer(family, profile, mode, choose):
    source = f"""
local f,g,apply,last=...
return function()
 local mark='ready'
 local ok=false
 {choose}
 if x then apply(mark,x);ok=true end
 return ok and last
end"""
    driver = """
local key
local n=0
local run=make(function() return key end,
  function() n=n+1;return 7,'extra' end,
  function(txt,v) assert(txt=='ready' and v==(key or 7)) end, 'done')
assert(run()=='done')
key=false
assert(run()=='done')
key=0
assert(run()=='done' and n==2)
"""
    check(Compiler(family, profile, mode), source, driver)


@pytest.mark.parametrize("family,profile", PROFILES)
@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_saved_receiver_before_method(family, profile, mode):
    source = """local tagger=...
return function(rows,enabled)
 for i=1,#rows do
  local active=i==1
  local row=rows[i]
  row.data.tag=tagger:make(active and 'x' or 'y')
  table.insert(enabled,row)
 end
 return enabled
end"""
    checks = """
local a,b={},{}
local rows={{data=a},{data=b}}
local n=0
local method={make=function(_,t) n=n+1; rows[n].data={};return t,'extra' end}
local result=make(method)(rows,{})
assert(#result==2 and result[1]==rows[1] and result[2]==rows[2])
assert(a.tag=='x' and b.tag=='y' and n==2)
assert(result[1].data.tag==nil and result[2].data.tag==nil)
"""
    check(Compiler(family, profile, mode), source, checks)


@pytest.mark.parametrize("family,profile", PROFILES)
@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_recursion_reuses_generic_iterator_register(family, profile, mode):
    source = """return function(rows)
 for i,v in ipairs(rows)do rows[i]=norm(v);touch(rows[i])end
 local function walk(node) if node.child then return walk(node.child)end;return node end
 local function outer(node) return walk(node) end
 return outer
end"""
    checks = """
local calls={}
function norm(v) return v+1 end
function touch(v) calls[#calls+1]=v end
local rows={2,3}
local run=make()(rows)
assert(rows[1]==3 and rows[2]==4)
assert(calls[1]==3 and calls[2]==4)
local leaf={id='x'}
assert(run({child={child=leaf}})==leaf)
"""
    check(Compiler(family, profile, mode), source, checks)


@pytest.mark.parametrize("family,profile", PROFILES)
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("write", ["nil", "t"])
def test_nil_for_global_before_closure(family, profile, mode, write):
    src = f"""local value=fetch()
local s,t
output={write}
publish=function(...)sink(...)end
local bind=function() return s,t,value end
return bind"""
    driver = """
output=42
local args
function fetch()return 'fetched'end
function sink(...) args=select('#',...)end
local bind=make()
assert(output==nil)
publish(1,nil,3)
local a,b,c=bind()
assert(args==3 and a==nil and b==nil and c=='fetched')
"""
    check(Compiler(family, profile, mode), src, driver)


@pytest.mark.parametrize("family,profile", PROFILES)
@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_later_captures_reuse_private_argument_slots(family, profile, mode):
    source = """local api=...
return function(t)
 local client=get("c")
 assert(t and (t.items or t.source))
 local cb=t.callback or function(v) return v end
 local handle,err=api.open(t.name or "file",t.delay or 10)
 if err then report(err) end
 local files={}
 client.wait(handle,function(row) return cb(row),#files,t end)
 return {close=function() return handle end}
end"""
    controls = """
local callbacks={}
local client={wait=function(h,fn) callbacks[h]=fn end}
function get(k)assert(k=='c');return client end
local run=make({open=function(name,delay)
 assert(name=='file' and delay==10 or name=='other' and delay==0)
 return name
end})
local a={source='s'}
local b={items=true,name='other',delay=0,callback=function(x)return x*2 end}
local ra,rb=run(a),run(b)
assert(ra.close()=='file' and rb.close()=='other')
local x,y,z=callbacks.file(3)
assert(x==3 and y==0 and z==a)
x,y,z=callbacks.other(3)
assert(x==6 and y==0 and z==b)
"""
    check(Compiler(family, profile, mode), source, controls)
