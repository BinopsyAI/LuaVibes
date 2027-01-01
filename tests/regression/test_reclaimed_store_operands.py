"""Recover temporary result slots without extending or discarding a real binding."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

RECEIVER = """
local t,obj = ...
local v=obj:allocate("name")
v.work=function(x) t.work(x) end
local function f(x) return t.a(x) end
local function g(x) return t.b(x) end
t.first=function(x) return f(x) end
t.second=function(x) return g(x) end
return t
"""
ARITHMETIC_UPDATE = """
local a,b,calc=...
return function(flag, x)
    local selected, left, right
    if x then
        selected = flag and a or b
        selected = selected + calc(x)
        return selected
    end
end
"""
TRUTH_FIELD = """
local t,v,i,x=...
t.a = not not ((v[i].a or not t.b) and (x:check('tag', i, 'next') ~= 'no'))
t.c = v[i].c
return t
"""


JIT_CASES = [
    (
        RECEIVER,
        """
local events={}
local t={a=function(x) return x+1 end,b=function(x) return x-1 end}
function t.work(x) events[#events+1]=x end
local v={}
local api={allocate=function(self,name) assert(name=="name"); return v end}
assert(run(t,api)==t and t.first(2)==3 and t.second(2)==1)
v.work(17)
assert(#events==1 and events[1]==17)
""",
    ),
    (
        ARITHMETIC_UPDATE,
        """
local calls=0
local function calc(x) calls=calls+1; return x+1,0 end
local f=run(10,3,calc)
assert(f(true,2)==13 and f(false,6)==10 and f(true,false)==nil)
assert(run(false,3,calc)(true,1)==5 and calls==3)
""",
    ),
    (
        TRUTH_FIELD,
        """
local calls=0
local m={check=function(self,name,key,last)
    calls=calls+1;assert(name=="tag" and key==1 and last=="next")
    return calls==1 and "no" or "yes"
end}
for i=1,3 do
  local target={b=true}
  local out=run(target,{{a=i~=2,c=10*i}},1,m)
  assert(out==target and out.a==(i==3) and out.c==10*i)
end
assert(calls==2)
""",
    ),
    (
        """local a,b,c=...
return function()
  a.x={['list-name']={'blue'}}
  b.x={['list-name']={'same','new'}}
  c.x=nil
  return b
end""",
        """
local a,b,c={},{},{x=2}
assert(run(a,b,c)()==b)
assert(a.x['list-name'][1]=='blue' and b.x['list-name'][2]=='new' and c.x==nil)
""",
    ),
    (
        """t.value = (get(n) or 0) + 1
finish()""",
        """
local before, after = {},{}
t,n=before,12
function get(x) assert(x==12); t=after;return false end
function finish() assert(t==after) end
run()
assert(before.value==1 and after.value==nil)
""",
    ),
    (
        """local t,n=...
t.value=(get(n) or 0) * 3
finish()
return t""",
        """
local calls=0
function get(n) calls=calls+1;return n,99 end
function finish() calls=calls+1 end
local x={}
assert(run(x,7)==x and x.value==21)
assert(run(x,false)==x and x.value==0 and calls==4)
""",
    ),
    (
        """local got=get(n) or 0
t.value=got+1
finish(got)""",
        """
t={}
function get() return 7 end
function finish(x) assert(x==7 and t.value==8) end
run()
""",
    ),
    (
        """local t, v, x=...
local keep = not not ((v.x or not t.b) and (x:check('tag') ~= 'no'))
t.a = keep
t.c = v.c
return t,keep""",
        """
local t={}
local out,keep=run(t,{x=true,c=7},{check=function() return "no" end})
assert(out==t and keep==false and t.a==keep and t.c==7)
""",
    ),
]


def exact_run(cc, source, checks, setup=""):
    cc.provenance()
    chunk = cc.compile(source)
    recovered = reconstruct(chunk, strict=True)
    assert grade(cc, chunk, recovered) == "exact", recovered.source
    for version in (source, recovered.source):
        script = f"{setup}\nlocal function run(...)\n{version}\nend\n{checks}\n"
        assert execute(runtime(cc), script.encode()) == (b"", b"")


@pytest.mark.parametrize("profile", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
@pytest.mark.parametrize(
    "source,checks",
    JIT_CASES,
    ids=[
        "following-functions",
        "reassigned-boolean-choice",
        "materialized-truth",
        "nested-tables",
        "saved-global",
        "local-operand",
        "live-after-arithmetic",
        "live-after-truth",
    ],
)
def test_jit_store(profile, source, checks):
    exact_run(Compiler("luajit", profile, "strip"), source, checks)


PRELUDE = """
local use, events = nil, {}
local function note(a) events[#events+1]=a end
function read() note("r");return use end
function fetch() return {extras=read,read=read} end
function lookup() note("l");return 14 end
function send(a) note(a) end
function refresh() note("q") end
function emit(a) note(a) end
"""
CHECKS = """
for _,v in ipairs({false,true}) do
   use=v
   run(false)
   run(1)
end
assert(table.concat(events, ",")=="RESULT")
"""
PUC_CASES = [
    (
        """local src=fetch()
local spare=src:extras() or {}
local nextitem=lookup()
send(nextitem)""",
        "r,l,14,r,l,14,r,l,14,r,l,14",
    ),
    (
        """local enabled=...
local result=read()
if result then
    if enabled then emit(enabled) end
    refresh()
end""",
        "r,r,r,q,r,1,q",
    ),
    (
        """local enabled=...
if read() then
    if enabled then emit(enabled) end
    refresh()
end""",
        "r,r,r,q,r,1,q",
    ),
    (
        """local enabled=...
local value=fetch()
local result=value:read()
if result then
    if enabled then emit(enabled) end
    refresh()
end""",
        "r,r,r,q,r,1,q",
    ),
]


@pytest.mark.parametrize("kind,profile", [("puc", "5.1.5"), ("lnum", "lnum32-float")])
@pytest.mark.parametrize(
    "source,expected",
    PUC_CASES,
    ids=["unused-fallback", "saved-result", "inline-predicate", "saved-method"],
)
def test_puc_result_window(kind, profile, source, expected):
    exact_run(Compiler(kind, profile, "strip"), source, CHECKS.replace("RESULT", expected), PRELUDE)


LATER_CAPTURE = """
local src=...
local result=src:get() or {}
result={}
register(function(value)
    if value then result[1]=value end
    return result[1]
end)
return result
"""
DEFAULT = """
local t,key=...
t.value=t.value or (get(key) or 0)*60
t.next=nextvalue()
return t
"""
RETAINED = """
local t,key=...
local old=t.value
if not old then old=(get(key) or 0)*60 end
t.value=old
t.next=nextvalue()
return t,old
"""


@pytest.mark.parametrize("kind,profile", [("puc", "5.1.5"), ("lnum", "lnum32-float")])
def test_unused_constructor_precedes_overwrite_and_capture(kind, profile):
    exact_run(
        Compiler(kind, profile, "strip"),
        LATER_CAPTURE,
        """
local get, count
function register(f) get=f end
count=0
local marker={98}
local src={get=function() count=count+1;return marker end}
local fresh=run(src)
assert(count==1 and fresh~=marker and get()==nil)
assert(get(42)==42 and fresh[1]==42 and marker[1]==98)
""",
    )


@pytest.mark.parametrize("profile", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
@pytest.mark.parametrize("saved", [False, True])
def test_arithmetic_default_is_lazy(profile, saved):
    body = RETAINED if saved else DEFAULT
    exact_run(
        Compiler("luajit", profile, "strip"),
        body,
        """
local log={}
function get(n) log[#log+1]="g"; return n end
function nextvalue() log[#log+1]="n"; return 9 end
local t={value=true}
local out,v=run(t,12)
assert(out==t and t.value==true and t.next==9)
assert(v==EXPECTED)
t.value=false
run(t,4)
assert(t.value==240)
t.value=nil
run(t,false)
assert(t.value==0)
assert(table.concat(log)=="ngngn")
""".replace("EXPECTED", "true" if saved else "nil"),
    )
