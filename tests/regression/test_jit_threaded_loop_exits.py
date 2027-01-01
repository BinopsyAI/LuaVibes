"""A single native LuaJIT loop may have several independent back edges."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

NESTED = """
local measure=...
return function(obj,p)
  local active,b,c,d,e,f
  while true do
    if active then
      b=take(p,3)
      if b then
        f=measure(b)
        if f==0 then break end
        b=take(p,f)
        if b then
           c=decode(b)
           d=obj.apply(c)
           e,f=split(d)
           push(p,f)
           push(p,e)
        end
        break
      end
    else
      b=take(p,16)
      if type(b)=='table' and b:flag()==obj.flag then
        active=true
      else
        break
      end
    end
  end
  p:done()
end
"""
CHAIN = """
local seen=0
while true do
  local v=take()
  if not v then break end
  if v==1 then
    seen=seen+2
  elseif v==2 then
    seen=seen+3
  elseif v==3 then
    break
  end
end
return seen
"""


SETUP = """
local events = {}
local function log(x)
    events[#events+1]=tostring(x)
end
local function measure(x) log('measure'); return x end
function decode(x) log('decode'); return x end
function split(x) return x+1,x+2 end
function push(p,v) log(v) end
function take(p,n)
    log(n)
    p.i=p.i+1
    assert(p.i<=#p.values)
    return p.values[p.i]
end
local function run(...)
SOURCE
end
local f=run(measure)
local function check(values)
    local p={i=0,values=values,done=function() log('done') end}
    local obj={flag=true,apply=function(x) return 2*x end}
    f(obj,p)
end
local good={flag=function() return true end}
local bad={flag=function() return false end}
check({good,false,4,8})
check({good,0})
check({good,4,false})
check({bad})
check({false})
print(table.concat(events,','))
"""

LOOP_DRIVER = """
local values={1,2,4,3,1,false}
local calls=0
function take()
    calls=calls+1
    assert(calls<=#values)
    return values[calls]
end
local function run()
SOURCE
end
print(run(),calls)
"""


@pytest.fixture(params=["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
def cc(request):
    compiler = Compiler("luajit", request.param, "strip")
    compiler.provenance()
    return compiler


def check(cc, source, driver):
    chunk = cc.compile(source)
    recovered = reconstruct(chunk, strict=True)
    assert recovered.source.count("while true do") == 1, recovered.source
    assert "goto " not in recovered.source
    assert recovered.source_map is not None
    assert compare_chunks(chunk, cc.compile(recovered.source)).status == "exact"
    results = [
        execute(runtime(cc), driver.replace("SOURCE", code).encode())
        for code in (source, recovered.source)
    ]
    assert results[0] == results[1]
    assert not results[1][1]
    return results[1][0]


def test_exit_of_nested_alternative(cc):
    assert check(cc, NESTED, SETUP) == (
        b"16,3,3,measure,4,decode,18,17,done,16,3,measure,done,"
        b"16,3,measure,4,done,16,done,16,done\n"
    )


@pytest.mark.parametrize(
    "source",
    [
        CHAIN,
        CHAIN.replace("elseif v==3 then", "else"),
        CHAIN.replace("v==2", "v==1 or v==2"),
        CHAIN.replace("if not v then break end", "if v==0 then break end"),
    ],
)
def test_alternatives_with_shared_header(cc, source):
    check(cc, source, LOOP_DRIVER)


def test_two_separate_loops_with_early_termination(cc):
    source = """
local count = 0
while true do
  local x=take()
  if x==4 then break end
  while true do
    local y=take()
    if not y then break end
    count=count+1
    if y==2 then break end
  end
end
return count
"""
    rec = reconstruct(cc.compile(source), strict=True)
    assert rec.source.count("while true do") == 2
    for body in (source, rec.source):
        assert execute(runtime(cc), LOOP_DRIVER.replace("SOURCE", body).encode()) == (
            b"1\t3\n",
            b"",
        )
