"""LuaJIT assignment targets captured before a nested or guarded RHS."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(params=["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
def writer(request):
    result = Compiler("luajit", request.param, "strip")
    result.provenance()
    return result


def verify(writer, source, harness):
    for mode in ("strip", "debug"):
        compiler = Compiler("luajit", writer.release, mode)
        original = compiler.compile(source)
        rebuilt = reconstruct(original, strict=True)
        assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
        if mode == "strip":
            assert compiler.dump(source) == compiler.dump(rebuilt.source)
        for body in (source, rebuilt.source):
            script = f"local function make(...)\n{body}\nend\n{harness}\n"
            assert execute(runtime(compiler), script.encode()) == (b"", b"")


@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize(
    "expression",
    [
        "wrapper.receive(value:read(7))",
        "wrapper:receive(value:read(7))",
        "wrapper.receive((value:read(7)))",
        "wrapper.receive(value.data, value:read(7))",
    ],
)
def test_nested_result_arity_and_lookup_order(writer, expression, save):
    update = f"local temp={expression}; value=temp" if save else f"value={expression}"
    source = f"""
local wrapper,value=...
return function() {update} end,
 function(x) value=x end, function() return value end"""
    method = "true" if ":" in expression.partition("(")[0] else "false"
    prefix = "true" if "value.data" in expression else "false"
    fixed = "true" if "((" in expression else "false"
    verify(
        writer,
        source,
        f"""
local update,put,get
local before,reading,done={{}},{{data="prefix"}},{{}}
local trace=""
function reading:read(n)
 assert(trace=="lookup" and self==reading and get()==self and n==7)
 trace=trace.."/read"; put(false)
 return "first",nil,9,nil
end
local receiver={{}}
setmetatable(receiver,{{__index=function(self,key)
 assert(key=="receive" and get()==before)
 trace="lookup";put(reading)
 return function(...)
  assert(trace=="lookup/read" and get()==false)
  trace=trace.."/call"
  local skip=0
  if {method} then assert((...)==receiver);skip=1 end
  if {prefix} then assert(select(1+skip,...)=="prefix");skip=skip+1 end
  assert(select("#",...)==skip+({fixed} and 1 or 4))
  assert(select(skip+1,...)=="first")
  if not {fixed} then
   assert(select(skip+2,...)==nil and select(skip+3,...)==9 and select(skip+4,...)==nil)
  end
  put(nil)
  return done,"ignored"
 end
end}})
update,put,get=make(receiver,before)
assert(select("#",update())==0 and get()==done and trace=="lookup/read/call")
""",
    )


@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize(
    "expression", ["flag and transform(value) or value", "transform(value or flag)"]
)
def test_guarded_argument_and_outer_fallback(writer, expression, save):
    update = f"local temp={expression}; value=temp" if save else f"value={expression}"
    source = f"""local transform,value=...
return function(flag) {update} end, function(v) value=v end, function() return value end"""
    inside = "true" if expression.startswith("transform") else "false"
    verify(
        writer,
        source,
        f"""
local update,put,get
local called=0
update,put,get=make(function(old)
 called=called+1
 if called==1 then assert(old==3); put(11); return false,1 end
 assert(old==0);put(nil);return 18
end,3)
if not {inside} then update(false);assert(get()==3 and called==0) end
update(true)
if {inside} then assert(get()==false) else assert(get()==11) end
put(0);update(true)
assert(called==2 and get()==18)
""",
    )


@pytest.mark.parametrize("save", [False, True])
def test_both_arms_observe_the_current_capture(writer, save):
    expr = "row.n and adjust(row.n)>best and adjust(row.n) or best"
    update = f"local temp={expr};best=temp" if save else f"best={expr}"
    source = f"""local adjust,best=...
return function(row) {update} end,function(v) best=v end,function() return best end"""
    verify(
        writer,
        source,
        """
local update,put,get
local calls=0
update,put,get=make(function(n)
 calls=calls+1
 put(n)
 if calls==1 then return n+1 end
 if calls==2 then put(7) end
 return false
end,1)
update({n=false});assert(calls==0 and get()==1)
update({n=3});assert(calls==2 and get()==7)
update({n=nil});assert(calls==2 and get()==7)
""",
    )


def test_returned_temporary_still_has_an_independent_lifetime(writer):
    source = """local wrap,value=...
return function()
 local saved=wrap(value:read())
 value=saved
 return saved
end,function()return value end"""
    verify(
        writer,
        source,
        """
local run,get=make(function(v) return v+1,"extra" end, {read=function() return 5 end})
local saved,extra=run()
assert(saved==6 and extra==nil and get()==6)
""",
    )
