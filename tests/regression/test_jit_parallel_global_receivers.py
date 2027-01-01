"""Recover the global receivers saved before a LuaJIT multivalue call."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(params=["luajit-v2.0", "luajit-fr1", "luajit-v2.1", "luajit-2.0-2024-01-fr1"])
def release(request):
    return request.param


def check(release, source, driver):
    for mode in ("strip", "debug"):
        compiler = Compiler("luajit", release, mode)
        compiler.provenance()
        original = compiler.compile(source)
        rebuilt = reconstruct(original, strict=True)
        assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
        if mode == "strip":
            assert compiler.dump(source) == compiler.dump(rebuilt.source)
        for body in (source, rebuilt.source):
            script = f"local function run(...)\n{body}\nend\n{driver}\n"
            assert execute(runtime(compiler), script.encode()) == (b"", b"")
    return rebuilt.source


@pytest.mark.parametrize("last", ["", ",status"])
@pytest.mark.parametrize("alias", [False, True])
def test_global_rebinding_and_reverse_stores(release, last, alias):
    following = "if status then finish() end" if last else "finish()"
    source = f"left.low,right.high{last}=provider.values(5);{following}"
    check(
        release,
        source,
        f"""
local trace={{}}
local function target()
 return setmetatable({{}},{{__newindex=function(t,k,v)
  trace[#trace+1]=k
  if k=="high" then
   assert(v==2 and status=={"true" if last else "nil"})
   left={{}}
  else
   assert(k=="low" and v==1)
  end
 end}})
end
left=target()
right={"left" if alias else "target()"}
provider={{values=function(n)
 assert(n==5)
 trace[#trace+1]="call"
 left,right={{}},{{}}
 return 1,2,true,4
end}}
function finish() trace[#trace+1]="finish" end
run()
assert(left.low==nil and right.high==nil)
assert(table.concat(trace,",")=="call,high,low,finish")
""",
    )


def test_mixed_receiver_is_resolved_before_call(release):
    source = """local dest=...
return function()
 one.low,dest.high,status=produce()
 if status then finish() end
end,function(t) dest=t end"""
    check(
        release,
        source,
        """
local before,other={},{}
one=before
local step,put=run(other)
function produce() put({});one={};return "a","b",true end
function finish() assert(status and before.low=="a" and other.high=="b") end
step()
assert(one.low==nil)
""",
    )


@pytest.mark.parametrize("keep", [False, True])
def test_saved_receivers_keep_their_distinct_key_order(release, keep):
    tail = "return a,b" if keep else "end; finish()"
    source = ("" if keep else "do ") + "local a=one;local b=two;a.low,b.high=produce();" + tail
    check(
        release,
        source,
        f"""
one,two={{}},{{}}
function produce() return 2,4 end
function finish() assert(one.low==2 and two.high==4) end
local a,b=run()
assert(one.low==2 and two.high==4)
if {"true" if keep else "false"} then assert(a==one and b==two) end
""",
    )
