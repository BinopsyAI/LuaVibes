"""Lua 5.1 empty alternatives retain exactly their native forward skips."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(params=["5.1.5", "lnum32", "lnum32-float", "lnum64"])
def profile(request):
    return request.param


@pytest.fixture(params=["debug", "strip"])
def compiler(request, profile):
    result = Compiler("puc" if profile == "5.1.5" else "lnum", profile, request.param)
    result.provenance()
    return result


def check(compiler, source, driver, empty_arms):
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    assert rebuilt.source.count("-- Empty branch") == empty_arms, rebuilt.source
    for body in (source, rebuilt.source):
        program = f"local function make(...)\n{body}\nend\n{driver}\n"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")


FLOW = """return function(v, run)
 if v then
  local ok,reason
  if run then ok,reason=run(v)
  else log(v);ok,reason=check(v) end
  if not ok then fail(reason); return false {inner} end
 {outer} end
 return true
end"""


@pytest.mark.parametrize(
    "inner,outer,empty_arms",
    [
        pytest.param("", "else", 1, id="one-outer"),
        pytest.param("else", "", 1, id="one-inner"),
        pytest.param("else", "else", 2, id="both"),
        pytest.param("", "", 0, id="neither"),
        pytest.param("else", "else missing(v)", 1, id="nonempty-outer"),
        pytest.param("else success(ok)", "else", 1, id="nonempty-inner"),
    ],
)
def test_nested_result_guard(compiler, inner, outer, empty_arms):
    source = FLOW.format(inner=inner, outer=outer)
    driver = f"""
local trace={{}}
local function append(v) trace[#trace+1]=v end
function log(v) append('log-'..v) end
function check(v) append('check-'..v); return v=='ok','default-reason' end
function fail(reason) append('fail-'..reason) end
function success(ok) assert(ok); append('success') end
function missing(v) assert(v==nil or v==false); append('missing') end
local function custom(v) append('custom-'..v); return v=='ok','custom-reason' end
local run=make()
local function test(expected,events,v,handler)
 trace={{}}
 local result=run(v,handler)
 assert(result==expected and table.concat(trace,',')==events)
end
test(true,{"missing" if "missing" in outer else ""!r},nil,nil)
test(true,{"missing" if "missing" in outer else ""!r},false,custom)
test(false,'log-bad,check-bad,fail-default-reason','bad',false)
test(false,'custom-bad,fail-custom-reason','bad',custom)
test(true,{"log-ok,check-ok" + (",success" if "success" in inner else "")!r},'ok',nil)
test(true,{"custom-ok" + (",success" if "success" in inner else "")!r},'ok',custom)
"""
    check(compiler, source, driver, empty_arms)


@pytest.mark.parametrize(
    "body,condition,empty_arms",
    [
        pytest.param(
            "if a then if b then if c then return false else end else end else end",
            "a and b and c",
            3,
            id="three-consecutive-skips",
        ),
        pytest.param(
            "if a then if b then if c then return false end else end else end",
            "a and b and c",
            2,
            id="two-shared-skips",
        ),
        pytest.param(
            "if a then if b then if c then return false end end else end",
            "a and b and c",
            1,
            id="one-shared-skip",
        ),
        pytest.param(
            "if (a or b) and c then if d then return false else end else end",
            "(a or b) and c and d",
            2,
            id="mixed-predicates",
        ),
        pytest.param(
            "if a then if b or c then return false else end else end",
            "a and (b or c)",
            2,
            id="inner-disjunction",
        ),
        pytest.param(
            "if not a then if not b then return false else end else end",
            "not a and not b",
            2,
            id="inverted-tests",
        ),
        pytest.param("if a and b then return false else end", "a and b", 1, id="one-compound-arm"),
    ],
)
def test_shared_continuation_keeps_native_skip_count(compiler, body, condition, empty_arms):
    source = f"return function(a,b,c,d) {body};return true end"
    driver = f"""
local run=make()
for mask=0,15 do
 local a=mask%2==1
 local b=math.floor(mask/2)%2==1
 local c=math.floor(mask/4)%2==1
 local d=math.floor(mask/8)%2==1
 assert(run(a,b,c,d)==not ({condition}))
end
"""
    check(compiler, source, driver, empty_arms)


def test_multiple_empty_arms_with_live_first_skip(compiler):
    source = """return function(a,b,c)
 if a then
  note('a')
 elseif b then
  if c then note('c') else end
 else end
 return true
end"""
    driver = """
local trace
function note(s) trace=trace..s end
local run=make()
local function test(a,b,c,expected)
 trace=''
 assert(run(a,b,c)==true and trace==expected)
end
test(true,true,true,'a')
test(false,true,true,'c')
test(false,true,false,'')
test(false,false,true,'')
"""
    check(compiler, source, driver, 2)


def test_distinct_siblings_do_not_share_a_skip(compiler):
    source = """return function(a,b,c)
 if a then
  if b then return false else end
  if c then return nil end
 else end
 return true
end"""
    driver = """
local run=make()
local function check(wanted,...)
 assert(select('#',...)==1 and (...)==wanted)
end
check(false,run(true,true,true))
check(nil,run(true,false,true))
check(true,run(true,false,false))
check(true,run(false,true,true))
"""
    check(compiler, source, driver, 2)


@pytest.mark.parametrize(
    "before", ["", "local a=read(v); keep(function()return a end)"], ids=["one-close", "two-closes"]
)
def test_empty_arms_preserve_escaping_captures(compiler, before):
    source = f"""return function(v,finish)
 if v then
  {before}
  if finish then
   local b=read(finish)
   keep(function(replace)
    local old=b
    if replace then b=replace end
    return old
   end)
   return false
  else end
 {("else" if before else "")} end
 return true
end"""
    driver = f"""
local callbacks={{}}
function read(v) return v*2 end
function keep(f) callbacks[#callbacks+1]=f end
local run=make()
assert(run(false,true)==true and #callbacks==0)
assert(run(10,3)==false and #callbacks=={2 if before else 1})
local inner=callbacks[#callbacks]
assert(inner(9)==6 and inner()==9)
assert(run(12,4)==false)
local next=callbacks[#callbacks]
assert(next()==8 and inner()==9)
{("assert(callbacks[1]()==20 and callbacks[3]()==24)" if before else "")}
"""
    check(compiler, source, driver, 2 if before else 1)


@pytest.mark.parametrize(
    "body,empty_arms",
    [
        pytest.param(
            "while a do if b then if c then return false else end else end; a=step(a) end",
            2,
            id="forward-skip-in-while",
        ),
        pytest.param(
            "while a do a=step(a);if b and c then return false else end end",
            1,
            id="threaded-loop-tail",
        ),
        pytest.param(
            "while a do a=step(a);if b then if c then return false else end else end end",
            2,
            id="two-skips-before-back-edge",
        ),
        pytest.param(
            "while a do a=step(a);if b and c then return false end end",
            0,
            id="back-edge-without-empty-arm",
        ),
        pytest.param(
            "repeat if b and c then return false else end; a=step(a) until not a",
            1,
            id="repeat",
        ),
    ],
)
def test_loop_continuation_keeps_its_own_jump(compiler, body, empty_arms):
    source = f"return function(a,b,c) {body};return true end"
    driver = """
local calls=0
function step(a) calls=calls+1; if a>1 then return a-1 end end
local run=make()
assert(run(3,false,true)==true and calls==3)
calls=0
assert(run(2,true,true)==false and calls<=1)
"""
    check(compiler, source, driver, empty_arms)


def test_tail_call_keeps_open_return_arity(compiler):
    source = """return function(a,b)
 if a then
  if b then return values(a) else end
 end
 return true
end"""
    driver = """
function values(a) return a,nil,false end
local run=make()
local function test(...)
 assert(select('#',...)==3)
 local x,y,z=...
 assert(x==17 and y==nil and z==false)
end
test(run(17,true))
assert(run(17,false)==true and run(false,true)==true)
"""
    check(compiler, source, driver, 1)
