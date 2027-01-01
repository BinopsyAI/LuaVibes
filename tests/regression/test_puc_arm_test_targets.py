"""PUC 5.1 value joins and statement exits differ at enclosing arm transfers."""

import re

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

ASSIGNMENT = re.compile(r"(?m)^ +\w+ = .* (?:and|or) ")


@pytest.fixture(params=["5.1.5", "lnum32", "lnum32-float", "lnum64"])
def profile(request):
    return request.param


@pytest.fixture(params=["debug", "strip"])
def compiler(request, profile):
    result = Compiler("puc" if profile == "5.1.5" else "lnum", profile, request.param)
    result.provenance()
    return result


def check(compiler, source, driver):
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    for body in (source, rebuilt.source):
        text = f"local function make(...)\n{body}\nend\n{driver}\n"
        assert execute(runtime(compiler), text.encode()) == (b"", b"")
    return rebuilt.source


@pytest.mark.parametrize("explicit", [False, True], ids=["value-join", "statement-exit"])
def test_field_assignments_at_elseif_tail(compiler, explicit):
    last = "if x then x=x.baz end" if explicit else "x=x and x.baz"
    source = f"""return function(t,mode)
 local x=t
 if mode then
  x=x and x.foo
  x=x and x.bar
  {last}
 elseif other() then
  x=x and x.foo
 end
 return x
end"""
    driver = """
local trace,enabled
local function append(key) trace=trace..key end
function other() append('other');return enabled end
local function node(key,next_value)
 return setmetatable({}, {__index=function(_,field)
  assert(field==key)
  append(field)
  return next_value
 end})
end
local chain=node('foo',node('bar',node('baz',24)))
local run=make()
trace=''
assert(run(chain,true)==24 and trace=='foobarbaz')
trace=''
assert(run(node('foo',false),true)==false and trace=='foo')
trace=''
assert(run(node('foo',nil),true)==nil and trace=='foo')
trace=''
enabled=false
assert(run(chain,false)==chain and trace=='other')
trace=''
enabled=true
assert(run(node('foo',12),false)==12 and trace=='otherfoo')
trace=''
assert(run(nil,true)==nil and trace=='')
"""
    rebuilt = check(compiler, source, driver)
    assert bool(ASSIGNMENT.search(rebuilt)) == (not explicit), rebuilt


@pytest.mark.parametrize(
    "body,check_values",
    [
        pytest.param(
            "if flag then x=x and visit(x) else observe(x) end",
            """
local marker={}
assert(run(nil,true)==nil)
assert(run(false,true)==false)
assert(log=='')
assert(run(marker,true)==17 and received==marker and log=='visit')
assert(run(marker,false)==marker and received==marker and log=='visitobserve')
""",
            id="and-call",
        ),
        pytest.param(
            "if flag then x=x or visit(x) else observe(x) end",
            """
local marker={}
assert(run(marker,true)==marker and log=='')
assert(run(nil,true)==17 and received==nil and log=='visit')
assert(run(false,true)==17 and received==false and log=='visitvisit')
assert(run(marker,false)==marker and received==marker and log=='visitvisitobserve')
""",
            id="or-call",
        ),
        pytest.param(
            "if flag then x=x and {x} else observe(x) end",
            """
local marker={}
assert(run(nil,true)==nil and run(false,true)==false)
local new=run(marker,true)
assert(new~=marker and new[1]==marker and log=='')
assert(run(marker,false)==marker and received==marker and log=='observe')
""",
            id="table-operand",
        ),
        pytest.param(
            "if flag then x=x and x[key] else observe(x) end",
            """
local object=setmetatable({}, {__index=function(_,key) log=log..key; return 17 end})
assert(run(nil,true,'selected')==nil and run(false,true,'selected')==false and log=='')
assert(run(object,true,'selected')==17 and log=='selected')
assert(run(object,false,'ignored')==object and received==object and log=='selectedobserve')
""",
            id="computed-index",
        ),
    ],
)
def test_tail_values_remain_lazy_and_single(compiler, body, check_values):
    source = f"return function(x,flag,key) {body};return x end"
    driver = (
        """
local log,received='',nil
function visit(x) log=log..'visit'; received=x;return 17,21 end
function observe(x) log=log..'observe';received=x end
local run=make()
"""
        + check_values
    )
    assert ASSIGNMENT.search(check(compiler, source, driver))


def test_or_prefix_preserves_false_and_nil_before_and_rhs(compiler):
    source = """return function(x,flag)
 if flag then x=(gate() or x) and visit(x) else observe(x) end
 return x
end"""
    driver = """
local calls,said,received=0,nil,nil
function gate() calls=calls+1;return said end
function visit(x) calls=calls+1;received=x;return 19 end
function observe(x) error('unexpected observe') end
local run=make()
assert(run(nil,true)==nil and calls==1)
assert(run(false,true)==false and calls==2)
said=false
assert(run(0,true)==19 and received==0 and calls==4)
said=true
assert(run(false,true)==19 and received==false and calls==6)
"""
    assert ASSIGNMENT.search(check(compiler, source, driver))


def test_explicit_statement_skips_arm_transfer_even_with_unrelated_rhs(compiler):
    source = """return function(x,y,flag)
 if flag then if x then x=y end else observe(x) end
 return x
end"""
    driver = """
local seen
function observe(x) seen=x end
local run=make()
assert(run(0,17,true)==17 and seen==nil)
assert(run(false,17,true)==false and seen==nil)
assert(run(nil,17,false)==nil and seen==nil)
assert(run(9,17,false)==9 and seen==9)
"""
    assert not ASSIGNMENT.search(check(compiler, source, driver))


def test_empty_outer_else_retains_a_zero_jump(compiler):
    source = """return function(x,flag)
 if flag then x=x and x.foo else end
 return x
end"""
    driver = """
local run=make()
local obj={foo=7}
assert(run(obj,false)==obj and run(obj,true)==7)
assert(run(nil,true)==nil and run(false,true)==false)
"""
    out = check(compiler, source, driver)
    assert ASSIGNMENT.search(out) and out.count("-- Empty branch") == 1, out


def test_empty_outer_else_can_receive_a_testset_copy(compiler):
    source = """return function(x,flag,y)
 if flag then x=x and (y or visit(x)) else end
 return x
end"""
    driver = """
local count=0
local token={}
function visit(x)
 assert(x==token)
 count=count+1
 return 17,fail
end
local run=make()
assert(run(false,true,20)==false and count==0)
assert(run(nil,true,20)==nil and count==0)
assert(run(token,false,false)==token and count==0)
assert(run(token,true,20)==20 and count==0)
assert(run(token,true,false)==17 and count==1)
assert(run(token,true,nil)==17 and count==2)
"""
    out = check(compiler, source, driver)
    assert ASSIGNMENT.search(out) and out.count("-- Empty branch") == 1, out


@pytest.mark.parametrize("explicit", [False, True], ids=["value-join", "statement"])
def test_while_tail_targets_native_backedge(compiler, explicit):
    update = "if x then x=x.foo end" if explicit else "x=x and x.foo"
    source = f"""return function(x,n)
 while n>0 do
  n=n-1
  {update}
 end
 return x
end"""
    driver = """
local count=0
local object=setmetatable({}, {__index=function(_,k) assert(k=='foo');count=count+1;return false end})
local run=make()
assert(run(object,3)==false and count==1)
assert(run(object,0)==object and count==1)
assert(run(nil,2)==nil and run(false,2)==false and count==1)
"""
    out = check(compiler, source, driver)
    assert bool(ASSIGNMENT.search(out)) == (not explicit), out


def test_number_update_keeps_distinct_control_edges(compiler):
    source = """return function(n,flag)
 if flag then
  n=(n<10 and n) or n-10
 else
  n=(n<10 and n+10) or n
 end
 return n
end"""
    driver = """
local run=make()
for _,n in ipairs({-40,-1,0,5,9,10,11,80}) do
 assert(run(n,true)==(n<10 and n or n-10))
 assert(run(n,false)==(n<10 and n+10 or n))
end
"""
    out = check(compiler, source, driver)
    assert len(ASSIGNMENT.findall(out)) == 2, out


@pytest.mark.parametrize("explicit", [False, True], ids=["value-join", "statement"])
def test_comparison_and_constructor_tail(compiler, explicit):
    update = (
        "if kind(x)~='list' or not x then x={x} end"
        if explicit
        else "x=(kind(x)=='list' and x) or {x}"
    )
    source = f"""return function(x,flag)
 if flag then {update} else x={{}} end
 return x
end"""
    driver = """
local calls=0
local list={}
function kind(x)
 calls=calls+1
 if x==list or not x then return 'list' end
 return 'other'
end
local run=make()
assert(run(list,true)==list and calls==1)
local false_table=run(false,true)
assert(type(false_table)=='table' and false_table[1]==false and calls==2)
local nil_table=run(nil,true)
assert(type(nil_table)=='table' and nil_table[1]==nil and calls==3)
local number_table=run(12,true)
assert(number_table[1]==12 and calls==4)
assert(next(run(list,false))==nil and calls==4)
"""
    out = check(compiler, source, driver)
    assert bool(ASSIGNMENT.search(out)) == (not explicit), out


def test_condition_can_mutate_captured_operand_before_its_test(compiler):
    source = """return function(x,flag)
 local function change(value) x=value end
 if flag then
  x=(condition(change) and x) or result(x)
 else
  report(x)
 end
 return x,change
end"""
    driver = """
local seen,fallback=0,0
local marker={}
local replacement,truth=marker,true
function condition(change)
 seen=seen+1
 change(replacement)
 return truth
end
function result(x)
 fallback=fallback+1
 assert(x==replacement)
 return 'fallback'
end
function report(x) assert(x==false) end
local run=make()
local value,change=run(false,true)
assert(value==marker and seen==1 and fallback==0)
value,change=run(false,false)
assert(value==false and seen==1 and fallback==0)
replacement,truth=false,true
value,change=run(marker,true)
assert(value=='fallback' and seen==2 and fallback==1)
replacement,truth=marker,nil
value,change=run(false,true)
assert(value=='fallback' and seen==3 and fallback==2)
"""
    assert ASSIGNMENT.search(check(compiler, source, driver))
