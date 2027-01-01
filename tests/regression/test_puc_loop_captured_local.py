"""Recover lexical captures closed in and around PUC Lua 5.1 generic loops."""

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


def check(compiler, source, driver, *, lexical=True):
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    if lexical:
        assert rebuilt.generated_functions == 0, rebuilt.source
        assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    else:
        assert rebuilt.generated_functions > 0, rebuilt.source
    for body in (source, rebuilt.source):
        text = f"local function make(...)\n{body}\nend\n{driver}\n"
        assert execute(runtime(compiler), text.encode()) == (b"", b"")
    return rebuilt.source


READER = """local mode, registry, rows = ...
local out = {{}}
{before_loop}
for _, row in {iterator}(rows) do
 local label=row.name
 local note=row.note
 if not label then label=labelFor(row) end
 {before_flag}
 local seen=false
 if mode=='yes' then
  seen=true
  registry:add('t','key',function(other)
   if other.key and norm(other.key)==norm(row.key) then seen=false; return false end
  end)
 elseif mode=='no' then
  registry:add('t','key',function(other)
   if other.key and norm(other.key)==norm(row.key) then seen=true; return false end
  end)
 end
 out[#out+1]={{label=label,note=note,flag=seen and 'a' or 'b'}}
end
return out"""

REENTRANT = """
local rows={
 {key='alpha',name='Alpha',note=1,children={1,2}},
 {key='beta',name=false,note=false,children={3}},
 {key='gamma',note='memo',children={4,5,6}},
}
local touched=0
function norm(key) return string.lower(key) end
function labelFor(row) return 'default-'..row.key end
function touch(_) touched=touched+1 end
function stamp(row) return row.key end
function iterate(t)
 return function(state,i)
  i=i+1
  if state[i] then return i,state[i] end
 end,t,0
end
local function exercise(mode, outer_flag, inner_flag)
 local callbacks={}
 local registry={}
 function registry:add(kind,name,callback)
  assert(self==registry and kind=='t' and name=='key')
  callbacks[#callbacks+1]=callback
  local index=#callbacks
  if index==1 then
   local nested={}
   function nested:add(k,n,child)
    assert(child({key='inner'})==false)
   end
   local records=make('yes',nested,{{key='inner',name='Inner',children={7}}})
   assert(records[1].flag=='b' and records[1].label=='Inner')
  elseif index==2 then
   assert(callbacks[1]({key='ALPHA'})==false)
   assert(select('#',callback({key='ALPHA'}))==0)
  elseif index==3 then
   assert(callback({key='GAMMA'})==false)
  end
 end
 local result=make(mode,registry,rows)
 assert(#result==3 and #callbacks==3)
 assert(result[1].label=='Alpha' and result[1].note==1 and result[1].flag==outer_flag)
 assert(result[2].label=='default-beta' and result[2].note==false and result[2].flag==outer_flag)
 assert(result[3].label=='default-gamma' and result[3].note=='memo' and result[3].flag==inner_flag)
 assert(callbacks[1]({key='alpha'})==false and callbacks[2]({key='BETA'})==false)
 assert(select('#',callbacks[1]({key='beta'}))==0 and select('#',callbacks[3]({}))==0)
end
exercise('yes','a','b')
exercise('no','b','a')
assert(touched==EXPECTED)
"""


@pytest.mark.parametrize(
    "before_loop,before_flag,iterator,touched",
    [
        pytest.param("", "", "ipairs", 0, id="guard-before-flag"),
        pytest.param("", "", "iterate", 0, id="ordinary-iterator"),
        pytest.param(
            "for _, earlier in ipairs(rows) do touch(earlier) end",
            "",
            "ipairs",
            8,
            id="preceding-loop",
        ),
        pytest.param(
            "",
            "for _,child in ipairs(row.children) do touch(child) end",
            "ipairs",
            14,
            id="nested-loop-before-flag",
        ),
        pytest.param(
            "",
            "do local temporary=stamp(row); touch(temporary) end",
            "ipairs",
            8,
            id="reused-slot-call",
        ),
        pytest.param(
            "",
            "do local temporary=true; touch(temporary) end",
            "ipairs",
            8,
            id="reused-slot-boolean",
        ),
    ],
)
def test_escaping_and_reentrant_callbacks(compiler, before_loop, before_flag, iterator, touched):
    source = READER.format(before_loop=before_loop, before_flag=before_flag, iterator=iterator)
    output = check(compiler, source, REENTRANT.replace("EXPECTED", str(touched)))
    if before_flag.startswith("do "):
        assert "\n  do\n" in output, output


@pytest.mark.parametrize(
    "flag_setup,tail,initial",
    [
        pytest.param("", "out[#out+1]=row.key", "false", id="branch-before-continuation"),
        pytest.param(
            "if initial(row) then seen=true end",
            "out[#out+1]=row.key",
            "true",
            id="guarded-initial-boolean",
        ),
        pytest.param("if initial(row) then seen=true end", "", "true", id="branch-at-latch"),
    ],
)
def test_inner_branch_local_has_independent_lifetime(compiler, flag_setup, tail, initial):
    source = f"""local rows,add=...
local out={{}}
for _,row in ipairs(rows) do
 if row.ok then
  local seen=false
  {flag_setup}
  add(function(key,next_value)
   local old=seen
   if key==row.key then seen=next_value end
   return old,seen,row
  end)
 end
 {tail}
end
return out"""
    driver = f"""
local callbacks={{}}
local rows={{{{ok=true,key='first'}},{{key='skip'}},{{ok=true,key='last',seen=true}}}}
function initial(row) return row.seen end
local result=make(rows,function(f) callbacks[#callbacks+1]=f end)
assert(#callbacks==2)
local old,now,row=callbacks[1]('first',true)
assert(old==false and now==true and row==rows[1])
old,now,row=callbacks[2]()
assert(old=={initial} and now=={initial} and row==rows[3])
old,now,row=callbacks[1]('first',nil)
assert(old==true and now==nil and row==rows[1])
old,now,row=callbacks[2]('last',false)
assert(old=={initial} and now==false and row==rows[3])
assert(select('#',callbacks[1]())==3)
old,now,row=callbacks[1]()
assert(old==nil and now==nil and row==rows[1])
assert(#result=={3 if tail else 0})
"""
    check(compiler, source, driver)


def test_defaulted_capture_inside_nested_generic_loop(compiler):
    source = """local groups,add=...
for _,group in ipairs(groups) do
 for _,row in ipairs(group) do
  local label=row.name
  if not label then label=labelFor(row) end
  local seen=false
  add(function(key,name)
   if key==row.key then seen=not seen; label=name end
   return seen,label,row
  end)
 end
end"""
    driver = """
local callbacks={}
local first={name=false,key='one'}
local second={name='original',key='two'}
function labelFor(row) return 'fallback-'..row.key end
make({{first},{second}},function(f) callbacks[#callbacks+1]=f end)
local a,b,c=callbacks[1]()
assert(a==false and b=='fallback-one' and c==first)
a,b,c=callbacks[2]()
assert(a==false and b=='original' and c==second)
a,b,c=callbacks[1]('one','changed')
assert(a==true and b=='changed' and c==first)
a,b,c=callbacks[2]('one','unrelated')
assert(a==false and b=='original' and c==second)
a,b,c=callbacks[1]('one',false)
assert(a==false and b==false and c==first)
"""
    check(compiler, source, driver)


def test_outer_binding_is_shared_across_iterations(compiler):
    source = """local rows,add=...
local value=false
for _,row in ipairs(rows) do
 add(function(change)
  if change~=nil then value=change end
  return value,row
 end)
end"""
    driver = """
local callbacks={}
local rows={{key=1},{key=2}}
make(rows,function(f)callbacks[#callbacks+1]=f end)
local a,b=callbacks[1](17)
assert(a==17 and b==rows[1])
a,b=callbacks[2]()
assert(a==17 and b==rows[2])
a,b=callbacks[2](false)
assert(a==false and b==rows[2])
a,b=callbacks[1]()
assert(a==false and b==rows[1])
"""
    check(compiler, source, driver)


def test_previous_closed_binding_and_later_flag_share_a_register(compiler):
    source = """local rows,add=...
for _,row in ipairs(rows) do
 do
  local old=row.key
  add(function(x) if x then old=x end;return old end)
 end
 local seen=false
 add(function(x)
  if x==row.key then seen=true end
  return seen,row
 end)
end"""
    driver = """
local callbacks={}
local rows={{key='one'},{key='two'}}
make(rows,function(f) callbacks[#callbacks+1]=f end)
assert(#callbacks==4 and callbacks[1]()=='one' and callbacks[3]()=='two')
local seen,row=callbacks[2]()
assert(seen==false and row==rows[1])
assert(callbacks[1]('changed')=='changed')
seen,row=callbacks[2]('one')
assert(seen==true and row==rows[1])
seen,row=callbacks[4]()
assert(seen==false and row==rows[2])
assert(callbacks[1]()=='changed' and callbacks[3]()=='two')
"""
    check(compiler, source, driver)


def test_break_with_a_skipped_write_keeps_safe_boxing(profile):
    compiler = Compiler("puc" if profile == "5.1.5" else "lnum", profile, "strip")
    compiler.provenance()
    source = """local rows,add=...
local output=false
for _,row in ipairs(rows) do
 local seen=false
 add(function(x)
  if x then seen=x end
  return seen,row
 end)
 if row.stop then break end
 seen=true
 output=seen
end
return output"""
    driver = """
local rows={{},{stop=true},{}}
local callbacks={}
assert(make(rows,function(f) callbacks[#callbacks+1]=f end)==true)
assert(#callbacks==2)
local seen,row=callbacks[1]()
assert(seen==true and row==rows[1])
seen,row=callbacks[2]()
assert(seen==false and row==rows[2])
seen,row=callbacks[1](17)
assert(seen==17 and row==rows[1])
assert(callbacks[2]()==false)
"""
    check(compiler, source, driver, lexical=False)


def test_unproven_capture_keeps_safe_boxing(profile):
    compiler = Compiler("puc" if profile == "5.1.5" else "lnum", profile, "strip")
    compiler.provenance()
    source = """local rows,save=...
for _,row in ipairs(rows) do
 local value=read(row)
 if alternate(row) then value=other(row) end
 save(function(x)
  local old=value
  if x~=nil then value=x end
  return old,row
 end)
end"""
    driver = """
local callbacks={}
local rows={{key=1},{key=2,other=true}}
function read(row) return row.key end
function alternate(row) return row.other end
function other(row) return row.key*10 end
make(rows,function(f) callbacks[#callbacks+1]=f end)
local a,b=callbacks[1](30)
assert(a==1 and b==rows[1])
a,b=callbacks[2](40)
assert(a==20 and b==rows[2])
a,b=callbacks[1]()
assert(a==30 and b==rows[1])
a,b=callbacks[2]()
assert(a==40 and b==rows[2])
"""
    check(compiler, source, driver, lexical=False)
