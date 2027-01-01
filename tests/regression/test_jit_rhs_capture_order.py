"""LuaJIT captures an assignment destination before parsing its call."""

import re

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(params=["luajit-v2.0", "luajit-2.0-2024-01-fr1", "luajit-v2.1", "luajit-fr1"])
def release(request):
    return request.param


@pytest.fixture(params=["strip", "debug"])
def compiler(request, release):
    result = Compiler("luajit", release, request.param)
    result.provenance()
    return result


def check(compiler, source, driver):
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    if compiler.mode == "strip":
        assert compiler.dump(source) == compiler.dump(rebuilt.source), rebuilt.source
    for body in (source, rebuilt.source):
        runner = f"local function make(...)\n{body}\nend\n{driver}\n"
        assert execute(runtime(compiler), runner.encode()) == (b"", b"")
    return rebuilt.source


@pytest.mark.parametrize("saved", [False, True], ids=["direct", "saved"])
def test_nested_callee_and_own_destination(compiler, saved):
    update = "local value=f(a); a=value" if saved else "a=f(a)"
    source = f"""local f=...
return function(a)
 return function() {update} end,function() return a end
end"""
    driver = """
local seen={}
local get
local seed=make(function(old)
 assert(get()==old)
 seen[#seen+1]=old
 return old+1,'unused'
end)
local update
update,get=seed(7)
assert(select('#',update())==0 and get()==8)
assert(select('#',update())==0 and get()==9)
assert(table.concat(seen,',')=='7,8')
"""
    result = check(compiler, source, driver)
    # The root's vararg binding is the only mandatory local initializer.
    assert result.count("local ") == 1 + int(saved)


@pytest.mark.parametrize("saved", [False, True], ids=["direct", "saved"])
def test_guarded_field_callee_reads_capture_after_lookup(compiler, saved):
    update = "local value=obj.step(x,n); x=value" if saved else "x=obj.step(x,n)"
    source = f"""local check,x,obj=...
return function(t)
 local n=check(t.key)
 if n then {update} end
end,function(v) x=v end,function() return x end"""
    driver = """
local events={}
local run,put,get
local obj=setmetatable({}, {__index=function(_,key)
 assert(key=='step' and get()=='initial')
 events[#events+1]='lookup'
 put('from lookup')
 return function(old,n)
  assert(old=='from lookup' and get()==old and n==42)
  events[#events+1]='call'
  put('from call')
  return 'from result','unused'
 end
end})
run,put,get=make(function(key)
 events[#events+1]=key
 if key=='pass' then return 42 end
end,'initial',obj)
assert(select('#',run({key='skip'}))==0 and get()=='initial')
assert(select('#',run({key='pass'}))==0 and get()=='from result')
assert(table.concat(events,',')=='skip,pass,lookup,call')
"""
    result = check(compiler, source, driver)
    assert bool(re.search(r"(?m)^\s*local \w+ = \w+\.step\(", result)) == saved


def test_saved_rhs_whose_result_is_returned(compiler):
    source = """local f,x=...
return function()
 local keep=f(x)
 x=keep
 return keep
end,function() return x end"""
    driver = """
local get
local run
run,get=make(function(old)
 assert(get()==old and old=='old')
 return 'new','unused'
end,'old')
local value,extra=run()
assert(value=='new' and extra==nil and get()=='new')
"""
    result = check(compiler, source, driver)
    assert re.search(r"(?m)^\s+local \w+ = \w+\(\w+\)$", result)
