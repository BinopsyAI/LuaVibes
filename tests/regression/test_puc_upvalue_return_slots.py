"""Recover a PUC 5.1 upvalue expression using the alternate return window."""

import re

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(params=["5.1.5", "lnum32", "lnum32-float", "lnum64"])
def compiler(request, mode):
    profile = request.param
    result = Compiler("puc" if profile == "5.1.5" else "lnum", profile, mode)
    result.provenance()
    return result


@pytest.fixture(params=["debug", "strip"])
def mode(request):
    return request.param


def check(compiler, source, driver):
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    for body in (source, rebuilt.source):
        text = f"local function make(...)\n{body}\nend\n{driver}\n"
        assert execute(runtime(compiler), text.encode()) == (b"", b"")
    return rebuilt.source


READER = """local tools,subject,cursor=...
return function()
 local item=tools.read(subject,cursor,cursor+STEP-1)
 {update}
 if item~='' then return item else return {fallback} end
end"""

DRIVER = """
STEP=2
conf={{step=3}}
local subject={{}}
local calls={{}}
local captured={{}}
local starts={{{starts}}}
local function read(s,a,b)
 assert(s==subject and a==starts[#calls+1] and b==a+1)
 calls[#calls+1]=a
 if #calls == 2 then return '' end
 return 'token'
end
local function put(callback) captured[#captured+1]=callback end
local run=make({{read=read,step=4,put=put}},subject,3)
assert(run()=='token')
local function check_fallback(...)
 assert(select('#',...)==1)
 local value = ...
 {check_fallback}
end
check_fallback(run())
assert(run()=='token' and #calls==3)
{check_captures}
"""


@pytest.mark.parametrize(
    "update,starts",
    [
        pytest.param("cursor=cursor+STEP", "3,5,7", id="arithmetic"),
        pytest.param("cursor=(cursor+STEP*2)-STEP", "3,5,7", id="chained-arithmetic"),
        pytest.param("cursor=cursor+conf.step", "3,6,9", id="global-field"),
        pytest.param("cursor=cursor+tools.step", "3,7,11", id="upvalue-field"),
        pytest.param("cursor=tools.step+cursor", "3,7,11", id="upvalue-field-first"),
        pytest.param("cursor=cursor+cursor", "3,6,12", id="aliased-operands"),
        pytest.param("local step=tools.step; cursor=cursor+step", "3,7,11", id="saved-step"),
        pytest.param(
            "local saved=cursor+STEP; cursor=saved+tools.step",
            "3,9,15",
            id="earlier-saved-arithmetic",
        ),
    ],
)
def test_upvalue_update(compiler, update, starts):
    check(
        compiler,
        READER.format(update=update, fallback="nil"),
        DRIVER.format(starts=starts, check_fallback="assert(value==nil)", check_captures=""),
    )


@pytest.mark.parametrize(
    "fallback,check_fallback",
    [
        pytest.param("nil", "assert(value==nil)", id="saved-window"),
        pytest.param("saved", "assert(value==7)", id="second-use"),
        pytest.param("function() return saved end", "assert(value()==7)", id="captured-value"),
    ],
)
def test_saved_upvalue_rhs(compiler, fallback, check_fallback):
    check(
        compiler,
        READER.format(update="local saved=cursor+STEP; cursor=saved", fallback=fallback),
        DRIVER.format(starts="3,5,7", check_fallback=check_fallback, check_captures=""),
    )


@pytest.mark.parametrize(
    "after_note, expected",
    [pytest.param("", 7, id="same-value"), pytest.param("saved=saved+1;", 8, id="updated-value")],
)
def test_saved_rhs_reassigned_in_alternate(compiler, after_note, expected):
    source = f"""local cursor, step, note=...
return function(item)
 local saved=cursor+step
 cursor=saved
 if item then return item else saved=7; note(saved); {after_note} return saved end
end,function() return cursor end"""
    driver = f"""
local seen
local run,get=make(3,2,function(value) seen=value end)
assert(run('token')=='token' and get()==5 and seen==nil)
assert(run()=={expected} and get()==7 and seen==7)
"""
    rebuilt = check(compiler, source, driver)
    assert re.search(r"(?m)^  local (\w+) = \w+ \+ \w+\n  \w+ = \1$", rebuilt), rebuilt


def test_closed_capture_before_reclaimed_window(compiler):
    check(
        compiler,
        READER.format(
            update="do local saved=cursor; tools.put(function() return saved end) end\n"
            " cursor=cursor+STEP",
            fallback="nil",
        ),
        DRIVER.format(
            starts="3,5,7",
            check_fallback="assert(value==nil)",
            check_captures="assert(captured[1]()==3 and captured[2]()==5 and captured[3]()==7)",
        ),
    )


@pytest.mark.parametrize(
    "expression,first,second",
    [
        pytest.param("cursor+config.step", 12, 17, id="upvalue-read-before-lookup"),
        pytest.param("config.step+cursor", 105, 105, id="upvalue-read-after-lookup"),
    ],
)
def test_capture_order_and_mutating_rhs(compiler, expression, first, second):
    source = f"""local cursor,config=...
return function(item)
 cursor={expression}
 if item then return item end
 return nil
end,function() return cursor end,function(value) cursor=value end"""
    driver = f"""
local set
local lookups=0
local config=setmetatable({{}},{{__index=function(_,key)
 assert(key=='step')
 lookups=lookups+1
 set(100)
 return 5
end}})
local run,get,replace=make(7,config)
set=replace
assert(run('token')=='token' and get()=={first})
assert(run()==nil and get()=={second} and lookups==2)
"""
    check(compiler, source, driver)
