"""Prove the slots used by omitted initial nils and copied return values."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

COMPILERS = [
    *(("puc", v) for v in ("5.1.5", "5.2.4", "5.3.6", "5.4.8", "5.5.0")),
    ("lnum", "lnum32"),
    ("lnum", "lnum32-float"),
    ("lnum", "lnum64"),
    ("luajit", "luajit-v2.0"),
    ("luajit", "luajit-fr1"),
    ("luajit", "luajit-v2.1"),
]


@pytest.fixture(params=["strip", "debug"])
def mode(request):
    return request.param


def check(spec, mode, source, driver):
    c = Compiler(*spec, mode)
    c.provenance()
    body = c.compile(source)
    rec = reconstruct(body, strict=True)
    assert grade(c, body, rec) == "exact", rec.source
    for text in (source, rec.source):
        program = f"local function build(...)\n{text}\nend\n{driver}"
        assert execute(runtime(c), program.encode()) == (b"", b"")


@pytest.mark.parametrize("spec", COMPILERS)
@pytest.mark.parametrize("saved", [True, False])
def test_closure_at_the_start_of_a_return_list(spec, mode, saved):
    expr = (
        "local function lookup(_,k) return t[k] end;return lookup,t"
        if saved
        else "return function(_,k)return t[k] end,t"
    )
    source = "return function(t) if not t then t={} end;" + expr + " end"
    driver = """
local make=build()
local a,t=make()
local b,u=make({})
assert(a~=b and t~=u)
t.field=false
u.field=4
assert(a(nil,'field')==false and b(nil,'field')==4)
    """
    check(spec, mode, source, driver)


@pytest.mark.parametrize("spec", COMPILERS)
@pytest.mark.parametrize("saved", [True, False])
def test_local_call_below_a_return_list(spec, mode, saved):
    check_read = "local status=lib.lookup('tag');if status>0" if saved else "if lib.lookup('tag')>0"
    source = "return function() " + check_read + " then return nil,'value' end return true end"
    driver = """
local run=build()
local counter=0
lib={lookup=function(k) assert(k=='tag');counter=counter+1;return 2-counter,99 end}
local function expect(...)
 assert(select('#',...)==2)
 local a,b=...
 assert(a==nil and b=='value')
end
expect(run())
assert(run()==true and counter==2)
"""
    check(spec, mode, source, driver)


@pytest.mark.parametrize("spec", [COMPILERS[0], *COMPILERS[5:8]])
@pytest.mark.parametrize("global_names", [True, False])
def test_first_nil_can_be_implicit_before_a_second_nil_load(spec, mode, global_names):
    prefix = "" if global_names else "local a,b,c=...;"
    source = (
        prefix
        + """
        return function() a=nil; b=nil; c=nil; notify(7) end,
               function() return a,b,c end
    """
    )
    driver = """
local called=0
function notify(x) assert(x==7);called=called+1 end
a,b,c=1,false,3
local clear,read=build(1,false,3)
local function check3(v,w,x,...)
 assert(select('#',...)==3)
 local d,e,f=...
 assert(d==v and e==w and f==x)
end
check3(1,false,3,read())
clear()
check3(nil,nil,nil,read())
assert(called==1)
"""
    check(spec, mode, source, driver)


@pytest.mark.parametrize("spec", [COMPILERS[0], *COMPILERS[5:8]])
def test_an_argument_at_the_same_index_is_not_an_implicit_nil(spec, mode):
    source = "local a,b=...;return function(v) a=v;b=nil;return a end"
    driver = "local set=build('initial','unused');assert(set(false)==false and set(0)==0)"
    check(spec, mode, source, driver)
