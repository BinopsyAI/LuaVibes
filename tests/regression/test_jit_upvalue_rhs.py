"""Reverse LuaJIT upvalue stores use private operands and resolve the LHS first."""

import re

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

RELEASES = ["luajit-2.0-2024-01-fr1", "luajit-v2.0", "luajit-v2.1", "luajit-fr1"]
PARALLEL = re.compile(r"(?m)^ +\w+, \w+(?:, \w+)* = ")


@pytest.fixture(params=RELEASES)
def release(request):
    return request.param


@pytest.fixture(params=["debug", "strip"])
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
        text = f"local function make(...)\n{body}\nend\n{driver}\n"
        assert execute(runtime(compiler), text.encode()) == (b"", b"")
    return rebuilt.source


def test_parallel_redirect_during_field_write(compiler):
    source = """local lib=...
return function(t,k)
 local function redirect(new_t,new_k) t,k=new_t,new_k end
 lib.register(redirect)
 t[k],t.stop=nil,nil
 lib.read(t)
 return t,k
end"""
    driver = """
local redirect
local first_writes=0
local replacement={original=2,updated=3}
local original=setmetatable({}, {__newindex=function(_,key,value)
 assert(key=='stop' and value==nil)
 first_writes=first_writes+1
 redirect(replacement,'updated')
end})
local run=make({register=function(f) redirect=f end, read=function(t)
 assert(t==replacement and t.original==2 and t.updated==nil)
end})
local table_after,key_after=run(original,'original')
assert(table_after==replacement and key_after=='updated' and first_writes==1)
"""
    assert PARALLEL.search(check(compiler, source, driver))


@pytest.mark.parametrize("left", ["false", "probe()"], ids=["primitive", "call"])
def test_parallel_literals_in_guard(compiler, left):
    source = f"""local prefs,want,active,tag=...
return function(row)
 if row.a~=prefs.mode and row.b==want then
  active,tag={left},'changed'
  return false
 end
end,function() return active,tag end"""
    driver = f"""
local calls=0
local run,get=make({{mode='in'}},42,true,'old')
function probe()
 local active,tag=get()
 assert(active==true and tag=='old')
 calls=calls+1
 return false,'unused result'
end
assert(select('#',run({{a='in',b=42}}))==0)
assert(select('#',run({{a='out',b=41}}))==0)
local a,b=get()
assert(a==true and b=='old')
assert(run({{a='out',b=42}})==false)
a,b=get()
assert(a==false and b=='changed' and calls=={int(left != "false")})
"""
    assert PARALLEL.search(check(compiler, source, driver))


@pytest.mark.parametrize(
    "body,expected",
    [
        pytest.param("a,b=x,y", (3, 5, 8), id="local-rhs"),
        pytest.param("a,b=y,x; return x", (5, 3, 8), id="follow-lower-return"),
        pytest.param("a,b=x,y; local sum=x+y; return sum", (3, 5, 8), id="next-binding"),
        pytest.param("a,b=false,'changed'", (False, "changed", 8), id="string"),
        pytest.param("a,b=1,2; return 0", (1, 2, 8), id="number"),
        pytest.param("a,b=false,nil; return nil", (False, None, 8), id="primitive"),
        pytest.param("a,b=nil,nil", (None, None, 8), id="two-nils"),
        pytest.param("a,b=x,42; return false", (3, 42, 8), id="local-and-literal"),
        pytest.param("a,b=x", (3, None, 8), id="one-omitted-result"),
        pytest.param("a,b,c=x,y", (3, 5, None), id="omitted-after-two-operands"),
        pytest.param("a,b,c=x,true,y; return false", (3, True, 5), id="three-destinations"),
        pytest.param("a,b,c=x,y,z", (3, 5, 7), id="three-local-operands"),
    ],
)
def test_upvalue_operand_variants(compiler, body, expected):
    source = f"""local a,b,c=...
return function(x,y,z)
 {body}
end,function() return a,b,c end"""
    a, b, c = (
        "nil" if value is None else str(value).lower() if isinstance(value, bool) else repr(value)
        for value in expected
    )
    driver = f"""
local run,get=make(6,7,8)
run(3,5,7)
local a,b,c=get()
assert(a=={a} and b=={b} and c=={c})
"""
    assert PARALLEL.search(check(compiler, source, driver))


def test_reverse_already_numbered_destinations(compiler):
    source = """local a,b=...
return function(x,y)
 record(b,a)
 a,b=x,y
 a,b=true,'next'
 return false
end,function() return a,b end"""
    driver = """
local called=false
function record(b,a) assert(a=='old-a' and b=='old-b'); called=true end
local run,get=make('old-a','old-b')
assert(run('a','b')==false and called)
local a,b=get()
assert(a==true and b=='next')
"""
    assert len(PARALLEL.findall(check(compiler, source, driver))) == 2


@pytest.mark.parametrize("tail", ["", "return false"], ids=["terminal", "return-window"])
def test_effectful_rhs_before_either_upvalue_store(compiler, tail):
    source = f"""local a,b=...
return function()
 a,b=produce('left'),produce('right')
 {tail}
end,function() return a,b end"""
    driver = """
local run,get=make('old-a','old-b')
local calls={}
function produce(label)
 local a,b=get()
 assert(a=='old-a' and b=='old-b')
 calls[#calls+1]=label
 return label,'extra'
end
run()
local a,b=get()
assert(a=='left' and b=='right' and table.concat(calls,',')=='left,right')
"""
    assert PARALLEL.search(check(compiler, source, driver))


@pytest.mark.parametrize(
    "body,expected",
    [
        pytest.param("a,b,c=x,produce()", "a=='x' and b=='one' and c=='two'", id="final-call"),
        pytest.param("a,b,c=x,...", "a=='x' and b=='var1' and c=='var2'", id="final-vararg"),
        pytest.param("a,b=(produce())", "a=='one' and b==nil and c=='old-c'", id="one-result"),
    ],
)
def test_fixed_prefix_and_final_arity(compiler, body, expected):
    source = f"""local a,b,c=...
return function(x, ...)
 {body}
end,function() return a,b,c end"""
    driver = f"""
local run,get=make('old-a','old-b','old-c')
local calls=0
function produce()
 local a,b,c=get()
 assert(a=='old-a' and b=='old-b' and c=='old-c')
 calls=calls+1
 return 'one','two','three'
end
run('x','var1','var2','var3')
local a,b,c=get()
assert({expected} and calls=={int("produce()" in body)})
"""
    assert PARALLEL.search(check(compiler, source, driver))


def test_final_local_is_read_after_effectful_first_rhs(compiler):
    source = """local a,b=...
return function(x,t)
 local function change(v) t=v end
 register(change)
 a,b=produce(x),t
 return false
end,function() return a,b end"""
    driver = """
local run,get=make('old-a','old-b')
local change
function register(f) change=f end
function produce(x)
 local a,b=get()
 assert(a=='old-a' and b=='old-b')
 change('new-t')
 return x,'unused'
end
assert(run('new-a','old-t')==false)
local a,b=get()
assert(a=='new-a' and b=='new-t')
"""
    assert PARALLEL.search(check(compiler, source, driver))


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("b=y; a=x", id="no-temporary"),
        pytest.param("local saved=x; b=y; a=saved", id="fresh-captures-in-store-order"),
        pytest.param("record(a,b); local saved=x; b=y; a=saved; return x", id="no-release"),
        pytest.param("local saved=x; b=y; a=saved; return saved", id="live-temporary"),
        pytest.param("b=y; a=x; a=a", id="duplicate-destination"),
    ],
)
def test_keeps_sequential_upvalue_writes(compiler, body):
    source = f"""local a,b=...
return function(x,y)
 {body}
end,function() return a,b end"""
    driver = """
function record(a,b) assert(a=='old-a' and b=='old-b') end
local run,get=make('old-a','old-b')
run('left','right')
local a,b=get()
assert(a=='left' and b=='right')
"""
    assert not PARALLEL.search(check(compiler, source, driver))
