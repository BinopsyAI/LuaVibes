"""LuaJIT scratch registers around address evaluation, short circuits and call results."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=[(release, mode) for release in NATIVE_JIT for mode in ("strip", "debug")])
def compiler(request):
    return Compiler("luajit", *request.param)


def run(compiler, source, checks, *, exact=True):
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    if exact:
        assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
        if compiler.mode == "strip":
            assert compiler.dump(source) == compiler.dump(result.source)
    program = "local make=function(...)\nSOURCE\nend\n" + checks + "\nprint('ok')"
    for body in (source, result.source):
        assert execute(runtime(compiler), program.replace("SOURCE", body).encode()) == (
            b"ok\n",
            b"",
        )
    return result.source


def test_upvalue_stores_and_local_arguments(compiler):
    run(
        compiler,
        """local a,b,c=...
return function(x,y,k)
    a[k]=x
    b[k]=y
    c[k]=nil
    if x then a[k]=c end
    return x,y
end""",
        """
local a,b,c={}, {}, {test=2}
local f=make(a,b,c)
local x,y=f(1,2,"test")
assert(x==1 and y==2)
assert(a.test==c and b.test==2 and c.test==nil)
f(false,"y","test")
assert(a.test==false and b.test=="y")
""",
    )


def test_eager_store_before_loop_reloads_receiver(compiler):
    run(
        compiler,
        """local p=...
return function(b)
    p.flag=true
    while not p.ready() do p.tick(b) end
    p.flag=false
end""",
        """
local n,p=0,{}
function p.ready() assert(p.flag) return n==3 end
function p.tick(x)
    assert(p.flag and x==42 and n<3)
    n=n+1
end
make(p)(42)
assert(n==3 and not p.flag)
""",
    )


def test_logical_rhs_of_comparison(compiler):
    run(
        compiler,
        """local src=...
return function(unused,v)
    if v < (src:read() or lib.default) then return end
    return src:next()
end""",
        """
local reads=0
local src={}
lib={default=3}
function src:read()
    reads=reads+1
    return self.n
end
function src:next() return self.n,5 end
local f=make(src)
assert(select('#', f(nil,2))==0)
src.n=1
local a,b=f(nil,2)
assert(a==1 and b==5 and reads==2)
""",
    )


def test_two_addresses_are_saved_before_three_results(compiler):
    run(
        compiler,
        """local a,b=...
return function(f,x)
    local c
    a.x,b.x,c=f()
    local p=a.x
    local q=b.x
    return p,q,c
end""",
        """
local seen={}
local function obj(id)
    return setmetatable({}, {__newindex=function(t,k,v)
        seen[#seen+1]=id
        rawset(t,k,v)
    end})
end
local a,b=obj(1),obj(2)
local f=make(a,b)
local x,y,z=f(function() return 1,false,3,4 end)
assert(x==1 and y==false and z==3)
assert(a.x==x and b.x==y and seen[1]==2 and seen[2]==1)
""",
    )


def test_dynamic_key_on_upvalue_read(compiler):
    run(
        compiler,
        """local x,y=...
return function(a) x[a]=y[a or 0] end""",
        """
local x,y={}, {[0]="zero",k="key"}
local f=make(x,y)
f(false)
f('k')
assert(x[false]=="zero" and x.k=="key")
""",
    )


def test_negated_tail_with_distinct_boolean_exits(compiler):
    result = run(
        compiler,
        """local x,y=...
return function(a,b) return x:get()==1 and not (0<b and f(y)) end""",
        """
local calls,tests=0,0
local obj={}
function obj:get() tests=tests+1;return self.value end
function f(y)
    assert(y==17)
    calls=calls+1
    return calls==1 and "yes" or nil
end
local evaluate=make(obj,17)
assert(evaluate(nil,2)==false and calls==0)
obj.value=1
assert(evaluate(nil,0)==true and calls==0)
assert(evaluate(nil,1)==false and calls==1)
assert(evaluate(nil,1)==true and calls==2)
assert(evaluate(nil,0/0)==true and calls==2 and tests==5)
""",
    )
    assert "goto " not in result


def test_reclaimed_receiver_before_different_method(compiler):
    run(
        compiler,
        """local a,b=...
return function(src,key,v)
    a[key]=a[src]..":"..v
    key:act(0)
    b[key]=v
end""",
        """
local a,b={src="val"},{}
local k={act=function(self,x) assert(a[self]=="val:2" and x==0) end}
make(a,b)("src",k,2)
assert(b[k]==2)
""",
    )


def test_call_operand_before_unrelated_method(compiler):
    run(
        compiler,
        """return function(x)
    local a,b
    a=lib.get(x) or ""
    if x:ready("x") then b=other(a) end
    return a,b
end""",
        """
local count=0
lib={get=function(x) count=count+1;return x.value, -1 end}
function other(x) return x.."!" end
local o={ready=function(self,key) assert(key=="x"); return self.active end}
local f=make()
local x,y=f(o)
assert(x=="" and y==nil)
o.active=true
o.value="a"
x,y=f(o)
assert(x=="a" and y=="a!" and count==2)
""",
    )


def test_early_return_keeps_conditional_operand_private(compiler):
    run(
        compiler,
        """local f,g=...
return function(a)
    local n,j
    n=f(a) or 0
    if n==0 then return end
    j=g(n)
    return n,j
end""",
        """
local count=0
local step=make(function(x) return x end,function(x) count=count+1;return x+1 end)
assert(select("#",step(nil))==0 and count==0)
local a,b=step(3)
assert(a==3 and b==4 and count==1)
""",
    )


def test_saved_addresses_survive_rebinding(compiler):
    run(
        compiler,
        """local a,b=...
return function(f)
    local first,second=a,b
    local function change(x,y) a,b=x,y end
    first.x,second.x=f(change)
    return first,second,a,b
end""",
        """
local a,b,n,m={}, {}, {}, {}
local x,y,u,v=make(a,b)(function(change) change(n,m); return 4,5 end)
assert(x==a and y==b and u==n and v==m)
assert(x.x==4 and y.x==5 and u.x==nil and v.x==nil)
""",
        exact=False,
    )


def test_live_fallback_destination_is_not_a_temporary(compiler):
    run(
        compiler,
        """local x,y=...
return function(k)
    local index=k or 'fallback'
    x[k]=y[index]
    return index
end""",
        """
local result={}
local read=make(result, {fallback=3})
assert(read(false)=="fallback" and result[false]==3)
""",
        exact=False,
    )


def test_later_mutable_upvalue_after_closure_group(compiler):
    run(
        compiler,
        """
local t = ...
local outer
do
    local a,b
    b = function() return a,outer end
    local one = function()return 1 end
    a = function() return b,one end
    outer=b
end
t.first=function() return outer end
local u,v
local read=function()return u,v end
t.read=read
v=10
return t,read
""",
        """
local t,read=make({})
local b=t.first()
local a,outer=b()
local back,one=a()
assert(b==outer and back==b and one()==1)
local x,y=read()
assert(x==nil and y==10 and t.read==read)
""",
    )


@pytest.mark.parametrize("tail", [False, True])
def test_multiple_upvalue_fields_before_optional_local(compiler, tail):
    source = """local a,b,c=...
return function(f)
    DECL
    a.x,b.x,c.xEXTRA=f()
    local p=a.x
    local q=b.x
    local y=c.x
    return p,q,yEXTRA
end"""
    source = source.replace("DECL", "local z" if tail else "").replace(
        "EXTRA", ",z" if tail else ""
    )
    run(
        compiler,
        source,
        """
local order={}
local function proxy(label)
    return setmetatable({}, {__newindex=function(t,k,v)
        order[#order+1]=label
        rawset(t,k,v)
    end})
end
local call=make(proxy("a"),proxy("b"),proxy("c"))
local a,b,c,z=call(function() return false,2,3,4,5 end)
assert(table.concat(order)=="cba")
assert(a==false and b==2 and c==3 and z==LAST)
""".replace("LAST", "4" if tail else "nil"),
    )
