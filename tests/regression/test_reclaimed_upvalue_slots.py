"""Exercise private table assignments when the instruction after a store reuses its slot."""

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


def check(cc, source, body, exact=True):
    original = cc.compile(source)
    recovered = reconstruct(original, strict=True)
    if exact:
        assert compare_chunks(original, cc.compile(recovered.source)).status == "exact"
    for text in (source, recovered.source):
        driver = "local run=function(...)\n" + text + "\nend\n" + body
        assert execute(runtime(cc), driver.encode()) == (b"", b"")
    return recovered.source


@pytest.mark.parametrize("family,release", [("lnum", "lnum32"), ("puc", "5.1.5")])
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("saved", [False, True])
def test_loop_reloads_stored_upvalue(family, release, mode, saved):
    setup = "local keep=lib.fetch('x',2); result=keep" if saved else "result=lib.fetch('x',2)"
    tail = "return result,keep" if saved else "return result"
    test = """local result
return function()
    SETUP
    while not result do result=lib.fetch('x',2); tick() end
    TAIL
end""".replace("SETUP", setup).replace("TAIL", tail)
    driver = """
local count,ticks=0,0
lib={fetch=function(key,n)
    assert(key=='x' and n==2 and count<4)
    count=count+1
    if count==1 then return false,7 end
    if count==2 then return nil,9 end
    return 14,11
end}
function tick() ticks=ticks+1 end
local a,b=run()()
assert(a==14 and b==SAVED and count==3 and ticks==2)
""".replace("SAVED", "false" if saved else "nil")
    check(Compiler(family, release, mode), test, driver)


@pytest.fixture(params=[(release, mode) for release in NATIVE_JIT for mode in ("strip", "debug")])
def jit(request):
    return Compiler("luajit", *request.param)


def test_table_replacement_before_global_iterator(jit):
    check(
        jit,
        """local a,b,c,visit=...
return function(items)
    a={}
    b={}
    c={}
    for _,v in ipairs(items) do visit(v) end
end""",
        """
local values={}
run(nil,nil,nil,function(x) values[#values+1]=x end)({3,7})
assert(values[1]==3 and values[2]==7)
""",
    )


def test_table_replacement_before_other_upvalue_test(jit):
    check(
        jit,
        """local a,b,c,d=...
return function()
    a={}
    b={}
    c={}
    if d then
        for k,v in pairs(d) do v:reset(); d[k]=nil end
    end
end""",
        """
local n=0
local pending={{reset=function()n=n+1 end}}
run(nil,nil,nil,pending)()
assert(n==1 and next(pending)==nil)
run(nil,nil,nil,nil)()
""",
    )


def test_field_address_precedes_conditional_method_argument(jit):
    check(
        jit,
        """local lib=...
return function(t)
    for k,v in pairs(t.rows or {}) do
        t.out[k]=lib:adjust(k,v.values or {})
        for a,b in ipairs(v) do act(a,b) end
    end
end""",
        """
local before,after={},{}
local count=0
local t={rows={test={1,2}},out=before}
local lib={}
function lib:adjust(k,v)
    assert(k=="test" and next(v)==nil)
    t.out=after
    return 22,33
end
function act(i,x) assert(i==x) count=count+1 end
run(lib)(t)
assert(before.test==22 and after.test==nil and count==2)
""",
    )


def test_saved_address_survives_a_replacement(jit):
    check(
        jit,
        """local lib=...
return function(t,k,v)
    local target=t.out
    target[k]=lib:adjust(k,v.values or {})
    notify()
    return target
end""",
        """
local first={}
local t={out=first}
local lib={adjust=function() t.out={}; return 99 end}
function notify() assert(first.q==99) end
assert(run(lib)(t,"q",{})==first and not t.out.q)
""",
        exact=False,
    )
