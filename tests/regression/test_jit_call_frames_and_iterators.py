"""Check LuaJIT call frames and iterator operands using the native compiler."""

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


def check(cc, source, checks):
    before = cc.compile(source)
    result = reconstruct(before, strict=True)
    assert compare_chunks(before, cc.compile(result.source)).status == "exact"
    for text in (source, result.source):
        driver = "local build=function(...)\n" + text + "\nend\n" + checks
        assert execute(runtime(cc), driver.encode()) == (b"", b"")
    return result.source


@pytest.fixture(params=[(r, m) for r in NATIVE_JIT for m in ("strip", "debug")])
def jit(request):
    return Compiler("luajit", *request.param)


@pytest.mark.parametrize("saved", [False, True])
def test_terminal_call_operand_and_negative_jump(jit, saved):
    test = (
        "local valid=a:get(b,c,limit or 0); if not valid"
        if saved
        else "if not a:get(b,c,limit or 0)"
    )
    check(
        jit,
        "return function(a,b,c) " + test + " then return b end end",
        """
local count=0
local function get(self,x,y,n)
    count=count+1
    assert(x==9 and y==3 and n==0)
    return self.ready, false
end
local f=build()
assert(f({get=get},9,3)==9)
assert(select('#',f({get=get,ready=0},9,3))==0)
assert(count==2)
""",
    )


@pytest.mark.parametrize(
    "expression",
    [
        'not a:test("x") and not a:test("y") and not a:test("z")',
        'not (a:test("x") or a:test("y")) and not a:test("z")',
        'not (a:test("x") or a:test("y") or a:test("z"))',
        'not a:test("x") and not a:test("y")',
        'not a:test("x") or not a:test("y") or not a:test("z")',
        'not (a:test("x") and a:test("y") and a:test("z"))',
    ],
)
def test_grouped_negations_preserve_short_circuit_order(jit, expression):
    source = "return function(a) if ok()then return " + expression + " else return true end end"
    driver = """
local visited={}
local function test(self,key)
    visited[#visited+1]=key
    return self[key], 'extra'
end
local probe=build()
function ok() return true end
for _,x in ipairs({false,1}) do
    for _,y in ipairs({false,'y'}) do
        for _,z in ipairs({false,0}) do
            local a={x=x,y=y,z=z,test=test}
            visited={}
            local expected=EXPRESSION
            local order=table.concat(visited)
            visited={}
            local v=probe(a)
            assert(v==expected and type(v)=='boolean')
            assert(table.concat(visited)==order)
        end
    end
end
""".replace("EXPRESSION", expression)
    check(jit, source, driver)


@pytest.mark.parametrize("release", ["luajit-2.0-2024-01-fr1", *NATIVE_JIT])
@pytest.mark.parametrize("value", ["fetch()", "(function() return fetch() end)()"])
def test_literal_prefix_followed_by_private_child_call(release, value):
    src = """local m={mode='x'}
local info={
    a={mode='y'},
    b={mode='z',items=EXPR},
    c={mode='q',items={1,2}}
}
m.info=info
return m""".replace("EXPR", value)
    check(
        Compiler("luajit", release, "strip"),
        src,
        """
local count=0
function fetch() count=count+1; return 42, 'other' end
local result=build()
assert(count==1 and result.info.b.items==42 and result.info.c.items[2]==2)
""",
    )


@pytest.mark.parametrize("size", [2, 4, 6, 9])
def test_parallel_literal_field_width(jit, size):
    fields = ",".join(f"t.k{i}" for i in range(size))
    values = ",".join(map(str, range(size)))
    source = f"return function(t) {fields}={values};sink(t);return t end"
    check(
        jit,
        source,
        """
local count=N
local proxy=setmetatable({}, {__newindex=function(t,k,v)
    count=count-1
    assert(k=="k"..count and v==count)
end})
function sink(t)assert(t==proxy and count==0)end
assert(build()(proxy)==proxy)
""".replace("N", str(size)),
    )


@pytest.mark.parametrize("family,version", [("puc", "5.1.5"), ("lnum", "lnum32")])
@pytest.mark.parametrize("debug", ["debug", "strip"])
def test_call_bound_above_a_branch_before_field_read(family, version, debug):
    check(
        Compiler(family, version, debug),
        """
return function(t,r)
    local saved=t:get('a')
    if saved=='yes' and r~='skip' then t.callback('key',r) end
end
""",
        """
local seen=0
local t={get=function() return 'yes' end,callback=function(k,v) assert(k=='key' and v==2); seen=seen+1 end}
local f=build()
f(t,'skip'); f(t,2); assert(seen==1)
""",
    )


@pytest.mark.parametrize(
    "family,version", [("puc", "5.1.5"), ("lnum", "lnum32"), *(("luajit", r) for r in NATIVE_JIT)]
)
@pytest.mark.parametrize("debug", ["debug", "strip"])
@pytest.mark.parametrize("saved", [False, True])
def test_method_iterator_reuses_private_fallback(family, version, debug, saved):
    prefix = "local result=t:get(r,'field') or ''; " if saved else ""
    receiver = "result" if saved else "(t:get(r,'field') or '')"
    source = (
        "return function(t,r) local out={}; "
        + prefix
        + " for word in "
        + receiver
        + ":gmatch('%w+') do out[#out+1]=word end;return out end"
    )
    check(
        Compiler(family, version, debug),
        source,
        """
local n=0
local t={get=function(self,x,k) n=n+1;assert(k=='field');return x,'ignored' end}
local read=build()
assert(#read(t,false)==0)
assert(table.concat(read(t,'a b'),',')=='a,b' and n==2)
""",
    )
