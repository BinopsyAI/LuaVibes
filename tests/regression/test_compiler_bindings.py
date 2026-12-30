"""Compiler evidence for local lifetimes, expression windows and conditional results."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, listing, reconstruct

PRODUCERS = [
    *(("target", release) for release, _ in RELEASES.values()),
    ("lnum", "lnum32"),
    ("lnum", "lnum64"),
    *(("luajit", name) for name in NATIVE_JIT),
]
COMPILERS = [
    Compiler(family, name, mode) for family, name in PRODUCERS for mode in ("debug", "strip")
]


@pytest.fixture(params=COMPILERS, ids=lambda c: c.name)
def compiler(request: pytest.FixtureRequest) -> Compiler:
    producer = request.param
    try:
        producer.provenance()
    except OSError:
        pytest.skip(f"Optional compiler unavailable for {producer.name}")
    return producer


def _exact(compiler: Compiler, text: str) -> str:
    original = compiler.compile(text)
    result = reconstruct(original)
    result.require_strict()
    assert result.source_map and result.source == reconstruct(original, source_map=False).source
    rebuilt = compiler.compile(result.source)
    report = compare_chunks(original, rebuilt)
    assert report.status == "exact", (text, result.source, report.details)
    return result.source


@pytest.mark.parametrize(
    "text",
    [
        "local function f(x) return x end; return {ready=f}",
        "local k=1; local function f(x) return k+x end; "
        "local function g(x) return x-k end; return {inc=f, dec=g}",
        "local function f(x) return x end; return {ready=f, later=function(y) return y end}",
        "return {ready=function(x) return x end}",
    ],
)
def test_returned_table_keeps_closure_allocation_order(compiler: Compiler, text: str) -> None:
    _exact(compiler, text)
    chunk = compiler.compile(text)
    result = reconstruct(chunk, strict=True)
    assert result.source_map
    rows = [r for r in result.source_map["lines"] if r["function"] == "main"]
    code = listing(chunk)["functions"][0]["instructions"]
    allocated = next(i["pc"] for i in code if i["name"] in ("NEWTABLE", "TNEW", "TDUP"))
    for op in code[: allocated - 1]:
        if op["name"] in ("CLOSURE", "FNEW"):
            assert any(row["pc"] == op["pc"] and row["end_pc"] < allocated for row in rows)


@pytest.mark.parametrize("prefix", ["", "local f,g,h,t=F,G,H,T;"])
def test_nested_argument_reuses_a_later_capture_slot(compiler: Compiler, prefix: str) -> None:
    _exact(
        compiler,
        prefix
        + """return function(a,b,c)
            local v=f(g(a, b or fallback, other, c))
            local r=setmetatable({key=v},t)
            local x=h(function() r:use() end)
            r.close=x
            return r
        end""",
    )


def test_open_callee_capture_is_read_before_lazy_arguments(compiler: Compiler) -> None:
    text = """
    local function first(v) return 10 + v end
    local function second(v) return 20 + v end
    local callee=first
    local function replace() callee=second; return 2 end
    local function pair(v) return v end
    return callee(pair(flag or replace())), callee(3)
    """
    result = reconstruct(compiler.compile(text), strict=True)
    for body in (text, result.source):
        harness = "local a,b=(function()\n" + body + "\nend)()\nassert(a==12 and b==23)"
        assert execute(runtime(compiler), harness.encode()) == (b"", b"")


@pytest.mark.parametrize(
    "body",
    [
        "for k,v in next,a do use(k,v) end",
        "for k,v in next,a,b do use(k,v) end",
        "for k,v in next,state(11) do use(k,v) end",
        "for k,v in next,(state(11)) do use(k,v) end",
        "for k,v in next,... do use(k,v) end",
        "for k,v in gen(),{step(1),step(2)},key(0) do mark(k,v) end",
        "for k,v in next,{x=f(),12,13} do use(k,v) end",
        "for k,v in pairs(a.t[b or c]) do use(k,v) end",
        "for i,v in ipairs(a) do b[i]=b[i] or {}; b[i][#b[i]+1]=v end",
        "local s=0; for k,t in ipairs(a) do local x,y=t[1],t[2]; x=x or y; s=s+x end; return s",
        "local x=f(b); return x and 0<=x and x<=65535 and b",
        'local x=a.x; local y=a.y; return (y.k=="foo" or (x and 0<#x.k)) and b',
        'local x=a.x; local y=a.y; return (y.k~="foo" and (x or 0<#x.k)) or b',
        "local t={}; t[a..(b.x or b.y)]=b; return t",
        'G[f(b.x).."!"]={}; G.reset={}',
        "local t={}; local x,y=1,2; t={bar=x,baz=y}; return t",
        "if a then target=mod.build({x=a.kind}) else other() end",
        "if a then target=mod.build({x=a.kind and b or c}) else other() end",
        "if a then target=mod.build({x=a.kind and f() or g()}) else other() end",
        "if a then local saved=mod.build({x=a.kind and f() or g()}); target=saved else other() end",
        "if a then local saved=mod.build({x=a.kind and f() or g()}); "
        "target=saved; show(saved) else other() end",
        "if false then value(1) end; return value(10)",
        "if nil then value(1) end; return value(10)",
        "local flag=false; if flag then value(1) end; return value(10)",
        "return {1,2,-0.0}",
        "return {x=-0.0,y=-0.0}",
        "local x=-0.0; return 1/x",
        "for i=1,4 do value(i) end; local t=a; local function f() return t end; "
        "local x,y=f(); return x,y",
        "for i=1,4 do value(i) end; local t=a; local function f(v) return t,v end; "
        "local x,y=f(2); return x,y",
        "local t={x=1,y=2}; local y=t[c] or c; local other={}; return y..b,other",
        "return ({x=1,y=2})[c] or c",
        'if a=="A" then G=(flag and "X" or "A").."suffix" else f() end',
        'local result; local p=f(); result=(not p.flag) and (p.kind=="ok"); return result',
        'local result; local p=f(); if p.flag or p.kind~="ok" then result=false '
        "else result=true end; return result",
        "local result; local p=f(); if not p.flag and not p.kind then result=true "
        "else result=false end; return result",
        'local p=f(); return (not p.flag) and (p.kind=="ok")',
        "local t=a; t[b+0]=(b==1 and 'x' or 'y'); t[b+1]=c; return t",
        "local x,y; x=nil; y=nil; use(x,y); return x,y",
        "local x; x=nil; use(x); return x",
        "a=nil; b=nil; return a,b",
        "a=nil; b=nil; c=nil; local d; return a,b,c,d",
        "local x=a; return x",
        "local x=1; return x",
        "local x=a.b or b; return x",
        "local x=a+1; return x",
        "local x=a==b; return x",
        "local x=a and f() or b; return x",
        "local x={a,b}; return x",
        "local x=...; return x",
        "return a and f() or b",
        "return (f())",
        "local x; x=a.k; if not x then x=42 end; return x",
        "local x; x=a.k or 42; return x",
        "local x=f().k; if x==0 then a=true else local y=g(); use(y) end; return a",
        "local x=f(); if x=='yes' then a.ok='yes' end; b=c:m(a); return a",
        "if f()=='yes' then a.ok='yes' end; b=c:m(a); return a",
        "local x=a:m(); if not x then a:n(); return nil,b end; return b,c",
        "while a do b=f(); if b==false then a=a-1; g() else break end end",
        "while true do a=f(); if a then if a==b then break end; g(a) else break end end",
        "while true do local n=f(); if not n then break end; local x=g(n); "
        "if x and x.m then a=x; break end end; return a",
        "local i=0; local w=weak(); while true do if i<3 then i=i+1; local x={}; "
        "w[i]=x; observe(w,i) else break end; observe(w,i) end; return i",
        "local w=weak(); if a then local x,y={},{}; w[1]=x; w[2]=y; "
        "observe(w,1); observe(w,2) end; local n,m=value(2),value(3); "
        "observe(w,1); observe(w,2); return n,m",
        "local w=weak(); local keep; do local t={}; w[1]=t; if a then keep=t end; "
        "observe(w) end; observe(w); return keep",
        "local t={}; local s={}; do local v={x=0}; v.foo=a; v.bar={}; t[b]=v end; "
        "s[#s+1]=t[b]; return s",
    ],
)
def test_compiler_slot_choices(compiler: Compiler, body: str) -> None:
    _exact(compiler, f"return function(a,b,c,...) {body} end")


@pytest.mark.parametrize(
    "compiler",
    [c for c in COMPILERS if c.family == "target" and c.version >= "5.4"],
    indirect=True,
    ids=lambda c: c.name,
)
def test_hidden_iterator_resource(compiler: Compiler) -> None:
    program = """
        return function(resource)
          local sum=0
          for k,v in next,{12},nil,resource(7) do sum=sum+k+v end
          return sum
        end
    """
    recovered = _exact(compiler, program)
    driver = """
        local function resource(n)
          return setmetatable({n=n},{__close=function(x) print("close",x.n) end})
        end
        local run=(function() %s end)()
        print(run(resource))
    """
    vm = runtime(compiler)
    expected = execute(vm, (driver % program).encode())
    assert expected[0] == b"close\t7\n13\n"
    assert execute(vm, (driver % recovered).encode()) == expected


@pytest.mark.parametrize(
    "body",
    [
        "if a then local x,y=f(); observe(x,y,x) end return f()",
        "if f(a) then local x=g(); observe(x,x) else local y=h(); observe(y,y) end return f()",
        "for k,x in pairs(a) do local u,v=f(x); g(k,u,v,u) end return a",
        "local t={}; if a then for k in a do t[#t+1]=k end end return t",
        "for k in a.stream do mark(k) end",
        "for k in a,nil do mark(k) end",
        "local x,y; x=f(a); y=g(x); return x,y",
        "local x,y=nil,0; print(y); return x,y",
        "local x,y=1,2; x,y=f(x,y); return x,y",
        "local x=0; x=f(); return x",
        "local x=a; x=use(b) or 4; mark(x); return x",
        "local x,y,z=a,b,c; x,y,z=z,x,y; return x,y,z",
        "local x,y,z; y,z=(g(c,z)); return x,y,z",
        "local x,y,z; x,y,z=g(c,z),z; return z,x,y",
        "local u,v,w,x; u,v,w,x=v,f(v); return w,x",
        "local t={}; a,t.name,t[2]=f(); return a,t",
        "local x,y; _,_,x,y=f(); return x,y",
        "local x,y=f({tag=a,flag=b==c}); return x,y",
        "a,b,a,c=f(); return a,b,c",
        "a,b,c=(f()); return a,b,c",
        "local first,last=f(); a.second=last; a.first=first; use(a)",
        "local x,y,z=a,b,c; local q,r=x,y; z=g(a,b); y=r; x=q; return x,y,z",
        "do local q,r=a,b; c=g(a,b); b=r; a=q; return a,b,c end",
        "local x,y,z; do local n,p,q=f(a,b); y=q; z=g(p,n) end; return g(z,y),x,y,z",
        "a,b,c=f(a,b); return a,c,b",
        "a,b,c=...; return a,b,c",
        "local u,v,w; if a then f() end; return g(a)",
        "local n1,n2,n3,n4,n5,n6,n7,n8,n9,n10,n11; f(); return n11,n2,n10,n1",
        "local i=0; repeat local x=f(i); mark(x,x); i=x until x>3; return i",
        "local x=f(); observe(x,x); x=g(); observe(x,x); return x",
        "local x=f(); observe(x,x); x=g(x); return x",
        "do local x=f(); mark(x,x) end return g()",
        "do local x=f(); mark(x,x) end do local y=g(); mark(y,y) end",
        "do local x,y=f(); mark(x,y,x) end; local p,q,r=g(); mark(p,q,r); return p,q,r",
        "local x=a.b or {}; b=#x; return a.c,b",
        "local x=a<b; return x and 1 or 0",
        "a=b<c; a=a and 1 or 0; return a",
        "a=f(a); if a<=b then return false end; return true",
        "a=f(a); b=a; return b",
        "a = tonumber(a) or 0; return a*1000",
        "return parent(child(a==b and 20 or 30))",
        "return f(a), a==b and 3 or 4",
        "return f() + (a and 6 or 8)",
        'return "prefix"..(a==b and "yes" or "no")',
        "return child({tag=a, ok=b==c})",
        "return consume(a:m(b==c))",
        "return a:m({a or b,g()})",
        "return {foo=child({tag=a,ok=b==c})}",
        "return wrap({first=f(a),run({key=a,a or b}),g(c)})",
        "return f({a or b,g()})",
        "return f({a,b or c})",
        "return f({3,b or c})",
        "return f({x=a,a,b or c})",
        'return {["prefix"..(a or "no")]=true}',
        "return {[0]=a,[21]=b,[22]=c}",
        "return {[a]=f(),[b]=g(),[c]=h()}",
        'return {[a.."1"]=f(),[b.."2"]=g(),[c.."3"]=h()}',
        "return {[keys.a]=id(a),[keys.b]=id(b)}",
        'return {[key1]="x",[key2]={a,b}}',
        "a[b.x]=a[b.x] or {}; use(a); return a",
        "a.list={type=b,f=child(a or c),key=nil,more=nil}; return a",
        "local t={handler={call=function() return a end}}; return function() return t end",
        "local t; t=f(); t.key=true",
        "if store[b:f()] then return store[b:f()] end",
        "if x==b.name then return true end",
        "if foo.bar(a)>0 then return a end",
        "if 0>=foo.bar(a) then return a end",
        "if #read(a)>=b.k then return a end",
        "if f(a)>g(b) then observe(a) end",
        "if not a or not a.x or not a.y then return 7 end",
        "if not (a.x and a.y) or not (a.z and a.v) then return 7 end",
        "if not a.x and not a.y and not a.z then return 7 end",
        "if not (a.x or a.y or a.z) then return 7 end",
        'return {tag="entry", visible=a==b, data=a or b}',
        "return a==1 or not b.c",
        "return a==1 and b.c",
        "return a==b or false",
        "return a==b and true",
        'if (#a<=8)==false then return false,"one".."two" end; return true',
        "return not (a and b)",
        "return not (a or b)",
        "local v=a<b and c; mark(v); return v",
        "f(); return",
    ],
)
def test_register_windows(compiler: Compiler, body: str) -> None:
    _exact(compiler, f"return function(a,b,c,...) {body} end")


@pytest.mark.parametrize(
    "pair",
    [
        ("local v=f(a); return v*10", "return f(a)*10"),
        ("local v=f(a); return not v", "return not f(a)"),
        ("local v=f(a); return v:m()", "return f(a):m()"),
        ("local v=f(a); if v then return 7 end", "if f(a) then return 7 end"),
        ("local v=lookup(a); result=v; use(result)", "result=lookup(a); use(result)"),
    ],
)
def test_explicit_binding_and_inline_expression(compiler: Compiler, pair: tuple[str, str]) -> None:
    bound, direct = (_exact(compiler, f"return function(a,b,c,...) {body} end") for body in pair)
    assert "local " in bound and "local " not in direct


def test_table_allocation_precedes_its_fields(compiler: Compiler) -> None:
    separate = _exact(compiler, "return function(a) local t={}; t.name=f(a); return t end")
    literal = _exact(compiler, "return function(a) return {name=f(a)} end")
    assert ".name =" in separate and "{name =" in literal


def test_upvalue_store_releases_the_fallback_slot(compiler: Compiler) -> None:
    _exact(
        compiler,
        "local n=0; return function(a,b) n=n+1; local x=(b or 0)+1; if x<=3 then return x end end",
    )


@pytest.mark.parametrize(
    "compiler",
    [c for c in COMPILERS if c.version == "5.1" and c.mode == "strip"],
    indirect=True,
    ids=lambda c: c.name,
)
def test_inferred_name_reuses_the_implicit_nil_slot(compiler: Compiler) -> None:
    chunk = compiler.compile(
        "return function(x) local value; if x==nil then return nil end; "
        "value=x.size; mark(value); return value end"
    )
    named = reconstruct(chunk, infer_names=True)
    assert [hint.name for hint in named.inferred_names] == ["size"]
    assert named.source.count("local size") == 1
    assert compare_chunks(chunk, compiler.compile(named.source)).status == "exact"


def test_returned_boolean_keeps_the_entire_native_range(compiler: Compiler) -> None:
    raw = compiler.compile("return function(a,b) return a==1 or not b.c end")
    result = reconstruct(raw)
    assert result.source_map
    rows = [r for r in result.source_map["lines"] if r["function"] == "main.0"]
    code = listing(raw)["functions"][1]["instructions"]
    writes = [r["pc"] for r in code if r["name"] in ("LOADBOOL", "KPRI", "LFALSESKIP", "LOADTRUE")]
    assert len(writes) == 2
    assert any(r["pc"] and r["start_pc"] <= writes[0] < writes[1] <= r["end_pc"] for r in rows)


@pytest.mark.parametrize(
    "body",
    [
        "if a==1 then elseif a==2 then end; b()",
        "if a and b then else end; return a",
        "if a then return b else end; return c",
        "if a then if b then return false else end else mark() end return c",
        "if (a or b) and (c or test()) then else mark() end",
        "if (a or b) and (c or test()) then yes() else mark() end",
        'if f(a) and b~=nil then if c~=nil and c~="" and c=="ok" then else mark() end end done()',
        "local x; if a==b then x=true else x=false end; return x",
        "local x=false; if a==b then x=false else x=true end; return x",
        'for k,v in pairs(a) do if v==1 and k=="x" then else observe(v) end end',
        "while true do mark(a); if a>3 then break end end return false",
        "while a do x(); if b then break end end",
        "while a do if b then if a==c then mark() end break end step() end",
        "while a do if b or c then break end; work() end",
        "while a do step(); if b or c then break end; work() end",
        "for k,v in pairs(a) do if not v or v==b then break end; mark(v) end",
        "for k,v in pairs(a) do if c then if b then mark(v) end break end end",
        "local i=0; repeat i=i+1; mark(i) until i>=3 or (a and (b or c)); return i",
    ],
)
def test_control_flow_evidence(compiler: Compiler, body: str) -> None:
    _exact(compiler, f"return function(a,b,c,...) {body} end")


@pytest.mark.parametrize(
    "body",
    [
        "a=b and c or a; return a",
        "a=b and f(c) or a; return a",
        "a=b and {c} or a; return a",
        "a=(b or c) and a; return a",
        "a=b or (c and a); return a",
        "a=(b or f()) and f(c) or a; return a",
        "local x=a; x=b and f(c) or x; return x",
        "local x=f(a) or 1; use(a); return a",
        "a=(b==c) and a; return a",
        "a=(b==c) or a; return a",
        "local x=a or b; x=x or c; return x",
        "local x=a and b; x=x and c; return x",
        'local x=type(a)=="table" and a[1] or a; x=x or 1; return x',
        "if not f(a or b,c) then action() end",
        "if not f(a or b,c) and other() then action() end",
        "if not a:m(b or c,c) then mark() end",
        "if not f(c,a or b,g()) then mark() end",
        "return nil,nil",
        "return true,nil,nil",
        "return 1,nil,nil,a",
        "return a,nil,nil,f(b,c)",
        "local t=a; local function swap() t=c; return 1 end; return t[swap()]",
        "local x; use(function(n) x=n end); if x==global then return false,b end; return x",
        'local x="p"..a..":"..b; return function() return x,a,b end',
        'local x=a==1 and "yes" or "no"; x=x=="yes" and true or false; mark(x); return x',
        "local t={}; for i=1,b do t[i]=0 end; local u={}; keep(function() return u end); return t",
        "local t; t={key=f(a or b),next=c}; g(); return t",
    ],
)
def test_conditional_operands_and_results(compiler: Compiler, body: str) -> None:
    _exact(compiler, f"return function(a,b,c,...) {body} end")


@pytest.mark.parametrize(
    "body",
    [
        "local t={}; t.key=f(); return t",
        "local t={}; local x=f(); t.key=x; return t",
        "local t={id=1}; local cb=function(x) return x end; t.slot=cb; return t",
        "local t={id=1}; local cb=function() return 4 end; t.slot=cb; use(t); return t",
        "local t={}; t.slot=function(x) return x end; return t",
        "local t={}; local function h(v) t=v end; keep(h); t.value=f(); t.key=t.x; return true,t",
        'local saved=obj; local value="new"; saved.slot=value',
        "local saved=obj; local value=step(); saved.slot=value",
        "local t={1}; target=t",
        "local a=function() end; target=a",
        "target={a=f(),1,b=g(),2}",
        "target={a=f(),[1]=1}",
        "target={1,a=f()}",
        "obj.slot, target = 31,32",
        'obj.slot, target = step("slot",31),step("target",32)',
        "obj.slot, other.key = f(),g()",
        "obj.slot, obj = f(a),obj.nested",
        "obj.nested.slot,target={tag=1},function(x) return x+1 end",
    ],
)
def test_constant_pool_order(compiler: Compiler, body: str) -> None:
    _exact(compiler, f"return function(a,b,c,...) {body} end")


@pytest.mark.parametrize(
    "body",
    [
        "local f; do local x=3; f=function() return x end; x=x+1 end; return f",
        "local f; do local x=3; f=function() return x end; if a then x=x+1 end end; return f",
        "local f; do local x=3; f=function() return x end; while a() do x=x+1 end end; return f",
        "local f; if a then local x=1; f=function() return x end; "
        "while b() do x=x+1 end end; return f",
        "local f,g; do local x=1; f=function(n) x=x+n; return x end; "
        "for i=1,3 do x=x+i; if a then f(i) end end; g=function() return x end end; return f,g",
        "local f,g; do local x=1; f=function(n) x=x+n; return x end; "
        "for i,v in ipairs({2,3}) do x=x+i+v; if a then break end end; "
        "g=function() return x end end; return f,g",
        "local f,g; do local x,y=1,2; f=function() return y end end; local x=0; "
        "do local y=3; g=function() return y end end; return f,g",
        "if a() then local x,y=false,false; b(function() return x,y end); return x "
        "else local x,y=false,false; c(function() return x,y end); return x end",
        "local t=a; t.u,t.v=b.u,b.v; local x=t.c.k; return function() return x end",
        "if not ok(a) then log('no') end; local t={}; "
        "local function f(k) if k then return f(false) end; return t end; f(a); return t",
        "local x=check(1) and 'a' or check(2) and 'b' or 'c'; return function() return x end",
        "local s=''; use(function(a) s=a end); return s=='' and 'def' or s",
        "local w=weak(); do local s={}; w[1]=s; w:probe() end; w:probe(); return 1",
        "a.t.name={}; a.more.other:use('val')",
        "g.k={}; h:go(3)",
        "local t={{x=f(a)},{x=b and g() or h()},{y=foo(a)},{z=b}}; "
        "local y=f(); return function() return y,t end",
        "local t={arr={{x=f(a)},{x=b and g() or h()},{y=foo(a)},{z=b}},extra=f()}; "
        "local y=f(); return function() return y,t end",
        "return {[a]=f(), p={{x=b and 1 or f()}, f()}}",
        "local t={p=nil}; t[a]=f(); t.p={{x=b and 1 or f()},f()}; return t",
        "local w=weak(); do local s={}; w[1]=s; observe(w) end; observe(w); "
        "do local t={}; w[2]=t; observe(w) end; observe(w); return 1",
        "local w=weak(); local f; do local s={}; w[1]=s; local x=value(1); "
        "f=function() return x end end; do local s={}; w[2]=s; seen(w) end; seen(w); return f",
        "local w=weak(); local f,g; do local s={}; w[1]=s; local x=value(1); "
        "f=function() return x end; do local t={}; w[2]=t; local y=value(2); "
        "g=function() return y,x end end; seen(w) end; seen(w); return f,g",
    ],
)
def test_closed_bindings(compiler: Compiler, body: str) -> None:
    _exact(compiler, f"return function(a,b,c,...) {body} end")


def test_capture_order_of_store_and_saved_value(compiler: Compiler) -> None:
    _exact(compiler, "local x,y=...; return function() x=y.read() end")
    _exact(compiler, "local x,y=...; return function() local t=y.read(); x=t end")


@pytest.mark.parametrize(
    "compiler",
    [c for c in COMPILERS if c.family == "target" and c.version >= "5.4"],
    indirect=True,
    ids=lambda c: c.name,
)
def test_captured_attributes(compiler: Compiler) -> None:
    for body in (
        "local x <const>,y <const> = f(); return function() return x,y end",
        "local x <const> = function() return a end; return function() return x end",
        "local x <const> = f(); return function() return function() return x end end",
        "local x <close> = f(); return function() return x.val end",
        "local f; do local x <close> = r(1); local y <close> = r(2); "
        "f=function() return x.val,y.val end end; return f",
        "local f; do local x <close>, y <const> = pair(1,2); "
        "f=function() return x.n,y end end; return f",
        "local f; do local x <const>, y <close> = pair(1,2); "
        "f=function() return x,y.n end end; return f",
        "local x <close>, y <const> = (pair(1,2)); return function() return x.n,y end",
        "local f; local n=0; repeat n=n+1; local x <close> = resource(n); "
        "f=function() return x.n end until tick(f()); return f",
        "local n=0; repeat n=n+1; local x <close> = resource(n); "
        "if stop(n) then break end until tick(x); return n",
    ):
        source = _exact(compiler, f"return function(a) {body} end")
        for attribute in ("<const>", "<close>"):
            assert source.count(attribute) == body.count(attribute)
    # A descriptor cannot justify a const annotation if an inner
    # SETUPVAL (including one two levels down) assigns to the binding.
    for body in ("x=2", "return function() x=2 end"):
        raw = compiler.compile(f"local x=f(); return function() {body} end")
        for _, p in raw.main.walk():
            for uv in p.upvalues:
                uv.kind = 1
        result = reconstruct(raw)
        assert "<const>" not in result.source
        compiler.compile(result.source)


@pytest.mark.parametrize(
    "compiler",
    [c for c in COMPILERS if c.family == "target" and c.version >= "5.4"],
    indirect=True,
    ids=lambda c: c.name,
)
def test_repeat_condition_precedes_resource_close(compiler: Compiler) -> None:
    program = (
        "return function(resource, test) local i=0; repeat i=i+1; "
        "local x <close> = resource(i); do local y <close> = resource(i+10) end "
        "until test(x); return i end"
    )
    rebuilt = _exact(compiler, program)
    assert "repeat" in rebuilt and "until " in rebuilt
    chunk = compiler.compile(program)
    result = reconstruct(chunk)
    assert result.source_map
    row = next(x for x in result.source_map["lines"] if x["kind"] == "until")
    code = listing(chunk)["functions"][1]["instructions"]
    span = code[row["start_pc"] - 1 : row["end_pc"]]
    assert sum(op["name"] == "CLOSE" for op in span) == 2
    assert code[row["pc"] - 1]["name"] == "TEST"
    driver = """
        local function resource(n)
          return setmetatable({n=n}, {__close=function(x) print("close",x.n) end})
        end
        local function test(x) print("test",x.n); return x.n==2 end
        local run=(function() %s end)()
        print(run(resource,test))
    """
    vm = runtime(compiler)
    expected = execute(vm, (driver % program).encode())
    assert execute(vm, (driver % rebuilt).encode()) == expected


@pytest.mark.parametrize(
    "compiler",
    [c for c in COMPILERS if c.family == "target" and c.version >= "5.4"],
    indirect=True,
    ids=lambda c: c.name,
)
def test_closed_callbacks_keep_their_own_iteration(compiler: Compiler) -> None:
    program = """
        local function pair(n)
          return setmetatable({n=n}, {__close=function(x)
            print("close",x.n)
            x.n=x.n+10
          end}), "extra"
        end
        local function tick(n) print("test",n); return n>=3 end
        local fs={}
        local i=0
        repeat
          i=i+1
          local a <close> = pair(i)
          fs[i]=function() return a.n end
        until tick(fs[i]())
        local x <close>, y <const> = (pair(9))
        local function read() return x.n,y end
        print(fs[1](),fs[2](),fs[3](),read())
    """
    source = _exact(compiler, program)
    vm = runtime(compiler)
    assert execute(vm, source.encode()) == execute(vm, program.encode())


@pytest.mark.parametrize(
    "compiler", [c for c in COMPILERS if c.family != "luajit"], indirect=True, ids=lambda c: c.name
)
def test_ordered_nested_records(compiler: Compiler) -> None:
    _exact(compiler, "return function(a,b) local t={foo={[1]={val=f(a or b)}}}; return t end")
    for count in (3, 15, 16, 17, 31, 32, 33):
        entries = ["x=f()", "x=g()", *(f"v{i}=h()" for i in range(2, count))]
        text = "return function() return {" + ",".join(entries) + "} end"
        source = _exact(compiler, text)
        assert source.index("x = f()") < source.index("x = g()")
    separate = _exact(compiler, "return function() local t={x=1,y=2,z=3}; t.x=4; return t end")
    assert ".x = 4" in separate


@pytest.mark.parametrize(
    "compiler", [c for c in COMPILERS if c.version == "5.1"], indirect=True, ids=lambda c: c.name
)
def test_jump_over_generic_loop(compiler: Compiler) -> None:
    _exact(
        compiler,
        "return function(a,b,c,...) for k,v in pairs(a) do local t={} end "
        "local x={}; return function() return x end end",
    )
    _exact(
        compiler,
        "return function(a,b,c) local t; local y=f(); local x=g(); "
        "if x==1 then t=2 elseif y==3 then t=4 else t=5 end; return {k=t} end",
    )


@pytest.mark.parametrize(
    "compiler", [c for c in COMPILERS if c.version == "5.5"], indirect=True, ids=lambda c: c.name
)
def test_break_includes_the_iterator_close(compiler: Compiler) -> None:
    raw = compiler.compile(
        "return function(a,b) for k,v in pairs(a) do "
        "if not v or v==b then break end; mark(v) end end"
    )
    result = reconstruct(raw)
    assert result.source_map
    code = listing(raw)["functions"][1]["instructions"]
    marker = next(row for row in result.source_map["lines"] if row["kind"] == "break")
    assert marker["start_pc"] + 1 == marker["pc"] == marker["end_pc"]
    assert code[marker["start_pc"] - 1]["name"] == "CLOSE"
    assert code[marker["pc"] - 1]["name"] == "JMP"


def test_empty_branches_belong_to_native_jumps(compiler: Compiler) -> None:
    text = "return function(a,b,c,...) if a then else b() end; if a then c() else end return b end"
    raw = compiler.compile(text)
    result = reconstruct(raw)
    assert _exact(compiler, text).count("-- Empty branch") == 2
    assert result.source_map
    rows = [row for row in result.source_map["lines"] if row["kind"] == "empty"]
    assert len(rows) == 2
    code = listing(raw)["functions"][1]["instructions"]
    for row in rows:
        assert row["pc"] == row["start_pc"] == row["end_pc"]
        assert code[row["pc"] - 1]["name"] == "JMP"


@pytest.mark.parametrize(
    "compiler", [c for c in COMPILERS if c.family == "luajit"], indirect=True, ids=lambda c: c.name
)
def test_close_transfer_is_not_a_plain_skip(compiler: Compiler) -> None:
    raw = compiler.compile(
        "return function(a,b,c) if a then if b then local x=10; "
        "keep(function() return x end) else end else mark() end; return c end"
    )
    result = reconstruct(raw)
    result.require_strict()
    assert result.source_map
    code = listing(raw)["functions"][1]["instructions"]
    assert any(op["name"] == "UCLO" for op in code)
    for row in result.source_map["lines"]:
        if row["kind"] == "empty":
            assert code[row["pc"] - 1]["name"] == "JMP"


@pytest.mark.parametrize(
    "compiler", [c for c in COMPILERS if c.family == "luajit"], indirect=True, ids=lambda c: c.name
)
@pytest.mark.parametrize(
    "body",
    [
        "repeat until true",
        "repeat print(a) until true",
        "repeat local x=f(); mark(x,x); a=x until true; print(a)",
        "repeat a=b(); if f(a)==false then break end; a=g(); k(a) until true; done()",
    ],
)
def test_jit_constant_repeat(compiler: Compiler, body: str) -> None:
    program = f"return function(a,b,c,...) {body} end"
    assert "until true" in _exact(compiler, program)
    chunk = compiler.compile(program)
    result = reconstruct(chunk)
    assert result.source_map
    code = listing(chunk)["functions"][1]["instructions"]
    marker = next(row["pc"] for row in code if row["name"] == "LOOP")
    lines = [row for row in result.source_map["lines"] if row["function"] == "main.0"]
    assert any(row["kind"] == "repeat" and row["pc"] == marker for row in lines)
    assert all(row["pc"] is None for row in lines if row["kind"] == "until")


@pytest.mark.parametrize(
    "compiler", [c for c in COMPILERS if c.family == "luajit"], indirect=True, ids=lambda c: c.name
)
def test_jit_retains_materialized_negations(compiler: Compiler) -> None:
    _exact(compiler, "return function(x) if not not x.a then return 7 end end")
    _exact(compiler, "return function(x) if not not not x.a then return 7 end end")
    _exact(compiler, "local a; return function() a={}; if a then return 7 end return 9 end")


@pytest.mark.parametrize(
    "compiler",
    [c for c in COMPILERS if c.family == "target" and c.version >= "5.2"],
    indirect=True,
    ids=lambda c: c.name,
)
@pytest.mark.parametrize(
    "body",
    [
        "local k={}; k[1]=f()<g(); return k[1]",
        "local k={}; k[1]=f() or g(); return k[1]",
        "local k=f()<g() and m() or h(); local alias=k; return alias",
        "return take(nil==n())",
        "return take(nil~=n())",
        "return take(n()==nil)",
        "return up[a+1]",
        'return up[b or "default"]',
    ],
)
def test_later_register_layouts(compiler: Compiler, body: str) -> None:
    _exact(compiler, f"local up=...; return function(a,b,c,...) {body} end")


@pytest.mark.parametrize(
    "compiler", [c for c in COMPILERS if c.family == "target"], indirect=True, ids=lambda c: c.name
)
@pytest.mark.parametrize("size", [15, 16, 49, 50, 51, 255, 256, 257])
def test_sparse_mixed_batches(compiler: Compiler, size: int) -> None:
    items = ["nil" if i % 5 == 2 else str(i) for i in range(1, size + 1)]
    items.insert(size // 2, "[key()]=note('record')")
    items.append("tail()")
    body = "return {" + ", ".join(items) + "}"
    program = f"return function(a,b,c,...) {body} end"
    source = _exact(compiler, program)
    assert "append_values" not in source
    # A sparse array can have multiple valid Lua length borders. Match
    # this compiler's choice by retaining allocation and SETLIST batches.
    driver = """
        function key() print("key"); return 1 end
        function note(x) print(x); return x end
        function tail() print("tail"); return nil,4,nil end
        local chunk = function() %s end
        local t=chunk()()
        print(#t,t[1])
        for i=1,%d do print(i,t[i]) end
    """
    vm = runtime(compiler)
    expected = execute(vm, (driver % (program, size + 3)).encode())
    assert execute(vm, (driver % (source, size + 3)).encode()) == expected


@pytest.mark.parametrize(
    "compiler",
    [c for c in COMPILERS if c.family == "target" and c.version == "5.5"],
    indirect=True,
    ids=lambda c: c.name,
)
@pytest.mark.parametrize(
    "slot,width", [(4, 50), (5, 49), (24, 46), (94, 32), (95, 10), (174, 10), (175, 1)]
)
def test_adaptive_list_width(compiler: Compiler, slot: int, width: int) -> None:
    params = ", ".join(f"p{i}" for i in range(slot))
    entries = ["nil" if i % 5 == 2 else str(i) for i in range(1, 2 * width + 1)]
    entries.insert(width, "[key()]=record()")
    entries.append("tail()")
    text = f"return function({params}) return {{{', '.join(entries)}}} end"
    code = listing(compiler.compile(text))["functions"][1]["instructions"]
    batches = [row["b"] for row in code if row["name"] == "SETLIST"]
    assert batches == [width, width, 0]
    _exact(compiler, text)


@pytest.mark.parametrize(
    "compiler", [c for c in COMPILERS if c.family == "target"], indirect=True, ids=lambda c: c.name
)
def test_conditional_fields_between_list_batches(compiler: Compiler) -> None:
    items = [str(i) for i in range(1, 101)]
    items[50:50] = ["[key(50)]=b and c", "[51]=g()", "x=f()", "x=h()"]
    items.append("tail()")
    _exact(compiler, f"return function(a,b,c,...) return {{{', '.join(items)}}} end")


@pytest.mark.parametrize(
    "source",
    [
        """
        local old={key="old"}
        local function change() old={key="new"}; print("key read"); return "key" end
        local function get() return old[change()] end
        print(get(), old.key)
        """,
        """
        local function f(a,b)
          local function value() print("called"); return b,4,nil end
          print(a<1 and value())
          print(a<1 or value())
          return not (a<1 and b)
        end
        print(f(0,nil)); print(f(1,false)); print(f(0,0)); print(f(0/0,"yes"))
        """,
        """
        local held
        for i=1,4 do
          if i==1 then held=3 end
          if i>1 then local x=held+i; print(x,x); held=x end
        end
        print(held)
        """,
        """
        local out={}
        for i=1,3 do
          if i>1 then local x=i+2; out[i]=function() return x end
          else local y=i+3; out[i]=function() return y end end
        end
        print(out[1](),out[2](),out[3]())
        """,
        """
        local old={}; local function observe() print(old.tag); return "after" end
        old.tag="before"; old={}; old.tag=observe()
        print(old.tag)
        """,
        """
        local keys=setmetatable({}, {__index=function(_,k) print("key",k); return "same" end})
        local function step(k) print("value",k); return k,8 end
        local t={[keys.a]=step("a"), [keys.b]=step(nil), [keys.c]=step("c")}
        print(t.same)
        """,
        """
        local t={label="first"}
        function t:m(x) print(self.label,x); return 3,nil,4 end
        local function change() t={label="later"}; return true end
        print(t:m(false or change()))
        print(t.label)
        """,
        """
        local function value(tag,...) print(tag,select("#",...)); return ... end
        local a,b,c=false,2,3
        local t={first=value("head",a),value("mid",{key=a,a or b}),value("tail",c,nil,7)}
        print(t.first,t[1].key,t[1][1],t[2],t[3],t[4])
        """,
        """
        local function swap(a,b) print(a,b); return b,nil,a end
        local a,b,c=1,2,3
        local function read() return a,b,c end
        c,b,a=swap(a,b)
        print(read())
        a,b,c=swap(c,a)
        print(read())
        """,
        """
        local i=0
        repeat local seen=i+1; print(i,seen); i=seen until seen>2
        repeat i=i-1; if i==2 then break end; print("unreached") until true
        print(i)
        """,
        """
        local mt={__lt=function(x,y) print(x.v,y.v); return x.v<y.v end}
        local function box(x) return setmetatable({v=x},mt) end
        local function id(x) print("arg"); return x end
        print(box(1)>box(2),box(2)>box(1))
        print(id(0/0)>0,id(0/0)<=0,not (id(0/0)>=0))
        """,
        """
        local key="a"
        local function change() print(key); key="b"; return 9 end
        local function build() return {[key]=change(), [key]=change()} end
        local t=build()
        print(t.a,t.b)
        """,
        """
        local n=0
        local x=setmetatable({}, {__index=function(_,k)
          n=n+1; print(k,n); return n%2==1
        end})
        if not x.a or not x.b or not x.c then print("first") end
        if not (x.d and x.e) or not (x.f and x.g) then print("second") end
        if not not x.h then print("last") end
        """,
        """
        local function left() print("left"); return 4 end
        local function right() print("right"); return 2 end
        if left()>right() then print("greater") end
        if right()>=left() then print("unreached") end
        """,
        """
        local n=0
        local keys=setmetatable({}, {__index=function(_,k)
          n=n+1; print(k,n); return n
        end})
        local t={[2]="ok"}
        t[keys.name]=t[keys.name] or {}
        print(t[1],t[2],n)
        """,
        """
        local old={}; local current=old
        local function change() current={}; return 7 end
        local function write()
          current["fixed-key"]=change()
          current.next=42
          return current
        end
        local t=write()
        print(old["fixed-key"],old.next,t["fixed-key"],t.next)
        """,
        """
        local old={}; local current=old; local next_value
        local function change() current={}; return "name" end
        local function write()
          next_value={}
          current["saved-"..change()]=next_value
          current.result=9
          return current
        end
        local t=write()
        print(old["saved-name"]==next_value,old.result,t["saved-name"]==next_value,t.result)
        """,
        """
        local function walk(next_item)
          for item in next_item do print(item) end
        end
        walk(function(state,last)
          print(state,last)
          if last==nil then return 1 end
          if last==1 then return 2 end
        end)
        """,
        """
        local function compare(a,b)
          local first=a==b or false
          local second=a<b and true
          if (a<=b)==false then print("larger") end
          print(first,second)
        end
        compare(1,2); compare(2,1); compare(3,3); compare(0/0,3)
        """,
        """
        local function outputs() print("call"); return 11,nil,22,33 end
        local x,y,z=1,2,3
        x,y,x,z=outputs()
        print(x,y,z)
        x,y,z=z,x,y
        print(x,y,z)
        x,y,z=(outputs())
        print(x,y,z)
        x,y,z=outputs(),x
        print(x,y,z)
        """,
        """
        local t=setmetatable({}, {__newindex=function(_,k,v) print(k,v) end})
        local function results() print("called"); return 1,nil,3,4 end
        local value
        t.first,value,t[3],t.first=results()
        print(value)
        """,
        """
        local u=8
        local function change() u=100; return 7 end
        local function sum() return u+change(),u end
        print(sum())
        local x,y=5,7
        local function mutate() x=10; y=20; return x+y end
        local q,r=x,y
        local z=mutate()
        y=r; x=q
        print(x,y,z)
        """,
        """
        local key="early"
        local t={}
        local function results() key="late"; return 5,"last" end
        t[key],key=results()
        print(t.early,t.late,key)
        """,
        """
        local function seen(i,x) print(i,x); return x end
        local function test(a,b,c)
          if (seen(1,a) or seen(2,b)) and (seen(3,c) or seen(4,a)) then
          else print("miss") end
          local result
          if seen(5,a) then result=false else result=true end
          local n=0
          repeat n=n+1 until n==2 or (seen(6,a) and (seen(7,b) or seen(8,c)))
          while true do n=n+1; if seen(9,n>3) then break end end
          print(result,n)
        end
        test(false,nil,0); test(true,false,""); test(nil,true,false)
        """,
        """
        local function test(a,b,c)
          local function update() a="updated"; print("call"); return c,1,nil end
          a=b and update() or a
          print(a)
          a=(b==c) and a
          print(a)
          a=(b==nil) or a
          print(a)
        end
        test(0,nil,true); test(1,true,false); test(2,true,nil); test(3,0,"")
        """,
        """
        local a={x="old"}
        local function change() a={x="new"}; print("key"); return "x" end
        local saved=a
        print(a[change()],saved.x,a.x)
        local x=1
        local function update() x=x+1; return x end
        local y=x
        print(x+update(),y+update(),x==update(),x)
        """,
        """
        local t={}
        function t:observe(a,...) print(self==t,a,select("#",...),...); return false end
        local function change() t.observe=nil; print("changed"); return 3 end
        local function tail() print("tail"); return nil,2,nil end
        if not t:observe(false or change(),tail()) then print("done") end
        local function pack(...) return 1,nil,nil,... end
        print(select("#",pack(tail())),pack(tail()))
        """,
        """
        local n=0
        local function value() n=n+1; print(n); return n end
        local t={field={key=value()},field={key=value()},last=value()}
        print(n,t.field.key,t.last)
        """,
        """
        local function traced(tag)
          return setmetatable({}, {__newindex=function(_,k,v) print(tag,k,v) end})
        end
        obj,other=traced("object"),traced("other")
        local function swap()
          print("swap")
          obj,other=traced("new"),traced("next")
          return 11,12
        end
        local function pair() print("pair"); return 21,22 end
        obj.slot,other.key=swap(),pair()
        obj.slot,obj=pair(),other
        obj.after=33
        """,
        """
        local t={}; local old=t
        local function replace() t={}; return "new" end
        t.value=replace()
        print(old.value,t.value)
        local saved=t
        local value=replace()
        saved.other=value
        print(t.other,saved.other)
        """,
        """
        local f,g
        do
          local a,b=1,2
          f=function() return b end
          b=b+3
        end
        local a=0
        do
          local b=7
          g=function() return b end
        end
        print(f(),g(),a)
        """,
        """
        local function counters(flag)
          local f,g
          do
            local x=1
            f=function(n) x=x+n; return x end
            if flag then x=x+3 end
            while x<8 do print(f(1)); x=x+1 end
          end
          do
            local y=2
            g=function() return y end
            if not flag then y=f(4) end
          end
          print(f(5),g())
        end
        counters(true)
        counters(false)
        """,
        """
        local function state(n) print("state",n); return {n},nil end
        local function run()
          local next=next
          local function read(n)
            for k,v in next,state(n) do print(k,v) end
          end
          for k,v in next,(state(3)) do print(k,v) end
          return read
        end
        run()(4)
        """,
        """
        local old={}
        G=old
        local function replace(k)
          G={}
          print("switched",k)
          return 44
        end
        for k in ipairs({1}) do G[k]=replace(k); print(k) end
        print(old[1],G[1])
        """,
        """
        local function make() return setmetatable({}, {__mode="v"}) end
        local function observe(w,k)
          collectgarbage()
          print(k,w[k]~=nil)
        end
        local function sample(flag)
          local w=make()
          local keep
          do
            local x={}
            w[1]=x
            if flag then keep=x end
            observe(w,1)
          end
          observe(w,1)
          print(type(keep))
        end
        sample(true)
        sample(false)
        """,
        """
        local function observe(w,k) collectgarbage(); print(k,w[k]~=nil) end
        local function trial()
          local i=0
          local w=setmetatable({}, {__mode="v"})
          while true do
            if i<3 then
              i=i+1
              local x={}
              w[i]=x
              observe(w,i)
            else break end
            observe(w,i)
          end
        end
        trial()
        """,
        """
        local prior=getmetatable(_G)
        local function hook(cb) setmetatable(_G,{__index=function(t,k) return cb(k) end}) end
        local function unhook() setmetatable(_G,prior) end
        local function sample()
          local key="a"
          hook(function() key="b"; return {} end)
          local out={tag=4}
          setmetatable(out,{__mode="v"})
          local saved=dynamic_value
          out[key]=saved
          unhook()
          collectgarbage()
          return out.b~=nil,key
        end
        print(sample())
        """,
        """
        local function weak() return setmetatable({}, {__mode="v"}) end
        local function seen(w)
          collectgarbage()
          print(w[1]~=nil,w[2]~=nil)
          return false
        end
        local function sample()
          local w=weak()
          local f
          do
            local s={}
            w[1]=s
            local x=1
            f=function() return x end
            seen(w)
          end
          do local s={}; w[2]=s; seen(w) end
          seen(w)
          return f
        end
        print(sample()())
        """,
        """
        local function call(n) print(n); return n,nil,3 end
        local function sample(a)
          local t={rows={{x=call(1)}, {x=a and call(2) or call(3)}, {x=call(4)}}, tail=call(5)}
          local y=call(6)
          return function() return y,t.rows[1].x,t.rows[2].x,t.rows[3].x,t.tail end
        end
        print(sample(false)())
        print(sample(0)())
        """,
        """
        local function sample(k,q,f)
          return {[k]=f(), p={{x=q and 1 or f()}, f()}}
        end
        local count=0
        local function tick() count=count+1; print(count); return count,nil,7 end
        for _,key in ipairs({"p","other"}) do
          for _,q in ipairs({false,true}) do
            local t=sample(key,q,tick)
            print(t.other,t.p[1].x,t.p[2],t.p[3],t.p[4])
          end
        end
        """,
        """
        local function seen(w)
          collectgarbage()
          print(w[1]~=nil)
          return false
        end
        local function sample()
          local w=setmetatable({}, {__mode="v"})
          local f
          local i=0
          repeat
            i=i+1
            do
              local a={}
              w[1]=a
              local x=i
              f=function() return x end
            end
          until seen(w) or i>1
          return f
        end
        print(sample()())
        """,
        """
        local function observe(x) print("observe",x); return x end
        local function pick(x,y,z)
          local yes=(y=="yes" or (x and 0<#observe(x))) and observe(z)
          local no=(y~="no" and (x or observe(z))) or observe(y)
          print(yes,no)
        end
        pick(false,nil,"no")
        pick(nil,"other",false)
        pick("","yes",nil)
        pick("a","no",0)
        pick("a","other",false)
        """,
        """
        local function f(a,b,c)
          local function value(x) print("read",x); return x,nil,3 end
          local mod={build=function(t) print("build",t.x); return t.x,7 end}
          if a then target=mod.build({x=a.kind and value(b) or value(c)})
          else value("skip") end
          print(target)
        end
        f({kind=0},false,3)
        f({kind=false},1,nil)
        f({kind=true},0,4)
        f(false,1,2)
        """,
        """
        local function show(t)
          for i=1,3 do print(i,1/t[i]) end
        end
        show({0.0,1,-0.0})
        local z=0.0
        local t={-z,z,1}
        show(t)
        """,
        """
        local function read(p)
          local result
          local t=setmetatable({}, {__index=function(_,k) print(k); return p[k] end})
          result=(not t.flag) and (t.kind=="ok")
          return result
        end
        print(read({flag=false,kind="ok"}),read({flag=0}),read({kind=false}))
        local function first(v) print("first",v); return v end
        local function last() print("last"); return "!" end
        local function publish(a)
          if a then message=(first(a) and "yes" or "no")..last()
          else message=first("skip") end
          print(message)
        end
        publish(0)
        publish(false)
        """,
    ],
    ids=[
        "upvalue-base",
        "short-circuit",
        "carried",
        "captures",
        "published-table",
        "aliased-keys",
        "saved-receiver",
        "open-after-fixed",
        "reverse-results",
        "repeat-locals",
        "ordering",
        "updated-key",
        "negated-groups",
        "reversed-operands",
        "repeated-lookup",
        "saved-upvalue-write",
        "saved-upvalue-key",
        "single-iterator",
        "explicit-boolean-results",
        "fixed-and-missing-results",
        "interleaved-stores",
        "saved-scalar-reads",
        "address-before-results",
        "branch-effects",
        "fallback-after-call",
        "late-read-and-snapshot",
        "guarded-receiver-and-nil-results",
        "repeated-name-order",
        "parallel-global-addresses",
        "captured-field-and-saved-base",
        "close-lower-than-capture",
        "shared-closure-loop",
        "iterator-control-arity",
        "global-store-before-rebinding",
        "weak-conditional-alias",
        "weak-exit-before-next-iteration",
        "weak-value-from-global-lookup",
        "weak-reused-slot",
        "conditional-list-and-capture",
        "computed-key-before-reserved-name",
        "close-before-repeat-test",
        "mixed-short-circuit-operands",
        "guarded-call-and-global-store",
        "signed-floating-zero",
        "existing-boolean-result-and-global-concat",
    ],
)
def test_binding_behavior(compiler: Compiler, source: str) -> None:
    # Execute only the authored fixtures above, including all side effects.
    chunk = compiler.compile(source)
    result = reconstruct(chunk)
    rebuilt = compiler.compile(result.source)
    verdict = compare_chunks(
        chunk,
        rebuilt,
        generated_functions=result.generated_functions,
        rebuilt_paths=result.rebuilt_paths,
    )
    assert verdict.passed
    cmd = runtime(compiler)
    assert execute(cmd, result.source.encode()) == execute(cmd, source.encode())


def test_short_circuit_into_else_break(compiler: Compiler) -> None:
    # Earlier tests jump directly to the assignment. A trailing
    # condition must not place their destination inside its own arm.
    source = """
        return function(a,b,c,d)
          local i=0
          while i<4 do
            i=i+1
            if ((a or b) and c) or b then c=not c else do break end end
            step(a)
          end
          return a,b,c,d
        end
    """
    recovered = _exact(compiler, source)
    driver = """
        function step(x) print("step", x) end
        local run=(function() %s end)()
        for _,a in ipairs({false,0,true}) do
          for _,b in ipairs({false,true}) do
            print(run(a,b,false,nil))
            print(run(a,b,true,4))
          end
        end
    """
    vm = runtime(compiler)
    assert execute(vm, (driver % source).encode()) == execute(vm, (driver % recovered).encode())


@pytest.mark.parametrize(
    ("body", "keys"),
    [
        ("for i=1,n do if t[i] then a[i]=function() return i end end end", "{1,2,3}"),
        ("for i=1,n do local x=t[i]; a[i]=function() return x,i end end", "{1,2,3}"),
        (
            "for i=1,n do local x=t[i]; a[i]=function() return x end "
            "b[i]=function(v) x=v return x end end",
            "{1,2,3}",
        ),
        (
            "for i=1,n do local x=t[i]; a[x]=function(v) x=v or x return x end end "
            "for i=1,n do local x=b[i]; b[i]=function() return x end end",
            "{1,2,3}",
        ),
        (
            "for k,v in pairs(t) do local x=v.tag; local y=v.other; "
            "if not y then return end a[k]=function() return x,y end end",
            "{{tag=7,other=8},{tag=false,other=4},{tag=22,other=6}}",
        ),
    ],
    ids=["index", "two-closes", "shared-write", "successive-loops", "conditional-capture"],
)
def test_closed_iteration_bindings(compiler: Compiler, body: str, keys: str) -> None:
    program = "return function(t,a,b,n) " + body + " end"
    source = _exact(compiler, program)
    driver = """
        local fill=(function() %s end)()
        local a,b={},{4,5,6}
        fill(%s,a,b,3)
        for i=3,1,-1 do
          print(a[i]())
          if type(b[i])=="function" then print(b[i](i+10)) end
          print(a[i](i+20))
        end
        for i=1,3 do print(a[i]()) end
    """
    vm = runtime(compiler)
    assert execute(vm, (driver % (source, keys)).encode()) == execute(
        vm, (driver % (program, keys)).encode()
    )


def test_copied_callees_with_loop_close(compiler: Compiler) -> None:
    program = """
        return function(a,n)
          local ok=false
          local function set() ok=true end
          set()
          local function factory() return function() ok=false end end
          local reset=factory()
          reset()
          local out={}
          for i=1,n do
            local x=a[i]
            local function inc() x=x+1 end
            inc()
            out[i]=x
          end
          return out,ok
        end
    """
    source = _exact(compiler, program)
    driver = """
        local run=(function() %s end)()
        local out,ok=run({4,5,6},3)
        print(out[1], out[2], out[3], ok)
    """
    vm = runtime(compiler)
    assert execute(vm, (driver % source).encode()) == execute(vm, (driver % program).encode())
