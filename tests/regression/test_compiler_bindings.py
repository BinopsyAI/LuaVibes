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
    ("target", RELEASES["5.1"][0]),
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
    "body",
    [
        "if a then local x,y=f(); observe(x,y,x) end return f()",
        "if f(a) then local x=g(); observe(x,x) else local y=h(); observe(y,y) end return f()",
        "for k,x in pairs(a) do local u,v=f(x); g(k,u,v,u) end return a",
        "local x,y; x=f(a); y=g(x); return x,y",
        "local x=f(); observe(x,x); x=g(); observe(x,x); return x",
        "a = tonumber(a) or 0; return a*1000",
        "return parent(child(a==b and 20 or 30))",
        "return f(a), a==b and 3 or 4",
        "return f() + (a and 6 or 8)",
        'return "prefix"..(a==b and "yes" or "no")',
        "return child({tag=a, ok=b==c})",
        'return {tag="entry", visible=a==b, data=a or b}',
        "return a==1 or not b.c",
        "return a==1 and b.c",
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


def test_returned_boolean_keeps_the_entire_native_range(compiler: Compiler) -> None:
    raw = compiler.compile("return function(a,b) return a==1 or not b.c end")
    result = reconstruct(raw)
    assert result.source_map
    rows = [r for r in result.source_map["lines"] if r["function"] == "main.0"]
    code = listing(raw)["functions"][1]["instructions"]
    writes = [r["pc"] for r in code if r["name"] in ("LOADBOOL", "KPRI")]
    assert len(writes) == 2
    assert any(r["pc"] and r["start_pc"] <= writes[0] < writes[1] <= r["end_pc"] for r in rows)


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
    ],
    ids=["upvalue-base", "short-circuit", "carried", "captures", "published-table"],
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
