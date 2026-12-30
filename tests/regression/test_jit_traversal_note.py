"""Expose observable LuaJIT 2.1 iteration without promising a portable sequence."""

import json

import pytest
from pattern_compilers import Compiler

from luavibes import explorer, listing, reconstruct


@pytest.fixture(params=["luajit-fr1", "luajit-2024-01-fr1", "luajit-v2.1"])
def writer(request: pytest.FixtureRequest) -> Compiler:
    compiler = Compiler("luajit", request.param, "strip")
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional LuaJIT 2.1 compiler")
    return compiler


@pytest.mark.parametrize(
    "consumer",
    [
        "return next(t)",
        "local f=next; local v=t; return f(v)",
        "for key in pairs(t) do return key end",
        "for key in next,t do return key end",
    ],
)
def test_record_traversal_note_points_to_allocation(writer: Compiler, consumer: str) -> None:
    original = writer.compile(
        "return function() local t={a=function() return 1 end,b=function() return 2 end};"
        "t.c=function() return 3 end; " + consumer + " end"
    )
    selected = listing(original)["functions"][1]["instructions"]
    pc = next(r["pc"] for r in selected if r["name"] == "TDUP")
    for live in (False, True):
        r = reconstruct(original, function="main.0", strict=True, jit_live_tables=live)
        issues = [d for d in r.diagnostics if d.code == "jit-traversal"]
        assert [(d.function, d.pc, d.severity) for d in issues] == [("main.0", pc, "info")]
        assert r.source_map and any(
            line["function"] == "main.0" and line["pc"] and line["start_pc"] <= pc <= line["end_pc"]
            for line in r.source_map["lines"]
        )
        html = explorer(original, function="main.0", jit_live_tables=live)
        doc = json.loads(html.split('id="data" type="application/json">')[1].split("</script>")[0])
        assert any(d["code"] == "jit-traversal" and d["pc"] == pc for d in doc["warnings"])


def test_empty_constructor_with_separate_writes(writer: Compiler) -> None:
    chunk = writer.compile("local t={}; t.x=...; t.y=...; return next(t)")
    result = reconstruct(chunk, strict=True)
    assert listing(chunk)["functions"][0]["instructions"][0]["name"] == "TNEW"
    assert any(d.code == "jit-traversal" and d.pc == 1 for d in result.diagnostics)


@pytest.mark.parametrize(
    "source",
    [
        "local t={a=1,b=2}; return t",
        "local t={a=1,b=2}; for k in ipairs(t) do return k end",
        "local t={a=1,b=2}; for k in custom(t) do return k end",
        "local t={a=1}; return next(t)",
        "local t={}; t.a=1; t.a=2; return next(t)",
        "local t={}; t.a=nil; t.b=nil; return next(t)",
        "local t={a=1,b=2}; t.a=nil; return next(t)",
        "local t={}; if ... then t.a=1 else t.b=2 end; return next(t)",
        "local t,f; if ... then t={a=1,b=2}; f=custom else t={x=1}; f=next end; return f(t)",
        "pairs=function(t) return t.a end; local t={a=1,b=2}; return pairs(t)",
        "local t={}; local first=next(t); t.a=1; t.b=2; return first",
        "return function(pairs) local t={a=1,b=2}; return pairs(t) end",
    ],
)
def test_other_uses_do_not_introduce_a_traversal_note(writer: Compiler, source: str) -> None:
    assert not any(
        d.code == "jit-traversal" for d in reconstruct(writer.compile(source)).diagnostics
    )
