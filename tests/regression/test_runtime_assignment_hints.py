"""Regression tests for static type hints used in runtime input suggestions."""

from __future__ import annotations

import json

import pytest
from check_runtime import read_vectors
from pattern_compilers import Compiler
from runtime_compare import prepare
from runtime_inputs import suggest


@pytest.fixture(
    params=[
        ("puc", "5.1.5"),
        ("puc", "5.4.8"),
        ("puc", "5.5.0"),
        ("luajit", "luajit-v2.1"),
    ]
)
def compiler(request):
    writer = Compiler(*request.param, "strip")
    writer.provenance()
    return writer


def test_string_order_comparison_uses_register_constant(compiler):
    source = 'return function(x) local word="word"; return x < word end'
    rows = suggest(compiler.compile(source), "main.0")
    assert all(type(row["args"][0]) is str for row in rows)


def test_integer_table_store_links_replacement_input(compiler):
    source = "return function(a,b) a[1]=b; return a[1].score+1 end"
    chunk = compiler.compile(source)
    pair = prepare(compiler.dump(source), "main.0")
    rows = read_vectors(json.dumps(suggest(chunk, "main.0")).encode())
    for row in rows:
        table, item = row["args"]
        assert table == {}
        assert type(item["score"]) in (int, float)
        pair.packets(row["args"])


def test_constant_table_store_does_not_reuse_payload_as_register(compiler):
    source = """return function(unused,t)
        local k='key'; t[k]='other'; return t[k]:upper()
    end"""
    rows = suggest(compiler.compile(source), "main.0")
    assert all(row["args"][1] == {} for row in rows)


def test_conditional_store_preserves_input_field_on_other_path(compiler):
    source = """return function(t,cond,x)
        if cond then t.child=x end; return t.child.score+1
    end"""
    rows = suggest(compiler.compile(source), "main.0")
    assert any(
        type(t["child"]["score"]) is int and cond is False and type(x["score"]) is int
        for t, cond, x in (row["args"] for row in rows)
    )


def test_conditional_store_preserves_dominating_store_on_other_path(compiler):
    source = """return function(t,a,b,cond)
        t.child=a; if cond then t.child=b end; return t.child.score+1
    end"""
    rows = suggest(compiler.compile(source), "main.0")
    for t, a, b, _ in (row["args"] for row in rows):
        assert t == {}
        assert type(a["score"]) is int
        assert type(b["score"]) is int
