"""Validate synthetic test input shapes against multiple compiler families."""

from __future__ import annotations

import json
import os

import pytest
from check_runtime import read_vectors
from pattern_compilers import Compiler
from runtime_compare import compare, outcome, prepare
from runtime_inputs import suggest
from runtime_vm import run_guest

from luavibes import load
from luavibes.errors import LuaError

PROFILES = [
    ("puc", "5.1.5"),
    ("puc", "5.2.4"),
    ("puc", "5.3.6"),
    ("puc", "5.4.8"),
    ("puc", "5.5.0"),
    ("lnum", "lnum32"),
    ("lnum", "lnum32-float"),
    ("luajit", "luajit-v2.0"),
    ("luajit", "luajit-v2.1"),
    ("luajit", "luajit-fr1"),
]


@pytest.fixture(params=PROFILES)
def writer(request):
    c = Compiler(*request.param, "strip")
    c.provenance()
    return c


def test_callback_and_captured_argument(writer):
    source = """return function(obj)
        return function(scale) return obj.count * scale end
    end"""
    chunk = writer.compile(source)
    plans = suggest(chunk, "main.0", invoke_return=True)
    assert plans[0]["args"] == [{"count": 1}]
    assert plans[0]["invoke"] == [{"args": [1]}]
    numbers = suggest(chunk, "main.0.0")
    assert numbers[0]["captures"] == [{"count": 1}]
    assert len(numbers[0]["args"]) == 1
    read_vectors(json.dumps(plans + numbers).encode())


def test_non_identifier_fields_cannot_become_input_tags(writer):
    source = """return function(t)
      return t['$returns'],t['$ref'],t['$input'], t['$sequence'], t[1]
    end"""
    plans = suggest(writer.compile(source), "main.0")
    encoded = json.dumps(plans)
    assert "$input" not in encoded and "$returns" not in encoded and "$ref" not in encoded
    assert "$sequence" not in encoded
    assert read_vectors(encoded.encode())


def test_ambiguous_function_join_is_not_an_automatic_invocation(writer):
    chunk = writer.compile(
        "return function(v) if v then return function() end end;return function(x)return x end end"
    )
    with pytest.raises(LuaError, match="closure"):
        suggest(chunk, "main.0", invoke_return=True)


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def test_live_suggestions_for_module_and_individual_callback(writer):
        source = "return function(t,fn) return t.weight+fn(t.weight) end"
        raw = writer.dump(source)
        chunk = load(raw)
        requests = []
        for path, root in (("main", True), ("main.0", False)):
            plan = suggest(chunk, path, count=2, invoke_return=root)
            rows = read_vectors(json.dumps(plan).encode())
            pair = prepare(raw, path, module=root, allow_captures=True)
            for row in rows:
                requests.extend(
                    pair.packets(
                        row["args"], captures=row["captures"], invoke=row.get("invoke", ())
                    )
                )
        replies = run_guest(pair.profile, requests)
        assert len(replies) == 8 and all(outcome(r) == "ok" for r in replies)
        for original, recovered in zip(replies[::2], replies[1::2], strict=True):
            assert compare(original, recovered) == "behavior-match"


@pytest.mark.parametrize(
    "source",
    [
        "return function(x,y) local f=function()return x.key+1 end; x=y;return f end",
        "return function(x,y) local f=function()return x.key+1 end; do local r=y;x=r end;return f end",
    ],
)
def test_closure_uses_replacement_argument(writer, source):
    chunk = writer.compile(source)
    plan = suggest(chunk, "main.0", invoke_return=True)
    assert plan[0]["args"][1] == {"key": 1}
    assert plan[0]["invoke"] == [{"args": []}]


def test_returned_capture_rebound_by_setupval(writer):
    source = """local previous={}
return function(new)
 local callback=function()return previous.count+2 end
 previous=new
 return callback
end"""
    rows = suggest(writer.compile(source), "main.0", invoke_return=True)
    assert rows[0]["args"] == [{"count": 1}]


def test_joined_argument_sources_and_assigned_fields(writer):
    src = "return function(a,b) return (a or b).key+1 end"
    plans = suggest(writer.compile(src), "main.0")
    assert plans[0]["args"] == [{"key": 1}, {"key": 1}]
    src = "return function(a,b) a.child=b;return a.child.score+1 end"
    plans = suggest(writer.compile(src), "main.0")
    assert plans[0]["args"] == [{}, {"score": 1}]


def test_compare_numeric_operands_independently(writer):
    fn = writer.compile("return function(x,y)return x<y,x==y end")
    pairs = [row["args"] for row in suggest(fn, "main.0")]
    assert {(a < b, a == b) for a, b in pairs} == {(False, True), (True, False), (False, False)}
    nil_test = writer.compile("return function(x)return x==nil end")
    assert any(row["args"] == [None] for row in suggest(nil_test, "main.0"))
