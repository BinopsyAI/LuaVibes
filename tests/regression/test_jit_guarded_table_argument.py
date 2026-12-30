"""A historical LuaJIT argument TDUP can reach its call through a branch."""

from __future__ import annotations

import os

import pytest
import runtime_vm
from runtime_compare import compare, packet

from luavibes import compare_chunks, listing, load, reconstruct, references
from luavibes.comparison import changes, table_layout_changes

if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.fixture(
        params=["luajit-2.0-2024-01-fr1", "luajit-beta3-fr1", "luajit-2024-01-fr1", "luajit-fr1"]
    )
    def profile(request: pytest.FixtureRequest) -> str:
        return request.param

    def test_guarded_named_fields_in_direct_call_window(profile):
        direct = """
    local mt=get()
    return function(a,b,c)
        return setmetatable({x=b,y=c or require('default')},mt)
    end"""
        prior = """
    local mt=get()
    return function(a,b,c)
        return accept(a or earlier(),{x=b,y=c or require('default')},(later(mt)))
    end"""
        later = """
    local mt=get()
    return function(a,b,c)
        local result=accept({x=b},c or require('default'),mt)
        return result
    end"""
        saved = """
    local mt=get()
    return function(a,b,c)
        local t={x=b}
        t.y=c or require('default')
        return accept(t,mt), t
    end"""
        sources = [direct, prior, later, saved]

        def compile_(texts):
            replies = runtime_vm.run_guest(profile, [packet("C", s.encode(), []) for s in texts])
            assert all(not r.status and r.output.startswith(b"\x1b") for r in replies)
            return [load(r.output) for r in replies]

        originals = compile_(sources)
        recovered = [reconstruct(chunk, strict=True) for chunk in originals]
        rebuilt = compile_([r.source for r in recovered])
        for a, b, rec in zip(originals, rebuilt, recovered, strict=True):
            if profile != "luajit-fr1":
                assert compare_chunks(a, b).status == "exact", rec.source
                continue
            # Recent writers serialize nil hash entries in per-process order.
            for (path, p), (_, q) in zip(a.main.walk(), b.main.walk(), strict=True):
                differences = changes(p, q)
                assert not differences or (
                    differences == ["objects"] and set(table_layout_changes(p, q)) == {"hash-order"}
                ), (path, differences, rec.source)

        native = listing(rebuilt[0])["functions"][1]["instructions"]
        assert [i["name"] for i in native] == [
            "GGET",
            "TDUP",
            "TSETS",
            "ISTC",
            "JMP",
            "GGET",
            "KSTR",
            "CALL",
            "TSETS",
            "UGET",
            "CALLT",
        ]
        refs = references(rebuilt[0])["functions"][1]["references"]
        assert {r["target"] for r in refs if r["op"] == "CALLT" and r["role"] == "read"} == {
            "R3",
            "R4",
            "R5",
        }
        guard = next(r for r in refs if r["op"] == "ISTC" and r["role"] == "write")
        assert guard["condition"] == "execute-next" and guard["target"] == "R5"
        assert recovered[0].source_map is not None
        assert any(
            row["function"] == "main.0" and row["pc"] == 11
            for row in recovered[0].source_map["lines"]
        )

        def observe(text, choice):
            wrapper = f"""
    local events={{}}
    local function mark(s) events[#events+1]=s end
    local function get() mark("get"); return 40 end
    local accept
    local function require(key)
        mark(key)
        accept=function() error("late callee") end
        return 20
    end
    local function earlier() mark("earlier"); return 10 end
    local function later(mt) mark("later"); return mt end
    accept=function(a, t, mt) mark("accept"); return a,t.x,t.y,mt end
    local run=(function()
    {text}
    end)()
    local a,b,c,mt=run(false,30,{choice})
    return a,b,c,mt,table.concat(events,",")
    """
            return packet("T", wrapper.encode(), [], libraries=True)

        replies = runtime_vm.run_guest(
            profile,
            [
                observe(text, choice)
                for choice in ("false", "50")
                for text in (prior, recovered[1].source)
            ],
        )
        for a, b in zip(replies[::2], replies[1::2], strict=True):
            assert compare(a, b) == "behavior-match"
        assert b"get,earlier,default,later,accept".hex().encode() in replies[0].output
        assert b"get,earlier,later,accept".hex().encode() in replies[2].output
