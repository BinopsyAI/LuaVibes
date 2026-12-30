"""PUC 5.1 field stores use temporary receiver windows before their RHS."""

from __future__ import annotations

import os

import pytest
import runtime_vm
from runtime_compare import Input, compare, packet
from runtime_extract import extract_function

from luavibes import compare_chunks, listing, load, reconstruct, references

if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.fixture(params=["lua51", "lua51-st32", "lnum32", "lnum64", "lnum32-float"])
    def profile(request: pytest.FixtureRequest) -> str:
        return request.param

    def compile_stripped(profile, sources):
        replies = runtime_vm.run_guest(
            profile, [packet("C", text.encode(), []) for text in sources]
        )
        assert all(not r.status and r.output.startswith(b"\x1b") for r in replies)
        return [load(extract_function(r.output, "main")) for r in replies]

    def test_field_receiver_slot_reclaimed(profile):
        direct = "return function(a,b,c) GLOBAL[b]=c; return true end"
        nil_store = "return function(a,b,c) GLOBAL[b]=nil; return true end"
        comparison = """local t=T
    return function(x)
        t.a=x.a=='1'
        t.b=x.b=='1'
        t.c=x.c
        t.d=x.d
    end"""
        saved = """return function(a,b,c)
        local saved=GLOBAL
        saved[b]=c
        return function() return saved end
    end"""
        rebind = """local t=T
    return function(x)
        local function key() t=U; return x.k end
        t[key()]=x.v
        return true
    end"""
        sources = [direct, nil_store, comparison, saved, rebind]
        originals = compile_stripped(profile, sources)
        recovered = [reconstruct(chunk, strict=True) for chunk in originals]
        rebuilt = compile_stripped(profile, [result.source for result in recovered])
        for a, b in zip(originals[:4], rebuilt[:4], strict=True):
            assert compare_chunks(a, b).status == "exact"

        code = listing(rebuilt[0])["functions"][1]["instructions"]
        assert [(row["name"], row["a"]) for row in code[:4]] == [
            ("GETGLOBAL", 3),
            ("SETTABLE", 3),
            ("LOADBOOL", 3),
            ("RETURN", 3),
        ]
        refs = references(rebuilt[0])["functions"][1]["references"]
        assert {r["target"] for r in refs if r["op"] == "SETTABLE" and r["role"] == "read"} == {
            "R1",
            "R2",
            "R3",
        }
        assert any(
            ref["role"] == "capture" and ref["target"] == "R3"
            for ref in references(rebuilt[3])["functions"][1]["references"]
        )

        def request(index, text):
            if index in (0, 1, 3):
                setup = "GLOBAL=(...); local f=(function()\n"
                call = 'return f(nil,"key",4)'
                args = [Input.OBJECT]
                if index == 3:
                    call = 'return f(nil,"key",4)()==GLOBAL'
            elif index == 2:
                setup = "local x; T,x=...; local f=(function()\n"
                call = "return f(x)"
                args = [Input.OBJECT, Input.OBJECT]
            else:
                setup = "local x; T,U,x=...; local f=(function()\n"
                call = "return f(x)"
                args = [Input.OBJECT, Input.OBJECT, Input.OBJECT]
            return packet(
                "T", (setup + text + "\nend)(); " + call).encode(), args, substitutes="nil"
            )

        replies = runtime_vm.run_guest(
            profile,
            [
                request(i, text)
                for i, result in enumerate(recovered)
                for text in (sources[i], result.source)
            ],
        )
        for a, b in zip(replies[::2], replies[1::2], strict=True):
            assert compare(a, b) == "behavior-match"
        repeated = replies[4].output
        probes = [
            b"p2.read:1:s61",
            b"p1.write:2:s61,f",
            b"p2.read:1:s62",
            b"p1.write:2:s62,f",
            b"p2.read:1:s63",
            b"p1.write:2:s63,p",
            b"p2.read:1:s64",
            b"p1.write:2:s64,p",
        ]
        positions = [repeated.index(event.hex().encode("ascii")) for event in probes]
        assert positions == sorted(positions)
        assert b"p1.write:".hex().encode("ascii") in replies[-2].output
        assert b"p2.write:".hex().encode("ascii") not in replies[-2].output

    def test_comparison_store_with_separate_key(profile: str) -> None:
        original = """local t=T; return function(x)
            t[x.k]=x.a=='1'
            t[x.b]=x.c
            return true
        end"""
        literal = """local t=T; return function(x)
            t[1]=x.a=='1'
            return true
        end"""
        persistent = """local t=T; return function(x)
            local saved=x.k
            t[saved]=x.a=='1'
            observe(saved)
            return true
        end"""

        originals = compile_stripped(profile, [original, literal, persistent])
        recovered = [reconstruct(c, strict=True) for c in originals]
        rebuilt = compile_stripped(profile, [r.source for r in recovered])
        for a, b in zip(originals[:2], rebuilt[:2], strict=True):
            assert compare_chunks(a, b).status == "exact"

        def run(source):
            wrapped = "local x; T,x=...; local f=(function()\n" + source + "\nend)(); return f(x)"
            return packet("T", wrapped.encode(), [Input.OBJECT, Input.OBJECT], substitutes="nil")

        results = runtime_vm.run_guest(
            profile,
            [
                run(source)
                for original_src, new in zip(
                    [original, literal, persistent], recovered, strict=True
                )
                for source in (original_src, new.source)
            ],
        )
        for a, b in zip(results[::2], results[1::2], strict=True):
            assert compare(a, b) == "behavior-match"
        event_order = [b"p2.read:1:s6b", b"p2.read:1:s61", b"p1.write:2:"]
        offsets = [results[0].output.index(event.hex().encode("ascii")) for event in event_order]
        assert offsets == sorted(offsets)
