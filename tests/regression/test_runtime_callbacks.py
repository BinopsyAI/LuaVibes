"""Inert callback fixtures that preserve Lua arity, mutability, and argument identity."""

from __future__ import annotations

import os

import pytest
from check_runtime import read_vectors
from runtime_compare import (
    CallbackSequence,
    Input,
    Returns,
    TableRef,
    compare,
    execute_pairs,
    packet,
    value,
)


def test_read_callback_tuples_and_nested_tables() -> None:
    (row,) = read_vectors(b'[[{"$returns":[null,false,{"$bytes":"ff"},null]},{"$input":"object"}]]')
    assert row["args"] == [Returns((None, False, b"\xff", None)), Input.OBJECT]
    assert value(row["args"][0]) == b"u4\nn\nf\nsff\nn\n"
    assert value(Returns(())) == b"u0\n"
    shared = {"n": 1}
    assert value(Returns((shared, shared))) == b"u2\nm1\ns6e\nd1\nr1\n"


@pytest.mark.parametrize("bad", [b"null", b'"value"', b"{}", b"[" + b"1," * 64 + b"0]"])
def test_reject_bad_callback_results(bad: bytes) -> None:
    with pytest.raises(ValueError, match="callback results"):
        read_vectors(b'[[{"$returns":' + bad + b"}]]")


def test_limit_callback_results_and_recursive_descriptions() -> None:
    with pytest.raises(ValueError, match="callback results"):
        value(Returns((True,) * 65))
    nested: list[object] = []
    arg = Returns((nested,))
    nested.append(arg)
    assert value(arg).endswith(b"r1\n")


def test_sequence_preserves_arity_and_cross_step_references() -> None:
    (row,) = read_vectors(b'[[{"$sequence":[[],[null],[{}],[{"$ref":1},false]]}]]')
    fixture = CallbackSequence(((), (None,), ({},), (TableRef(1), False)))
    assert row["args"] == [fixture]
    assert value(fixture) == b"q4\n0\n1\nn\n1\nm0\n2\nr1\nf\n"
    with pytest.raises(ValueError, match="table reference"):
        value(CallbackSequence(((TableRef(1),), ({},))))
    with pytest.raises(ValueError, match="callback steps"):
        value(CallbackSequence(None))  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [b"null", b"[]", b"[1]", b"[{}]", b"[" + b"[]," * 64 + b"[]]"])
def test_sequence_requires_bounded_result_rows(bad: bytes) -> None:
    with pytest.raises(ValueError, match="callback step"):
        read_vectors(b'[[{"$sequence":' + bad + b"}]]")
    with pytest.raises(ValueError, match="callback step"):
        value(CallbackSequence(((None,) * 65,)))
    with pytest.raises(ValueError, match="callback step"):
        value(CallbackSequence(((),) * 65))


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize("engine", ["lua51", "lua54", "lua55", "luajit-v2.0", "luajit-fr1"])
    def test_live_sequences_and_inert_dependency_results(engine: str) -> None:
        def request(code: bytes, *, policy: str | None = None) -> bytes:
            args = [CallbackSequence(((1, False), (2, "value"), (), (None,)))]
            return packet(
                "S",
                b"return function(f) " + code + b" end",
                args,
                substitutes=policy,
                libraries=True,
            )

        cases = []
        for policy, expr in [
            ("zero", b"v==0"),
            ("empty-string", b"v==''"),
            ("empty-table", b"next(v)==nil"),
        ]:
            cases.append(
                (
                    request(b"local v=fixture(); return " + expr, policy=policy),
                    request(b"fixture(); return true", policy=policy),
                )
            )
        cases.append(
            (
                request(
                    b"local a,b,c,d=f(); local k,v=f(); return a,b,k,v,select('#',f()),select('#',f()),select('#',f())"
                ),
                request(b"f();f();f();f();f();return 1,false,2,'value',0,1,1"),
            )
        )
        cases.append(
            (
                request(
                    b"local n=0; for k,v in fixture() do n=n+1;assert(k==1 and v=='item') end return n",
                    policy="iterator",
                ),
                request(
                    b"local step,t,k=fixture(); k=step(t,k);step(t,k);return 1", policy="iterator"
                ),
            )
        )
        cases.append(
            (
                request(b"local a,b=f();return a,b"),
                request(b"f();return 1,true"),
            )
        )
        expected = ["behavior-match"] * (len(cases) - 1) + ["behavior-mismatch"]
        assert [compare(a, b) for a, b in execute_pairs(engine, cases)] == expected

    def test_live_sequence_position_and_suppressed_dependencies() -> None:
        seq = CallbackSequence(((1,), (2,)))
        source = b"return function(f) return f() end"
        pair = (
            packet("S", source, [seq], repeats=2),
            packet("S", source, [Returns((1,))], repeats=2),
        )
        blocked = [
            packet("S", b"return function() return io end", [], substitutes=policy)
            for policy in ("zero", "empty-string", "empty-table", "iterator")
        ]
        repeated, *denied = execute_pairs("lua54", [pair, *((p, p) for p in blocked)])
        assert compare(*repeated) == "behavior-mismatch"
        assert all(a.output == b.output == b"blocked" for a, b in denied)

    def test_live_sequence_can_reach_exhaustion_after_64_steps() -> None:
        seq = CallbackSequence(tuple((i,) for i in range(1, 65)))
        code = b"return function(f) for i=1,64 do assert(f()==i) end return f() end"
        req = packet("S", code, [seq], libraries=True)
        many = packet("S", b"return function(f) for i=1,65 do f() end end", [Input.RETURN_ONE])
        done, limited = execute_pairs("lua54", [(req, req), (many, many)])
        assert compare(*done) == "behavior-match"
        assert all(r.output == b"event-limit" for r in limited)
        assert compare(*limited) == "unsupported"

    @pytest.mark.parametrize("engine", ["lua51", "lua54", "luajit-fr1"])
    def test_live_callback_results_and_object_effects(engine: str) -> None:
        pairs = []

        def forms(a: bytes, b: bytes, args: list[object]) -> None:
            def make(body: bytes) -> bytes:
                return packet("S", b"return function(f,t) " + body + b" end", args, libraries=True)

            pairs.append((make(a), make(b)))

        forms(b"return f()", b"f(); return", [Returns(())])
        forms(b"return f()", b"return (f())", [Returns((False, None))])
        forms(b"return f()", b"f();return nil,2,nil", [Returns((None, 2, None))])
        t: dict[str, int] = {}
        forms(b"f().n=3;return t.n", b"f();t.n=3;return 3", [Returns((t,)), t])
        forms(b"f().n=3;return t.n", b"f();return nil", [Returns(({},)), t])
        forms(b"f.a(3); return f==t", b"f.a(3);return false", [Input.OBJECT, Input.OBJECT])
        forms(b"f.a(3)", b"f.b(3)", [Input.OBJECT])
        forms(b"return f.a==f.a", b"local a=f.a;local b=f.a;return true", [Input.OBJECT])
        forms(b"f.x=t; t.i=2", b"f.x=t; t.i=1", [Input.OBJECT, {}])
        forms(b"return f()()", b"local c=f();return c()", [Returns((Returns((None, 2)),))])
        result = execute_pairs(engine, pairs)
        assert [compare(a, b) for a, b in result] == [
            "behavior-match",
            "behavior-mismatch",
            "behavior-match",
            "behavior-match",
            "behavior-mismatch",
            "behavior-match",
            "behavior-mismatch",
            "behavior-match",
            "behavior-mismatch",
            "behavior-match",
        ]
