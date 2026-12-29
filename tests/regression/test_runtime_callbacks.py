"""Inert callback fixtures that preserve Lua arity, mutability, and argument identity."""

from __future__ import annotations

import os

import pytest
from check_runtime import read_vectors
from runtime_compare import Input, Returns, compare, execute_pairs, packet, value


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


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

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
