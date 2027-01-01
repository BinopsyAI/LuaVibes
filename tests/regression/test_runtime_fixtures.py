"""Independent typed values for external inputs, with no real module loading."""

from __future__ import annotations

import os

import pytest
from check_runtime import evaluate, read_vectors
from runtime_compare import (
    Fixtures,
    Invocation,
    Returns,
    TableRef,
    compare,
    outcome,
    packet,
    prepare,
)
from runtime_coverage import line_report
from runtime_vm import run_guest
from targets import ARTIFACTS
from validate import execute

from luavibes import load


def test_named_values_follow_captures_before_invocations() -> None:
    (row,) = read_vectors(
        b'[{"args":[{}],"captures":[{}],"globals":{"x":{"$ref":2}},'
        b'"modules":{"m.test":{"v":false}},"invoke":[{"args":[{"$ref":3}]}]}]'
    )
    f = row["fixtures"]
    assert f.globals == (("x", TableRef(2)),)
    assert f.modules == (("m.test", {"v": False}),)
    payload = packet(
        "S",
        b"x",
        row["args"],
        captures=row["captures"],
        fixtures=f,
        invoke=row["invoke"],
        substitutes="missing",
    )
    assert payload.endswith(b"D9\nF 1 1\ns78\nr2\ns6d2e74657374\nm1\ns76\nf\nV1\n1 0 1\nr3\n")
    with pytest.raises(ValueError, match="explicit substitute"):
        packet("S", b"x", row["args"], fixtures=f)


@pytest.mark.parametrize(
    "field",
    [
        b'"globals":[]',
        b'"modules":null',
        b'"globals":{}',
        b'"globals":{"io":{}}',
        b'"modules":{"debug":{}}',
        b'"globals":{"print":1}',
        b'"globals":{"string":1}',
        b'"globals":{"a":1,"a":2}',
        b'"modules":{"x/y":1}',
        b'"modules":{"":1}',
        rb'"modules":{"a\u0000b":1}',
        b'"globals":{"a b":3}',
    ],
)
def test_reject_bad_fixtures(field: bytes) -> None:
    with pytest.raises(ValueError):
        read_vectors(b'[{"args":[],' + field + b"}]")


def test_limit_fixture_count_and_wire_size() -> None:
    with pytest.raises(ValueError, match="1 to 64"):
        Fixtures(tuple((f"x{n}", None) for n in range(65)))
    with pytest.raises(ValueError, match="duplicate fixture"):
        Fixtures((("f", 1), ("f", 2)))
    with pytest.raises(ValueError, match="oversize"):
        packet(
            "T",
            b"x",
            [],
            substitutes="nil",
            fixtures=Fixtures(tuple((f"x{n}", "a" * 8192) for n in range(64))),
        )


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize(
        "profile",
        ["lua51", "lua52", "lua53", "lua54", "lua55", "lnum32", "luajit-v2.0", "luajit-fr1"],
    )
    def test_explicit_results_and_aliases_in_the_guest(profile: str) -> None:
        f = Fixtures(
            (("a", False), ("b", None), ("count", 7), ("obj", {"n": 0})),
            (
                ("kit", {"shared": TableRef(1), "values": Returns((2, None, 4))}),
                ("missing-module", None),
            ),
        )

        def make(src: bytes, policy: str = "object", use: Fixtures | None = f) -> bytes:
            return packet("T", src, [], libraries=True, substitutes=policy, fixtures=use)

        body = b"""
local m=require("kit")
assert(m==require("kit"))
assert(a==false and b==nil and count==7 and obj==m.shared)
assert(require("missing-module")==nil)
local x,y,z=m.values()
assert(x==2 and y==nil and z==4)
m.shared.n=x
return count+x
"""
        replies = run_guest(
            profile,
            [
                make(body),
                make(body.replace(b"n=x", b"n=z")),
                make(
                    b"local m=require('mock');assert(m.x==nil and absent==nil);m.x=false;assert(m.x==false)",
                    "missing",
                    None,
                ),
                make(b"return os", "missing", None),
                make(b"return require('io')", "missing", None),
                make(b"assert(unknown==nil)", "nil", None),
                make(b"assert(unknown==nil)", "missing", None),
                make(b"count=nil;assert(count==nil)"),
            ],
        )
        assert list(map(outcome, replies)) == [
            "ok",
            "ok",
            "ok",
            "blocked",
            "blocked",
            "error",
            "ok",
            "ok",
        ]
        assert compare(*replies[:2]) == "behavior-mismatch"

    def test_event_and_trace_use_the_same_module_fixture() -> None:
        text = b"local m=require('store'); m.set(function(x) return m.n+x end)"
        raw, _ = execute([str(ARTIFACTS / "x86_64" / "5.4" / "luac"), "-s", "-o", "-", "-"], text)
        pair = prepare(raw, "main", module=True)
        plan = read_vectors(
            b'[{"args":[],"modules":{"store":{"n":4,"set":{"$returns":[]}}},"invoke":[{"event":2,"args":[6]}]}]'
        )
        assert plan[0]["invoke"] == (Invocation((6,), event=2),)
        result = evaluate(pair, plan, samples=2, substitutes="missing")
        assert result["grade"] == "behavior-match"
        assert result["vectors"][0]["fixtures"] == {"globals": 0, "modules": 1}
        trace = line_report(load(raw), "main", pair, plan, result)
        assert trace["trials"][0]["accepted"] and trace["trials"][0]["pcs"]
