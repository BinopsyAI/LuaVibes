"""Bounded observation of registered callbacks and nested returned closures."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
from check_runtime import assessment, evaluate, read_vectors
from runtime_compare import Input, Invocation, Pair, outcome, packet, prepare
from runtime_coverage import line_report
from runtime_vm import Reply, run_guest
from targets import ARTIFACTS
from validate import execute

from luavibes import load


def test_event_and_result_sources() -> None:
    (row,) = read_vectors(
        b'[{"args":[],"invoke":[{"event":3,"argument":2,"path":["act"],"args":[]},'
        b'{"from_call":1,"result":2,"args":[null]},{"from_call":2,"args":[]}]}]'
    )
    assert row["invoke"] == (
        Invocation((), 2, ("act",), event=3),
        Invocation((None,), 2, from_call=1),
        Invocation((), from_call=2),
    )
    assert packet("T", b"x", [], invoke=row["invoke"]).endswith(
        b"V3\nE 3 2 1 0\ns616374\nR 1 2 0 1\nn\nR 2 1 0 0\n"
    )
    with pytest.raises(ValueError, match="earlier"):
        packet("T", b"x", [], invoke=(Invocation((), from_call=1),))
    with pytest.raises(ValueError, match="combined"):
        Invocation((), from_call=1, event=2)


@pytest.mark.parametrize(
    "fields",
    [
        b'"argument":2',
        b'"event":0',
        b'"event":null',
        b'"event":true',
        b'"event":257',
        b'"event":2,"argument":false',
        b'"event":2,"argument":257',
        b'"event":2,"argument":0',
        b'"event":1,"result":2',
        b'"event":1,"from_call":0',
        b'"from_call":1',
        b'"from_call":-1',
        b'"from_call":true',
        b'"from_call":3',
    ],
)
def test_invalid_source(fields: bytes) -> None:
    with pytest.raises(ValueError):
        read_vectors(b'[{"args":[],"invoke":[{"args":[],' + fields + b"}]}]")


def test_partial_observations_keep_prefix_disagreements() -> None:
    left, right = Reply(0, b"unsupported|1:i1"), Reply(0, b"unsupported|1:i2")
    assert assessment([(left, right)])["reason"] == "different-completed-calls"
    assert assessment([(left, left)])["grade"] == "unsupported"
    assert assessment([(left, Reply(0, b"unsupported"))])["grade"] == "unsupported"
    assert outcome(Reply(0, b"unsupported|")) == "invalid"


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize(
        "profile", ["lua51", "lnum32", "lua54", "lua55", "luajit-v2.0", "luajit-fr1"]
    )
    def test_recorded_closure_selection_and_identity(profile: str) -> None:
        def make(s: str, *actions: Invocation) -> bytes:
            return packet(
                "S",
                ("return function(save) " + s + " end").encode(),
                [Input.RETURN_TRUE],
                libraries=True,
                invoke=actions,
            )

        first = Invocation((3,), event=1)
        act = Invocation((2,), 1, ("act",), event=1)
        data = "local t={n=0}; save(function(x) t.n=x+N end,t); return 5"
        original = "local t={act=function(n) return n+1 end}; save(t); t.act=nil"
        nested = "return function() return nil,function(x) return x,nil end end"
        plans = [
            make(data.replace("N", "1"), first),
            make(data.replace("N", "2"), first),
            make(original, act),
            make(original, Invocation((), event=2)),
            make("save(function() end, function() end)", first),
            make("save(function() end, function() end)", first, Invocation((), 2, event=1)),
            make("save(type)", first),
            make("save(save)", first),
            make("save(function() return os.time() end)", first),
            make(nested, Invocation(()), Invocation((3,), 2, from_call=1)),
            make(nested, Invocation(())),
            make("return function() save(function(y) return y end) end", Invocation(()), first),
            make("local n=0;save(function(v) n=n+v;return n end)", first, first),
        ]
        seen = run_guest(profile, plans)
        assert [outcome(q) for q in seen] == [
            "ok",
            "ok",
            "ok",
            "unavailable",
            "opaque",
            "ok",
            "unavailable",
            "unavailable",
            "blocked",
            "ok",
            "opaque",
            "ok",
            "ok",
        ]
        assert assessment([(seen[0], seen[1])])["grade"] == "behavior-mismatch"
        assert assessment([(seen[9], seen[9])])["original"][0]["return_counts"] == [1, 2, 2]
        assert assessment([(seen[4], seen[4])])["grade"] == "inconclusive"
        assert assessment([(seen[12], seen[12])])["original"][0]["return_counts"] == [0, 1, 1]

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "luajit-fr1"])
    def test_module_registration_and_partial_observations(profile: str) -> None:
        reg = b"require('bus').on('tick',function(x) return x+1,nil end);return true"
        call = Invocation((4,), 2, event=3)

        def make(body: bytes, *actions: Invocation) -> bytes:
            return packet("T", body, [], substitutes="nil", invoke=actions)

        invalid = b"return function() return Z end, function() return {[{}]=1} end"
        replies = run_guest(
            profile,
            [
                make(reg, call),
                make(reg),
                make(reg.replace(b"+1", b"+2"), call),
                make(b"run=function(x) return x+1 end", Invocation((2,), 2, event=1)),
                *(
                    make(invalid.replace(b"Z", v), Invocation(()), Invocation((), 2))
                    for v in (b"1", b"2")
                ),
            ],
        )
        assert list(map(outcome, replies)) == [
            "ok",
            "opaque",
            "ok",
            "ok",
            "unsupported",
            "unsupported",
        ]
        assert assessment([(replies[0], replies[2])])["grade"] == "behavior-mismatch"
        assert assessment([(replies[4], replies[5])])["reason"] == "different-completed-calls"
        assert assessment([(replies[4], replies[4])])["grade"] == "unsupported"

    def test_selected_event_path_in_line_report() -> None:
        lua = ARTIFACTS / "x86_64" / "5.4" / "luac"
        raw, _ = execute(
            [str(lua), "-s", "-o", "-", "-"], b"local x=...;x(function(n) return n+1 end)"
        )
        pair: Pair = prepare(raw, "main", module=True)
        plan = read_vectors(
            b'[{"args":[{"$input":"return-true"}],"invoke":[{"event":1,"args":[4]}]}]'
        )
        result = evaluate(pair, plan, samples=2)
        assert result["grade"] == "behavior-match"
        assert line_report(load(raw), "main", pair, plan, result)["trials"][0]["accepted"]
        other = replace(pair, source=b"local x=...;x(function(n) return n+2 end)")
        assert evaluate(other, plan, samples=2)["grade"] == "behavior-mismatch"
