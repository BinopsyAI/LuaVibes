"""Exercise explicit, inert extension fields on synthetic library tables."""

from __future__ import annotations

import json
import os

import pytest
from check_runtime import evaluate, read_vectors
from runtime_compare import (
    CallbackSequence,
    Fixtures,
    Returns,
    TableRef,
    compare,
    outcome,
    packet,
)
from runtime_vm import run_guest


def test_extensions_are_distinct_from_numbered_recorders() -> None:
    raw = b'[{"args":[],"recorders":{"os.time":{"$returns":[1]}},"extensions":{"os.tick2":{"$returns":[7]},"io.label":{"$sequence":[[true],[]]}}}]'
    (vector,) = read_vectors(raw)
    fixtures = vector["fixtures"]
    assert fixtures.extensions == (
        ("os.tick2", Returns((7,))),
        ("io.label", CallbackSequence(((True,), ()))),
    )
    body = b"return 1"
    before = packet(
        "T", body, [], substitutes="missing", fixtures=Fixtures(recorders=fixtures.recorders)
    )
    full = packet("T", body, [], substitutes="missing", fixtures=fixtures)
    assert before.endswith(b"L1\n1\nu1\nd1\n")
    assert full.startswith(before + b"X2\n")
    with pytest.raises(ValueError, match="explicit substitute"):
        packet("T", body, [], fixtures=fixtures)
    with pytest.raises(ValueError):
        packet("C", body, [], substitutes="nil", fixtures=fixtures)


@pytest.mark.parametrize(
    "key",
    [
        "os.time",
        "os.exit",
        "io.stdin",
        "io.stdout",
        "io.stderr",
        "io.output",
        "io.popen",
        "io.open",
        "clock",
        "debug.extra",
        "string.trim",
        "package.test",
        "os.*",
        "os.nested.key",
        "os.__index",
        "os.9",
        "io.é",
        "io." + "a" * 49,
        "os.x\n",
        "os.x\x00",
        "os.bad/name",
        "_G.any",
        "io.",
    ],
)
def test_extension_names_are_limited(key: str) -> None:
    data = json.dumps([dict(args=[], extensions={key: {"$returns": [1]}})])
    with pytest.raises(ValueError, match="extension"):
        read_vectors(data.encode())


@pytest.mark.parametrize(
    "invalid", [None, False, 0, [], {"os.example": 1}, {"os.a": {}}, {"os.a": {"$input": "object"}}]
)
def test_extension_results_are_explicit(invalid: object) -> None:
    data = json.dumps([dict(args=[], extensions=invalid)])
    with pytest.raises(ValueError, match="extension"):
        read_vectors(data.encode())


def test_extensions_share_fixture_and_alias_limits() -> None:
    value = Returns((1,))
    slots = tuple((f"os.field{i}", value) for i in range(64))
    assert len(Fixtures(extensions=slots).extensions) == 64
    with pytest.raises(ValueError, match="64"):
        Fixtures(modules=(("box", 1),), extensions=slots)
    with pytest.raises(ValueError, match="duplicate"):
        Fixtures(extensions=slots[:1] * 2)
    f = Fixtures(extensions=(("io.test", Returns((TableRef(1),))),))
    with pytest.raises(ValueError, match="reference"):
        packet("T", b"return 1", [], substitutes="missing", fixtures=f)
    assert packet("T", b"return 1", [{}], substitutes="missing", fixtures=f)


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize(
        "profile", ["lua51", "lua54", "lua55", "lnum32", "luajit-v2.0", "luajit-fr1"]
    )
    def test_explicit_members_are_recorded_and_isolated(profile: str) -> None:
        supplied = Fixtures(
            recorders=(("os.time", Returns((2,))),),
            extensions=(
                ("os.new2", Returns((4, None))),
                ("io.tick", CallbackSequence((("blue",), ("red",)))),
            ),
        )

        def probe(code: str) -> bytes:
            return packet(
                "T", code.encode(), [], fixtures=supplied, substitutes="object", libraries=True
            )

        body = "return os.time(),io.tick(2),io.tick(3),io.tick(4),os.new2('a')"
        tests = [
            body,
            body,
            body.replace("tick(3)", "tick(5)"),
            "return os.missing()",
            "return io.missing()",
            "return os.exit()",
            "return io.stdout",
            "return require('io')",
            "return require('os')",
            "return debug",
            "return rawset(io,'tick',1)",
            "return os.new2==os.new2,os.new2==io.tick",
        ]
        replies = run_guest(profile, [probe(code) for code in tests])
        assert list(map(outcome, replies)) == ["ok"] * 3 + ["blocked"] * 8 + ["ok"]
        assert compare(replies[0], replies[1]) == "behavior-match"
        assert compare(replies[0], replies[2]) == "behavior-mismatch"
        assert replies[0].output.startswith(b"ok|6:")
        assert replies[-1].output.startswith(b"ok|2:t,f")
        assert b"626c7565" in replies[0].output and b"726564" in replies[0].output

    def test_extension_fixture_reports_and_alias_order() -> None:
        from pattern_compilers import Compiler
        from runtime_compare import prepare

        src = "local t=...;local u=io.lookup(3);u.result=1;return t==u,t.result"
        data = Compiler("puc", "5.4.8", "strip").dump(src)
        pair = prepare(data, "main", module=True)
        rows = read_vectors(b'[{"args":[{}],"extensions":{"io.lookup":{"$returns":[{"$ref":1}]}}}]')
        result = evaluate(pair, rows, samples=3, substitutes="nil")
        assert result["grade"] == "behavior-match"
        assert result["vectors"][0]["fixtures"] == dict(
            globals=0, modules=0, extensions=["io.lookup"]
        )
        raw = pair.packets(rows[0]["args"], fixtures=rows[0]["fixtures"], substitutes="nil")
        replies = run_guest(pair.profile, list(raw))
        assert replies[0] == replies[1] and replies[0].output.startswith(b"ok|2:t,i1")
