"""Independent typed values for external inputs, with no real module loading."""

from __future__ import annotations

import os

import pytest
from check_runtime import evaluate, read_vectors
from runtime_compare import (
    RECORDER_KEYS,
    CallbackSequence,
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


def test_mock_order_preserves_skips_references_and_empty_tuples() -> None:
    (row,) = read_vectors(
        b'[{"args":[{}],"mock_results":[null,[],[{"$ref":1},null]],"random_seed":0}]'
    )
    assert row["mock_results"] == (None, Returns(()), Returns((TableRef(1), None)))
    assert packet(
        "T",
        b"x",
        row["args"],
        libraries=True,
        substitutes="one",
        mock_results=row["mock_results"],
        random_seed=0,
    ).endswith(b"D3\nP3\n-\n0\n2\nr1\nn\nJ0\n")
    with pytest.raises(ValueError, match="substitute"):
        packet("T", b"x", [], mock_results=(None,))
    with pytest.raises(ValueError, match="libraries"):
        packet("T", b"x", [], random_seed=1)
    with pytest.raises(ValueError, match="64"):
        packet("T", b"x", [], substitutes="one", mock_results=(None,) * 65)
    with pytest.raises(ValueError, match="64"):
        packet("T", b"x", [], substitutes="one", mock_results=(Returns((0,) * 65),))


@pytest.mark.parametrize(
    "field",
    [
        b'"globals":[]',
        b'"random_seed":null',
        b'"random_seed":true',
        b'"random_seed":-1',
        b'"random_seed":65536',
        b'"mock_results":null',
        b'"mock_results":[]',
        b'"mock_results":[1]',
        b'"mock_results":{}',
        b'"mock_results":[' + b",".join([b"null"] * 65) + b"]",
        b'"modules":null',
        b'"recorders":null',
        b'"recorders":{}',
        b'"recorders":{"io.open":null}',
        b'"recorders":{"io.open":{}}',
        b'"recorders":{"io.open":{"$input":"object"}}',
        b'"recorders":{"string.gsub":{"$returns":[]}}',
        b'"recorders":{"string.__index":{"$returns":[]}}',
        b'"recorders":{"table.insert":{"$returns":[]}}',
        b'"recorders":{"package.loaded":{"$returns":[]}}',
        b'"recorders":{"os.unknown":{"$sequence":[[1]]}}',
        b'"recorders":{"os.exit":{"$returns":[true]}}',
        b'"recorders":{"os.getenv":"unavailable"}',
        b'"recorders":{"io.popen":{"$input":"return-first"}}',
        b'"recorders":{"os.execute":{"$input":"environment"}}',
        b'"recorders":{"os.time":{"$returns":[]},"os.time":{"$returns":[]}}',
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
    item = ("os.time", Returns((1,)))
    with pytest.raises(ValueError, match="duplicate recorder"):
        Fixtures(recorders=(item, item))
    with pytest.raises(ValueError, match="1 to 64"):
        Fixtures(tuple((f"x{n}", None) for n in range(64)), recorders=(item,))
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


def test_recorders_require_an_explicit_policy_and_use_bounded_slots() -> None:
    (row,) = read_vectors(
        b'[{"args":[],"recorders":{"io.open":{"$returns":[null]},"os.time":{"$sequence":[[1],[2]]}}}]'
    )
    f = row["fixtures"]
    assert isinstance(f.recorders[1][1], CallbackSequence)
    assert packet("T", b"x", [], fixtures=f, substitutes="missing").endswith(
        b"D9\nL2\n5\nu1\nn\n1\nq2\n1\nd1\n1\nd2\n"
    )
    with pytest.raises(ValueError, match="explicit substitute"):
        packet("T", b"x", [], fixtures=f)
    for slot in ("string.trim", "table.find", "string.__mod"):
        only = Fixtures(recorders=((slot, Returns(())),))
        with pytest.raises(ValueError, match="require libraries"):
            packet("T", b"x", [], fixtures=only, substitutes="one")
        with pytest.raises(ValueError, match="explicit substitute"):
            packet("T", b"x", [], fixtures=only, libraries=True)


def test_recording_slot_ids_do_not_renumber_existing_inputs() -> None:
    for index, name in (
        (1, "os.time"),
        (5, "io.open"),
        (16, "table.clone"),
        (17, "os.getenv"),
        (26, "os.execute"),
        (27, "io.popen"),
    ):
        data = Fixtures(recorders=((name, Returns(())),))
        encoded = packet("T", b"x", [], libraries=True, substitutes="missing", fixtures=data)
        assert encoded.endswith(f"L1\n{index}\nu0\n".encode())
        with pytest.raises(ValueError, match="explicit substitute"):
            packet("T", b"x", [], libraries=True, fixtures=data)


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize(
        "profile",
        [
            "lua51",
            "lua52",
            "lua53",
            "lua54",
            "lua55",
            "lnum32",
            "lnum32-float",
            "luajit-v2.0",
            "luajit-fr1",
        ],
    )
    def test_simulated_stream_and_environment_calls(profile: str) -> None:
        (row,) = read_vectors(
            b'[{"args":[],"recorders":{"os.getenv":{"$returns":["fixture"]},'
            b'"os.execute":{"$returns":[null,"mock",7]},'
            b'"io.popen":{"$returns":[{"read":{"$sequence":[["one"],[null]]},'
            b'"close":{"$returns":[true]}}]}}}]'
        )

        def make(body: bytes, use: Fixtures | None = row["fixtures"]) -> bytes:
            return packet("T", body, [], fixtures=use, libraries=True, substitutes="missing")

        source = b"""
assert(os.getenv("EXAMPLE")=="fixture")
local a,b,c=os.execute("first")
assert(a==nil and b=="mock" and c==7)
local stream=io.popen("second")
assert(stream:read()=="one" and stream:read()==nil)
assert(stream:close())
return true
"""
        replies = run_guest(
            profile,
            [
                make(source),
                make(source),
                make(source.replace(b"first", b"another")),
                make(source.replace(b"second", b"another")),
                make(source.replace(b"EXAMPLE", b"OTHER")),
                make(b"return io.open"),
                make(b"return os.exit"),
                make(b"return os.getenv", None),
                make(b"return os.execute", None),
                make(b"return io.popen", None),
                make(b"return require('os')"),
            ],
        )
        assert list(map(outcome, replies)) == ["ok"] * 5 + ["blocked"] * 6
        assert compare(replies[0], replies[1]) == "behavior-match"
        for other in replies[2:5]:
            assert compare(replies[0], other) == "behavior-mismatch"

    @pytest.mark.parametrize(
        "profile",
        [
            "lua51",
            "lua52",
            "lua53",
            "lua54",
            "lua55",
            "lnum32",
            "lnum32-float",
            "luajit-v2.0",
            "luajit-fr1",
        ],
    )
    def test_recorders_accept_data_only_and_keep_unlisted_members_unavailable(profile: str) -> None:
        g = Fixtures(recorders=tuple((name, Returns((i,))) for i, name in enumerate(RECORDER_KEYS)))
        assertions = b"\n".join(
            (
                f"assert(('unit' % {{}})=={i})"
                if key == "string.__mod"
                else f"assert({key}()=={i})"
            ).encode()
            for i, key in enumerate(RECORDER_KEYS)
        )
        f = Fixtures(recorders=(("os.time", Returns((2,))), ("io.open", Returns((TableRef(1),)))))

        def make(text: bytes, use: Fixtures | None = f) -> bytes:
            return packet("T", text, [{}], fixtures=use, libraries=True, substitutes="missing")

        body = b"local t=...;assert(t==io.open('dummy'));t.x=os.time();return t.x"
        replies = run_guest(
            profile,
            [
                make(assertions, g),
                make(body),
                make(body.replace(b"dummy", b"other")),
                make(b"os.time=nil"),
                make(b"return"),
                make(b"return io.lines"),
                make(b"return package"),
                make(b"return os.date"),
                make(b"return require('io')"),
                make(b"return io", None),
                make(b"return io.open", None),
                make(b"return os", None),
            ],
        )
        assert list(map(outcome, replies)) == ["ok"] * 5 + ["blocked"] * 7
        assert compare(*replies[1:3]) == "behavior-mismatch"
        assert compare(*replies[3:5]) == "behavior-mismatch"

    @pytest.mark.parametrize(
        "profile",
        [
            "lua51",
            "lua52",
            "lua53",
            "lua54",
            "lua55",
            "lnum32",
            "lnum32-float",
            "luajit-v2.0",
            "luajit-fr1",
        ],
    )
    def test_nonstandard_library_members_are_recorded_and_guest_local(profile: str) -> None:
        f = Fixtures(
            recorders=(
                ("string.split", Returns((["a", "b"],))),
                ("string.trim", Returns(("a",))),
                ("string.__mod", Returns(("answer",))),
                ("table.find", Returns((2,))),
                ("table.clone", Returns((TableRef(1),))),
            )
        )

        def make(body: bytes, use: Fixtures | None = f) -> bytes:
            return packet("T", body, [], fixtures=use, libraries=True, substitutes="object")

        body = b"""
local t=('a,b'):split(',')
assert(t==string.split('a,b',',') and t[2]=='b')
assert((' a '):trim()=='a' and table.find(t,'b')==2)
assert(table.clone(t)==t and ('%s' % {'a'})=='answer')
assert(string.__mod==nil and 5%3==2 and ('abc'):upper()=='ABC')
return 1
"""
        replies = run_guest(
            profile,
            [
                make(body),
                make(body.replace(b":split(',')", b":split('/')")),
                make(b"string.match=nil; return ('abc'):trim()"),
                make(b"return ('abc'):trim()"),
                make(b"return getmetatable('x')"),
                make(b"return ('%s' % {})", None),
                make(b"assert(('abc').trim==nil and table.clone==nil and string.split==nil)", None),
            ],
        )
        assert list(map(outcome, replies)) == ["ok", "ok", "ok", "ok", "blocked", "error", "ok"]
        assert compare(*replies[:2]) == "behavior-mismatch"
        assert compare(*replies[2:4]) == "behavior-mismatch"

    def test_repeated_recording_simulated_input_and_confirmed_trace() -> None:
        raw, _ = execute(
            [str(ARTIFACTS / "x86_64" / "5.4" / "luac"), "-s", "-o", "-", "-"],
            b"""
local m=require('mock')
local file=io.open('dummy')
assert(file==m and m==require('mock'))
assert(os.time()==12 and os.time()==13)
file.n=file:read()
return file
""",
        )
        pair = prepare(raw, "main", module=True)
        plan = read_vectors(
            b'[{"args":[],"modules":{"mock":{"read":{"$returns":[1]}}},'
            b'"recorders":{"io.open":{"$returns":[{"$ref":1}]},"os.time":{"$sequence":[[12],[13]]}}}]'
        )
        result = evaluate(pair, plan, samples=3, substitutes="missing", libraries=True)
        assert result["grade"] == "behavior-match"
        assert result["vectors"][0]["fixtures"] == {
            "globals": 0,
            "modules": 1,
            "recorders": ["io.open", "os.time"],
        }
        assert line_report(load(raw), "main", pair, plan, result)["trials"][0]["accepted"]

    @pytest.mark.parametrize(
        "profile",
        [
            "lua51",
            "lua52",
            "lua53",
            "lua54",
            "lua55",
            "lnum32",
            "lnum32-float",
            "luajit-fr1",
            "luajit-v2.0",
        ],
    )
    def test_guest_records_transitions_and_deterministic_draws(profile: str) -> None:
        source = b"""
local obj=require("example")
local a,b,c=obj:get()
assert(a==1 and b==false and c==nil)
assert(obj.next()==4)
assert(select("#",obj.next())==0)
assert(obj:finish()==nil)
assert(obj.next()==1)
return 42
"""
        recipe = (Returns((1, False, None)), Returns((4,)), Returns(()), Returns((None,)))

        def random(draws: int, seed: int) -> bytes:
            return packet(
                "T",
                b"assert(math.randomseed==nil);" + b"math.random(1,100); " * draws + b"return 42",
                [],
                libraries=True,
                random_seed=seed,
            )

        good, first, again, extra, none, unknown, other = run_guest(
            profile,
            [
                packet("T", source, [], libraries=True, substitutes="one", mock_results=recipe),
                random(1, 7),
                random(1, 7),
                random(2, 7),
                packet("T", b"return math.random", [], libraries=True),
                packet("T", b"return io", [], substitutes="one", mock_results=recipe),
                packet(
                    "T",
                    b"local t=...;return t(), t()",
                    [{"wrong": False}],
                    substitutes="one",
                    mock_results=recipe,
                ),
            ],
        )
        assert list(map(outcome, [good, first, again, extra, none, unknown, other])) == [
            "ok",
            "ok",
            "ok",
            "ok",
            "ok",
            "blocked",
            "error",
        ]
        assert compare(first, again) == "behavior-match"
        assert compare(first, extra) == "behavior-mismatch"
        assert b"1:n" in none.output

    def test_shared_mock_data_persists_in_every_call_and_trace() -> None:
        lua = ARTIFACTS / "x86_64" / "5.4" / "luac"
        text = b"local t=...;local v=service.next();v.n=math.random(4,7);return v==t and v.n"
        raw, _ = execute([str(lua), "-s", "-o", "-", "-"], text)
        pair = prepare(raw, "main", module=True)
        plan = read_vectors(b'[{"args":[{}],"mock_results":[[{"$ref":1}]],"random_seed":11}]')
        result = evaluate(pair, plan, samples=2, substitutes="object", libraries=True)
        assert result["grade"] == "behavior-match"
        assert (
            result["vectors"][0]["mock_results"] == 1 and result["vectors"][0]["random_seed"] == 11
        )
        assert line_report(load(raw), "main", pair, plan, result)["trials"][0]["accepted"]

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
