"""Bounded observation of registered callbacks and nested returned closures."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
from check_runtime import assessment, evaluate, read_vectors
from pattern_compilers import Compiler
from runtime_compare import Input, Invocation, Pair, compare, outcome, packet, prepare, recompile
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


def test_select_table_supplied_before_the_plan() -> None:
    (row,) = read_vectors(
        b'[{"args":[{"sub":{}}],"invoke":[{"input_table":2,"path":["run"],"args":[]}]}]'
    )
    assert row["invoke"] == (Invocation((), path=("run",), input_table=2),)
    assert packet("T", b"x", row["args"], invoke=row["invoke"]).endswith(
        b"V1\nT 2 1 1 0\ns72756e\n"
    )
    with pytest.raises(ValueError, match="before invoke"):
        packet("T", b"x", [{}], invoke=(Invocation(({},)), *row["invoke"]))
    actions = (Invocation((), path=(1,), input_table=1),) * 15
    assert b"V15\n" in packet("T", b"x", [{}], invoke=actions)
    full = actions * 4 + actions[:4]
    assert b"V64\n" in packet("T", b"x", [{}], invoke=full)
    with pytest.raises(ValueError, match="64"):
        packet("T", b"x", [{}], invoke=full + actions[:1])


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
        b'"input_table":null,"path":[1]',
        b'"input_table":true,"path":[1]',
        b'"input_table":0,"path":[1]',
        b'"input_table":2049,"path":[1]',
        b'"input_table":1',
        b'"input_table":1,"path":["f"],"event":1',
        b'"input_table":1,"path":["f"],"result":1',
        b'"input_table":1,"path":["f"],"argument":1',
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


def test_unencoded_results_only_disprove_known_differences() -> None:
    early = Reply(0, b"unsupported-result|1|")
    nested = Reply(0, b"unsupported-result|2|1:i1")
    for peer, verdict in [
        (Reply(0, b"error|other|1:i1;?"), "behavior-mismatch"),
        (Reply(0, b"error|other|?"), "behavior-mismatch"),
        (Reply(0, b"error|other|1:i1;2:n,n;?"), "unsupported"),
        (Reply(0, b"ok|1:i1;1:n"), "behavior-mismatch"),
        (Reply(0, b"ok|1:i1;2:n,n"), "unsupported"),
        (Reply(0, b"unsupported-result|1|1:i1"), "behavior-mismatch"),
        (Reply(0, b"unsupported-result|2|1:i1"), "unsupported"),
        (Reply(0, b"unavailable|1:i1"), "unsupported"),
        (early, "unsupported"),
    ]:
        assert compare(nested, peer) == compare(peer, nested) == verdict
    assert outcome(Reply(0, b"unsupported-result|x|")) == "invalid"
    assert assessment([(nested, nested)])["original"][0]["unencoded_result"] == {
        "call": 2,
        "count": 2,
    }


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "lnum32", "luajit-v2.0", "luajit-fr1"])
    def test_input_callbacks_and_long_plans(profile: str) -> None:
        install = b"local t=...;for i=1,15 do local k=i; t[i]=function(v) return k+v,nil end end;return true"
        actions = tuple(Invocation((7,), path=(i,), input_table=1) for i in range(1, 16))

        def run(text: bytes, calls: tuple[Invocation, ...]) -> bytes:
            return packet("T", text, [{}], invoke=calls)

        result = run_guest(
            profile,
            [
                run(install, actions),
                run(install, actions[:-1]),
                run(install.replace(b"k+v", b"k-v"), actions),
                run(b"local t=...;t[1]=function() while true do end end", actions),
                run(b"local t=...;t[1]=function() t[1]=nil end", actions[:1] * 2),
                run(
                    b"local t=...;t[1]=function() t[1]=function()return 2 end end", actions[:1] * 2
                ),
            ],
        )
        assert list(map(outcome, result)) == ["ok", "opaque", "ok", "timeout", "unavailable", "ok"]
        assert compare(result[0], result[2]) == "behavior-mismatch"
        assert (
            assessment([(result[0], result[0])])["original"][0]["return_counts"] == [1] + [2] * 15
        )
        assert compare(result[1], result[1]) == "inconclusive"

    @pytest.mark.parametrize("profile", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
    def test_nested_registered_closures_in_stripped_dumps(profile: str) -> None:
        body = "local save=...;save(function() return function(x) return x+1 end end)"
        raw = Compiler("luajit", profile, "strip").dump(body)
        pair = Pair(profile, raw, body.encode(), module=True)
        plan = (Invocation((), event=1), Invocation((2,), from_call=1))
        args = [Input.RETURN_TRUE]
        packets = [*pair.packets(args, invoke=plan), recompile(pair).packets(args, invoke=plan)[1]]
        results = run_guest(profile, packets)
        assert all(outcome(r) == "ok" for r in results) and len(set(results)) == 1

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "luajit-v2.0", "luajit-fr1"])
    def test_detached_event_path_and_unrepresentable_return(profile: str) -> None:
        packets = []
        for n in (1, 2):
            code = f"local save=...;local t={{n=0}};local x={{child=t}};t.run=function() t.n={n} end;save(x);x.child=nil"
            call = Invocation((), 1, ("child", "run"), event=1)
            packets.append(packet("T", code.encode(), [Input.RETURN_TRUE], invoke=(call,)))
        for stmt in ["return {[{}]=1}", "error('stop')", "return {},1", "return {}"]:
            text = f"return function() {stmt} end"
            packets.append(packet("T", text.encode(), [], libraries=True, invoke=(Invocation(()),)))
        a, b, c, d, e, f = run_guest(profile, packets)
        assert outcome(a) == outcome(b) == "ok" and compare(a, b) == "behavior-mismatch"
        assert compare(c, d) == compare(c, e) == "behavior-mismatch"
        assert compare(c, c) == compare(c, f) == "unsupported"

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
