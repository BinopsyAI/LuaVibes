"""Observe explicitly selected returned closures in the disposable guest."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
from check_runtime import assessment, evaluate, read_vectors
from runtime_compare import Input, Invocation, TableRef, outcome, packet, prepare
from runtime_coverage import line_report
from runtime_vm import run_guest
from targets import ARTIFACTS
from validate import execute

from luavibes import listing, load


def test_invocation_wire_order_and_shared_tables() -> None:
    (row,) = read_vectors(
        b'[{"args":[{}],"invoke":[{"result":2,"path":["run",4],"args":[{"$ref":1},null]},'
        b'{"args":[]}]}]'
    )
    calls = (Invocation((TableRef(1), None), 2, ("run", 4)), Invocation(()))
    assert row["invoke"] == calls
    wire = packet("S", b"x", row["args"], substitutes="nil", invoke=calls)
    assert wire.endswith(b"O 0 1 0 0\nD0\nV2\n2 2 2\ns72756e\nd4\nr1\nn\n1 0 0\n")
    with pytest.raises(ValueError, match="table reference"):
        packet("S", b"x", [], invoke=calls)
    with pytest.raises(ValueError, match="single test call"):
        packet("S", b"x", [{}], repeats=2, invoke=calls)
    with pytest.raises(ValueError, match="single test call"):
        packet("C", b"x", [{}], invoke=calls)


@pytest.mark.parametrize(
    "request_bytes",
    [
        b'{"args":[],"invoke":[]}',
        b'{"args":[],"invoke":"first"}',
        b'{"args":[],"calls":2,"invoke":[{"args":[]}]}',
        b'{"args":[],"invoke":[' + b",".join([b'{"args":[]}'] * 65) + b"]}",
        b'{"args":[],"invoke":[{"arg":[]}]}',
        b'{"args":[],"invoke":[{"args":[],"path":{}}]}',
        b'{"args":[],"invoke":[{"args":[],"path":[1,2,3,4,5]}]}',
        b'{"args":[],"invoke":[{"args":[],"path":[false]}]}',
        b'{"args":[],"invoke":[{"args":[],"result":true}]}',
        b'{"args":[],"invoke":[{"args":[],"result":0}]}',
        b'{"args":[],"invoke":[{"args":[],"result":257}]}',
    ],
)
def test_bad_invocation_plan(request_bytes: bytes) -> None:
    with pytest.raises(ValueError):
        read_vectors(b"[" + request_bytes + b"]")


def test_invocation_limits() -> None:
    with pytest.raises(ValueError, match="64"):
        Invocation((1,) * 65)
    with pytest.raises(ValueError, match="invocation data"):
        packet("S", b"x", [], invoke=(Invocation((b"x" * 8192,) * 64),))


def test_final_call_can_reuse_the_last_permitted_prior_result() -> None:
    source = b'{"args":[],"invoke":[' + b'{"args":[]},' * 63
    (row,) = read_vectors(b"[" + source + b'{"from_call":63,"args":[]}]}]')
    assert packet("T", b"x", [], invoke=row["invoke"]).endswith(b"R 63 1 0 0\n")
    with pytest.raises(ValueError, match="earlier invocation"):
        read_vectors(b"[" + source + b'{"from_call":64,"args":[]}]}]')


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "lnum32", "luajit-v2.0", "luajit-fr1"])
    def test_many_callbacks_keep_the_budget_and_last_result(profile: str) -> None:
        body = """local t = {}
        for i=1,64 do
          local key=i
          t[i]=function(v)
            if key==64 then LAST end
            return key, v
          end
        end
        return t"""
        calls = tuple(Invocation((False,), path=(i,)) for i in range(1, 65))

        def case(last: str, length: int = 64) -> bytes:
            return packet("T", body.replace("LAST", last).encode(), [], invoke=calls[:length])

        ordinary, control, partial, changed, limited, late = run_guest(
            profile,
            [
                case("return key,v"),
                case("return key,v"),
                case("return key,v", 63),
                case("return key,v,nil"),
                case("while true do end"),
                case("return unknown()"),
            ],
        )
        assert [outcome(r) for r in (ordinary, control, partial, changed, limited, late)] == [
            "ok",
            "ok",
            "opaque",
            "ok",
            "timeout",
            "blocked",
        ]
        report = assessment([(ordinary, control)])
        assert report["grade"] == "behavior-match"
        assert report["original"][0]["return_counts"] == [1] + [2] * 64
        assert assessment([(ordinary, changed)])["grade"] == "behavior-mismatch"

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "lnum32", "luajit-v2.0", "luajit-fr1"])
    def test_guest_observes_exports_and_rejects_incomplete_runs(profile: str) -> None:
        def make(
            body: str,
            calls: tuple[Invocation, ...] = (Invocation(()),),
            args: tuple[object, ...] = (),
        ) -> bytes:
            script = ("return function(a) " + body + " end").encode()
            return packet("S", script, list(args), invoke=calls, libraries=True)

        add = Invocation((3,), 2, ("f",))
        counter = "local t={v=0}; t.f=function(n) t.v=t.v+n; return n,nil end; return nil,t"
        plans = [
            make(counter, (add, add)),
            make(counter.replace("t.v+n", "n"), (add, add)),
            make("return function() end, function() end"),
            make("local f=function() end; return f,f"),
            make("return {f=function() return 1 end}"),
            make("return function() return os.time() end"),
            make("return function() while true do end end"),
            make("return function() return function() end end"),
            make("return function() return a end", (Invocation(()),), (Input.RETURN_TRUE,)),
            make("return a", (Invocation(()),), (Input.RETURN_TRUE,)),
            make("return type"),
            make("return tostring"),
            make("return function() return nil end", ()),
            make("return function() error('stopped') end"),
            make("return function() return 1 end"),
            make("return function() return 1,nil end"),
        ]
        seen = run_guest(profile, plans)
        assert [outcome(r) for r in seen] == [
            "ok",
            "ok",
            "opaque",
            "ok",
            "unavailable",
            "blocked",
            "timeout",
            "opaque",
            "ok",
            "unavailable",
            "unavailable",
            "unavailable",
            "unsupported",
            "error",
            "ok",
            "ok",
        ]
        assert assessment([(seen[0], seen[1])])["grade"] == "behavior-mismatch"
        assert assessment([(seen[2], seen[2])])["reason"] == "unobserved-callback"
        assert assessment([(seen[7], seen[7])])["grade"] == "inconclusive"
        assert assessment([(seen[13], seen[13])])["original"][0]["failed_call"] == 2
        assert assessment([(seen[14], seen[15])])["grade"] == "behavior-mismatch"

    @pytest.mark.parametrize("profile", ["lua54", "luajit-v2.0"])
    def test_later_calls_cannot_hide_prior_results(profile: str) -> None:
        def plan(text: str) -> bytes:
            return packet(
                "T",
                text.encode(),
                [],
                libraries=True,
                invoke=(Invocation(()), Invocation((), 2)),
            )

        snippets = [
            "local t={}; return function() return t end, function() t.x=N end",
            "local t={}; return function() return t end, function() t.x=N; error('stop') end",
            "return function() return N end",
        ]
        replies = run_guest(profile, [plan(t.replace("N", n)) for t in snippets for n in "12"])
        for i, cause in enumerate(
            ["return-or-state", "effects-before-error", "different-completed-calls"]
        ):
            row = assessment([(replies[2 * i], replies[2 * i + 1])])
            assert row["grade"] == "behavior-mismatch" and row["reason"] == cause
        missing = assessment([(replies[-1], replies[-1])])
        assert missing["grade"] == "unsupported" and missing["reason"] == "unavailable-invocation"
        assert missing["original"][0]["unavailable_call"] == 3
        assert missing["original"][0]["return_counts"] == [1, 1]

    def test_compiled_module_invocations_and_traces() -> None:
        luac = ARTIFACTS / "x86_64" / "5.4" / "luac"
        text = b"local n=0; return function(x) n=n+x; return n,nil end"
        raw, _ = execute([str(luac), "-s", "-o", "-", "-"], text)
        pair = prepare(raw, "main", module=True)
        vectors = read_vectors(b'[{"args":[],"invoke":[{"args":[1]},{"args":[2]}]}]')
        result = evaluate(pair, vectors, samples=2)
        row = result["vectors"][0]
        assert row["grade"] == "behavior-match" and row["invocations"] == 2
        assert row["original"][0]["return_counts"] == [1, 2, 2]
        chunk = load(raw)
        trace = line_report(chunk, "main", pair, vectors, result)
        assert trace["trials"][0]["accepted"]
        assert max(trace["trials"][0]["pcs"]) <= len(listing(chunk)["functions"][0]["instructions"])
        altered = replace(pair, source=b"return function(x) return x,nil end")
        assert evaluate(altered, vectors, samples=2)["grade"] == "behavior-mismatch"
