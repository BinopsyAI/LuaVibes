"""Partial observations stay useful when a later call fails or exports a closure."""

from __future__ import annotations

import os

import pytest
from check_runtime import assessment
from runtime_compare import compare, execute_pairs, packet
from runtime_vm import Reply


@pytest.mark.parametrize(
    ("a", "b", "grade"),
    [
        (b"1:i1|0:;?", b"1:i2|0:;?", "behavior-mismatch"),
        (b"1:i1|0:;?", b"?", "behavior-mismatch"),
        (b"1:i1|0:;?", b"1:i1|0:;0:", "inconclusive"),
        (b"1:i1|0:;1:t", b"1:i1|0:;1:f", "behavior-mismatch"),
        (b"1:i1|0:;1:t", b"1:i1|0:;1:t", "inconclusive"),
    ],
)
def test_completed_calls_are_visible_even_when_final_state_is_missing(
    a: bytes, b: bytes, grade: str
) -> None:
    first = Reply(0, b"error|other|" + a)
    second = Reply(0, b"error|index|" + b)
    report = assessment([(first, second)] * 3)
    assert report["grade"] == grade
    assert report["original"][0]["failed_call"] == 2
    assert report["original"][0]["return_counts"] == [1]


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def test_kvm_observes_changes_to_shared_state() -> None:
        cases = [
            (b"math.marker=1", b"math.marker=2"),
            (b"math.mininteger=math.mininteger+0.0", b""),
            (b"math.abs=nil", b"math.ceil=nil"),
            (b"rawset(table,1,t)", b"rawset(table,1,{})"),
            (b"local u={};saved=u;u.n=1", b"local u={};saved=u;u.n=2"),
            (b"local u={};proxy.saved=u;u.n=1", b"local u={};proxy.saved=u;u.n=2"),
            (b"string.marker=1;error()", b"string.marker=2;error()"),
            (b"return 0.0/0.0", b"return -(0.0/0.0)"),
            (b"return function() end", b"return true"),
            (b"return function() end", b"error('no')"),
        ]

        def side(body: bytes) -> bytes:
            return packet(
                "S",
                b"return function(t) " + body + b" end",
                [{}],
                libraries=True,
                substitutes="nil",
            )

        tests = [(side(a), side(b)) for a, b in cases]
        tests.append((side(b"math.z=1; math.x=t"), side(b"math.x=t; math.z=1")))
        tests.append((side(b"math.x=t;math.x=nil"), side(b"")))
        results = execute_pairs("lua54", tests)
        assert [compare(a, b) for a, b in results] == ["behavior-mismatch"] * len(cases) + [
            "behavior-match"
        ] * 2

    def test_kvm_error_after_returned_tuple() -> None:
        def side(value: bytes) -> bytes:
            return packet(
                "S",
                b"return function(t) if t.done then error('stop') end "
                b"t.done=true; return nil," + value + b",nil end",
                [{}],
                repeats=2,
                libraries=True,
            )

        first, second = side(b"1"), side(b"2")
        results = execute_pairs("lua54", [(first, second)] * 2)
        report = assessment(results)
        assert report["grade"] == "behavior-mismatch"
        assert report["original"][0]["return_counts"] == [3]
        assert report["reconstructed"][1]["failed_call"] == 2


def test_response_limit_is_distinct_from_execution_limit() -> None:
    for code, grade, reason in (
        (302, "unsupported", "observation-limit"),
        (301, "timeout", "execution-limit"),
        (152, "timeout", "execution-limit"),
    ):
        report = assessment([(Reply(code, b""), Reply(0, b"ok|0:|0:"))] * 2)
        assert (report["grade"], report["reason"]) == (grade, reason)


def test_maximum_replies_fit_one_serial_transfer() -> None:
    from runtime_vm import MAX_BATCH, MAX_OUTPUT, MAX_RESPONSE

    assert MAX_BATCH >= 2
    assert 64 + (64 + MAX_RESPONSE) * MAX_BATCH <= MAX_OUTPUT


def test_comparison_reconciles_pairs_in_bounded_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    import check_runtime
    from runtime_compare import Pair

    pair = Pair("lua54", b"\x1bfixture", b"return function(x) return x end")
    plan = [dict(args=[v], captures=[], calls=1) for v in range(107)]
    trace = []
    monkeypatch.setattr(check_runtime, "MAX_BATCH", 19)
    monkeypatch.setattr(check_runtime, "check_transport", lambda _: None)

    def stub(profile: str, items: list[tuple[bytes, bytes]]) -> list[tuple[Reply, Reply]]:
        assert 0 < len(items) <= 9
        trace.append(items[0][0][:1])

        def reply(data: bytes) -> Reply:
            return Reply(0, b"ok|1:" + data.splitlines()[-1] + b"|0:")

        return [(reply(a), reply(b)) for a, b in items]

    monkeypatch.setattr(check_runtime, "execute_pairs", stub)
    report = check_runtime.evaluate(pair, plan)
    assert report["grade"] == "behavior-match"
    assert [v["index"] for v in report["vectors"]] == list(range(107))
    assert trace == [b"B", b"S", b"B"] * 12
