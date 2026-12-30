"""Check native instruction events and their association with unmodified results."""

from __future__ import annotations

import os
from typing import Any

import pytest
import runtime_coverage
from check_runtime import read_vectors
from runtime_compare import Input, Pair, fingerprint, prepare
from runtime_coverage import events, line_report
from runtime_vm import Reply

from luavibes import listing, load
from luavibes.errors import LuaError


@pytest.mark.parametrize(
    "data",
    [
        b"pc|1,2,4|ok|1:i1",
        b"pc|0|ok|1:i1",
        b"pc|3,1|ok|1:i1",
        b"pc|2,2|ok|1:i1",
        b"pc|2,-1|ok|1:i1",
        b"pc|1,|ok",
        b"pc|1000000000000000000|ok",
        b"ok|1:i1|0:",
    ],
)
def test_line_records_refuse_invalid_pcs(data: bytes) -> None:
    with pytest.raises(ValueError):
        events(Reply(0, data), 3)


def test_unobserved_stop_has_no_pc() -> None:
    assert events(Reply(301, b""), 12) == ([], Reply(301, b""))
    assert events(Reply(0, b"pc||blocked"), 12) == ([], Reply(0, b"blocked"))
    assert events(Reply(0, b"pc|1,3|ok|0:|0:"), 3) == ([1, 3], Reply(0, b"ok|0:|0:"))


def test_reject_wrong_mode_and_missing_capture_inputs() -> None:
    with pytest.raises(ValueError, match="synthetic value"):
        Pair("lua54", b"\x1b", b"return 1", 1).packets([])
    with pytest.raises(ValueError, match="substitute"):
        Pair("lua54", b"\x1b", b"return 1").packets([], substitutes="unknown")
    with pytest.raises(ValueError, match="repeat"):
        Pair("lua54", b"\x1b", b"return 1", module=True).packets([], repeats=2)


def test_line_replay_must_preserve_all_original_results(
    fixtures: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = (fixtures / "dialects/luajit-v2.1-strip.luac").read_bytes()
    chunk = load(raw)
    with pytest.raises(LuaError, match="explicitly"):
        prepare(raw, "main")
    with pytest.raises(LuaError, match="explicitly"):
        prepare(raw, "0_1", module=True)
    pair = prepare(raw, "0_1", allow_captures=True)

    def simulate(profile: str, packets: list[bytes]) -> list[Reply]:
        assert all(blob.startswith(b"I\n") for blob in packets)
        return [Reply(0, b"pc|1|ok|0:|0:"), Reply(0, b"pc|2|ok|0:|0:")]

    monkeypatch.setattr(runtime_coverage, "run_guest", simulate)
    exact = dict(status="ok", sha256=fingerprint(Reply(0, b"ok|0:|0:")))
    changed = dict(status="ok", sha256=fingerprint(Reply(0, b"ok|1:n|0:")))
    results = dict(
        libraries=False,
        vectors=[
            dict(index=0, original=[exact, exact]),
            dict(index=1, original=[exact, changed]),
        ],
    )
    params = [dict(args=[], captures=[None] * pair.capture_count, calls=1)] * 2
    report = line_report(chunk, "0_1", pair, params, results)
    assert report["observed"] == 1
    assert report["trials"] == [
        dict(index=0, accepted=True, pcs=[1]),
        dict(index=1, accepted=False, pcs=[]),
    ]
    ops = listing(chunk, function="main.1", children=False)["functions"][0]["instructions"]
    assert len(ops) == len(report["instructions"])
    for op, row in zip(ops, report["instructions"], strict=True):
        assert row["pc"] == op["pc"] and row["offset"] == op["offset"]
        assert row["opcode"] == op["name"] and row["line_event"] == (row["pc"] == 1)


def test_only_matching_windows_supply_trace_evidence(
    fixtures: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = (fixtures / "dialects/luajit-v2.1-strip.luac").read_bytes()
    pair = prepare(raw, "0_1", allow_captures=True)
    code = load(pair.original).main.code
    end = len(code)
    assert end > 2
    runs = iter(
        [
            b"pc|2|limit",
            b"pc|1|ok|0:|0:",
            f"pc|{end}|ok|1:n|0:".encode(),
        ]
    )

    def simulate(profile: str, packets: list[bytes]) -> list[Reply]:
        assert len(packets) == 1
        return [Reply(0, next(runs))]

    monkeypatch.setattr(runtime_coverage, "run_guest", simulate)
    record = dict(status="ok", sha256=fingerprint(Reply(0, b"ok|0:|0:")))
    result = dict(libraries=False, vectors=[dict(index=0, original=[record, record])])
    vector = dict(args=[], captures=[None] * pair.capture_count, calls=1)
    report = line_report(load(raw), "0_1", pair, [vector], result)
    trial = report["trials"][0]
    assert trial["full_status"] == "timeout"
    assert trial["accepted"] and trial["pcs"] == [1] and report["observed"] == 1
    assert [part["accepted"] for part in trial["windows"]] == [True, False]
    assert len({part["marked_sha256"] for part in trial["windows"]}) == 2


def test_retries_only_subdivide_timed_out_intervals(
    fixtures: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = (fixtures / "dialects/luajit-v2.1-strip.luac").read_bytes()
    pair = prepare(raw, "0_1", allow_captures=True)
    assert len(load(pair.original).main.code) == 5
    # Vectors have different reasons for stopping. The first succeeds on
    # shorter intervals. The second differs in a half and the third has
    # inconsistent ordinary observations, so neither gets another retry.
    done, diff = b"ok|0:|0:", b"ok|1:n|0:"
    runs = iter(
        [
            [b"pc|3|limit", b"pc|3|limit", b"pc|4|limit"],
            [b"pc|2|limit", b"pc|1|" + diff],
            [b"pc|5|" + done, b"pc|4|blocked"],
            [b"pc|1|limit"],
            [b"pc|3|" + done],
            [b"pc|1|" + done],
            [b"pc|2|" + diff],
        ]
    )

    def simulate(profile: str, packets: list[bytes]) -> list[Reply]:
        batch = next(runs)
        assert len(packets) == len(batch)
        return [Reply(0, value) for value in batch]

    monkeypatch.setattr(runtime_coverage, "run_guest", simulate)
    agreed = dict(status="ok", sha256=fingerprint(Reply(0, done)))
    changed = dict(status="ok", sha256=fingerprint(Reply(0, diff)))
    result = dict(
        libraries=False,
        vectors=[
            dict(index=i, original=[agreed, other])
            for i, other in enumerate((agreed, agreed, changed))
        ],
    )
    vectors = [dict(args=[v], captures=[None] * pair.capture_count, calls=1) for v in range(3)]
    report = line_report(load(raw), "main.1", pair, vectors, result)
    a, b, c = report["trials"]
    assert a["pcs"] == [1, 3, 5] and a["accepted"]
    assert [x["depth"] for x in a["windows"]] == [1, 1, 2, 2, 3, 3]
    assert [x["observed"] for x in a["windows"]] == [0, 1, 0, 1, 1, 0]
    assert not b["pcs"] and not b["accepted"] and len(b["windows"]) == 2
    assert not c["pcs"] and "windows" not in c
    assert c["full_status"] == "timeout" and c["retry_skipped"] == "unconfirmed-original"
    assert report["observed"] == 3 and next(runs, None) is None


def test_window_that_exceeds_the_packet_limit_is_reported(
    fixtures: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = (fixtures / "dialects/luajit-v2.1-strip.luac").read_bytes()
    pair = prepare(raw, "0_1", allow_captures=True)
    full = runtime_coverage.with_pc_lines(pair.original)
    launches = []

    def mark(data: bytes, *, window: tuple[int, int] | None = None) -> bytes:
        # Only the original full copy can fit. Neither synthetic oversized
        # copy is sent to a guest, even when there are no eligible vectors.
        return full if window is None else full + bytes(runtime_coverage.MAX_PACKET)

    def simulate(profile: str, packets: list[bytes]) -> list[Reply]:
        launches.append(len(packets))
        return [Reply(0, b"pc|2|limit")]

    monkeypatch.setattr(runtime_coverage, "run_guest", simulate)
    monkeypatch.setattr(runtime_coverage, "with_pc_lines", mark)
    record = dict(status="ok", sha256=fingerprint(Reply(0, b"ok|0:|0:")))
    result = dict(libraries=False, vectors=[dict(index=0, original=[record])])
    vector = dict(args=[], captures=[None] * pair.capture_count, calls=1)
    trial = line_report(load(raw), "main.1", pair, [vector], result)["trials"][0]
    assert launches == [1] and not trial["accepted"] and not trial["pcs"]
    assert [w["status"] for w in trial["windows"]] == ["packet-limit"] * 2


def test_position_retries_are_bounded(fixtures: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = (fixtures / "dialects/luajit-v2.1-strip.luac").read_bytes()
    chunk = load(raw)
    target = max(chunk.main.walk(), key=lambda item: len(item[1].code))[0]
    pair = prepare(raw, target, module=target == "main", allow_captures=True)
    count = 0

    def simulate(profile: str, packets: list[bytes]) -> list[Reply]:
        nonlocal count
        count += 1
        return [Reply(0, b"pc||limit")]

    monkeypatch.setattr(runtime_coverage, "run_guest", simulate)
    record = dict(status="ok", sha256=fingerprint(Reply(0, b"ok|0:|0:")))
    result = dict(libraries=False, vectors=[dict(index=0, original=[record])])
    vector = dict(args=[], captures=[None] * pair.capture_count, calls=1)
    trial = line_report(chunk, target, pair, [vector], result)["trials"][0]
    assert not trial["accepted"] and not trial["pcs"]
    assert 1 < count <= 15
    if len(load(pair.original).main.code) >= 8:
        assert count == 15
    assert len(trial["windows"]) == count - 1
    assert all(not w["observed"] and 1 <= w["depth"] <= 3 for w in trial["windows"])


if os.environ.get("LUAVIBES_TEST_KVM") == "1":
    from check_runtime import evaluate
    from runtime_engines import compiler_path
    from validate import execute

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "lua55"])
    def test_real_events_cross_conditional_paths(profile: str) -> None:
        data = execute(
            [str(compiler_path(profile)), "-s", "-o", "-", "-"],
            b"return function(x, y) if x then return y*3 else return y+1 end end",
        )[0]
        pair = prepare(data, "main.0")
        vectors = read_vectors(b"[[true,4],[false,4]]")
        results = evaluate(pair, vectors, samples=2)
        assert results["grade"] == "behavior-match"
        evidence = line_report(load(data), "main.0", pair, vectors, results)
        a, b = evidence["trials"]
        assert a["accepted"] and b["accepted"] and set(a["pcs"]) != set(b["pcs"])
        assert set(a["pcs"]) & set(b["pcs"])
        assert any(row["source_anchors"] and row["line_event"] for row in evidence["instructions"])

    def test_argument_remains_shared_across_recorded_calls() -> None:
        from runtime_compare import compare, execute_pairs, packet

        data = [Input.RETURN_NIL, {"x": 1}]
        a = packet("S", b"return function(f,t) f(t) f(t) end", data)
        b = packet("S", b"return function(f,t) f(t) f({x=1}) end", data)
        left, right = execute_pairs("lua54", [(a, b)])[0]
        assert compare(left, right) == "behavior-mismatch"


@pytest.mark.parametrize(
    ("left", "right", "grade", "reason"),
    [
        (b"error|call|1:i2", b"error|call|1:i3", "behavior-mismatch", "effects-before-error"),
        (b"error|index|?", b"error|call|0:", "inconclusive", "both-raised"),
        (b"error|index|1:i3", b"error|call|1:i3", "inconclusive", "both-raised"),
        (
            b"opaque|2:opaque1,i5",
            b"opaque|2:opaque1,i8",
            "behavior-mismatch",
            "different-visible-fields",
        ),
        (b"opaque|1:opaque1", b"opaque|1:opaque1", "inconclusive", "unobserved-callback"),
    ],
)
def test_partial_observations_can_disprove_but_not_prove_a_match(
    left: bytes, right: bytes, grade: str, reason: str
) -> None:
    from check_runtime import assessment

    result = assessment([(Reply(0, left), Reply(0, right))] * 3)
    assert (result["grade"], result["reason"]) == (grade, reason)


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def test_error_tags_ignore_operand_names() -> None:
        from runtime_compare import packet, run_guest

        code = [
            b"local index=true return #index",
            b"local x=true return #x",
            b"local compare={} return compare()",
        ]
        rows = run_guest(
            "lua54", [packet("S", b"return function() " + v + b" end", []) for v in code]
        )
        assert [r.output.split(b"|")[1] for r in rows] == [b"length", b"length", b"call"]

    def test_effects_survive_errors_and_opaque_exports() -> None:
        from runtime_compare import compare, execute_pairs, packet

        cases = [
            (b"unknown.action(1); return arg.x", b"unknown.action(2); return arg.x"),
            (b"return {run=function() end, n=3}", b"return {run=function() end, n=4}"),
        ]

        def make(src: bytes) -> bytes:
            return packet("T", b"local arg=nil; " + src, [], substitutes="one")

        replies = execute_pairs("lua54", [(make(a), make(b)) for a, b in cases])
        assert [compare(a, b) for a, b in replies] == ["behavior-mismatch", "behavior-mismatch"]


def test_dump_replay_refuses_incompatible_writer() -> None:
    from runtime_compare import recompile

    p = Pair("luajit-fr1", b"", b"")
    with pytest.raises(ValueError, match="dump version"):
        recompile(p, "luajit-2.0-2024-01-fr1")
    with pytest.raises(ValueError, match="frame layout"):
        recompile(p, "luajit-2024-01-fr2")
    with pytest.raises(ValueError, match="unknown"):
        recompile(p, "arbitrary-executable")


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def test_dump_replay_preserves_capture_factory() -> None:
        from runtime_compare import recompile

        blob = execute(
            [str(compiler_path("lua54")), "-s", "-o", "-", "-"],
            b"local x=0;return function(v) x=x+v;return x end",
        )[0]
        pair = prepare(blob, "main.0", allow_captures=True)
        copy = recompile(pair)
        assert copy.original == pair.original and copy.source.startswith(b"\x1bLua")
        with pytest.raises(ValueError, match="source pair"):
            recompile(copy)
        cases = read_vectors(b'[{"args":[3],"captures":[2],"calls":3}]')
        assert evaluate(copy, cases, samples=2)["grade"] == "behavior-match"

    def test_luajit_dump_replay_keeps_resident_difference_visible() -> None:
        from pattern_compilers import Compiler
        from runtime_compare import compare, execute_pairs, packet, recompile

        # The same expression has a different sparse border when run
        # straight from source and when loaded from a serialized template.
        src = "return function(a,b,p,q) local t={'left',a,'right',b,p(),q()};return #t end"
        chunk = Compiler("luajit", "luajit-fr1", "strip").dump(src)
        p = prepare(chunk, "main.0")
        # Use the authored expression directly to test the measurement
        # independently from any improvements in the recovered spelling.
        live = Pair(p.profile, p.original, src.encode())
        copy = recompile(live)
        inputs = [None, None, Input.RETURN_NIL, Input.RETURN_NIL]
        direct, reloaded = execute_pairs(p.profile, [live.packets(inputs), copy.packets(inputs)])
        assert compare(*direct) == "behavior-mismatch"
        assert compare(*reloaded) == "behavior-match"
        assert packet("S", live.source, inputs) == live.packets(inputs)[1]
