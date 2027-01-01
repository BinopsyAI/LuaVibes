"""Report reconciliation and typed vectors, plus opt-in KVM fixture checks.

See docs/runtime.md for LUAVIBES_TEST_KVM=1 and the required guest profiles. The tests
use only the small source programs written in this file.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

import check_runtime
import pytest
from check_runtime import assessment, evaluate, read_vectors
from runtime_compare import Input, Pair, execute_pairs, prepare
from runtime_vm import Reply
from targets import ARTIFACTS
from validate import execute

OK = Reply(0, b"ok|1:n|0:")
OTHER = Reply(0, b"ok|0:|0:")
ERROR = Reply(0, b"error|index")


@pytest.mark.parametrize(
    ("left", "right", "grade", "reason"),
    [
        (OK, OK, "behavior-match", None),
        (OK, OTHER, "behavior-mismatch", "return-or-state"),
        (OK, ERROR, "behavior-mismatch", "one-sided-error"),
        (ERROR, Reply(0, b"error|arithmetic"), "inconclusive", "both-raised"),
        (OK, Reply(301, b""), "timeout", "execution-limit"),
        (OK, Reply(0, b"limit"), "timeout", "execution-limit"),
        (OK, Reply(0, b"blocked"), "unsupported", "blocked-dependency"),
        (OK, Reply(0, b"event-limit"), "unsupported", "observation-limit"),
        (OK, Reply(0, b"unsupported"), "unsupported", "unsupported-value"),
        (OK, Reply(0, b"opaque|1:opaque1|0:"), "behavior-mismatch", "different-visible-fields"),
        (ERROR, Reply(0, b"opaque|1:opaque1|0:"), "behavior-mismatch", "one-sided-error"),
        (OK, Reply(139, b""), "inconclusive", "incomplete-observation"),
    ],
)
def test_assessment_preserves_stable_outcomes(
    left: Reply, right: Reply, grade: str, reason: str | None
) -> None:
    report = assessment([(left, right), (left, right)])
    assert report["grade"] == grade and report["reason"] == reason
    assert "variation" not in report
    for name, reply in (("original", left), ("reconstructed", right)):
        rows = report[name]
        assert len(rows) == 2
        assert rows[0]["exit_status"] == reply.status
        assert rows[0]["sha256"] == rows[1]["sha256"]
    if reason == "both-raised":
        assert report["original"][0]["error_kind"] == "index"
        assert report["reconstructed"][0]["error_kind"] == "arithmetic"


@pytest.mark.parametrize("samples", [[(OK, OK), (OK, OTHER)], [(OK, OTHER), (OTHER, OK)]])
def test_unstable_side_prevents_a_match_or_mismatch(samples: list[tuple[Reply, Reply]]) -> None:
    report = assessment(samples)
    assert report["grade"] == "inconclusive"
    assert report["reason"] == "unstable-observations"
    assert len({row["sha256"] for row in report["reconstructed"]}) == 2
    assert not report["variation"]["table_lengths_only"]


def test_sparse_table_borders_are_reported_without_granting_credit() -> None:
    lo = Reply(0, b"ok|0:|1:{1#0:d2=f,d3=t}")
    hi = Reply(0, b"ok|0:|1:{1#3:d2=f,d3=t}")
    result = assessment([(lo, hi), (hi, lo), (hi, hi)])
    assert result["grade"] == "inconclusive"
    assert result["variation"] == {
        "original_distinct": 2,
        "reconstructed_distinct": 2,
        "shared_distinct": 2,
        "equal_rounds": 1,
        "table_lengths_only": True,
    }
    assert result["original"][0]["sha256"] != result["original"][1]["sha256"]
    assert assessment([(lo, hi)] * 3)["grade"] == "behavior-mismatch"


@pytest.mark.parametrize(
    "other",
    [
        Reply(0, b"ok|0:|1:{2#3:d2=f,d3=t}"),
        Reply(0, b"ok|0:|1:{1#3:d2=t,d3=t}"),
        Reply(0, b"ok|0:|1:s7b3123333a"),
        Reply(0, b"limit"),
        Reply(301, b""),
    ],
)
def test_unstable_replies_keep_identities_values_and_failures_distinct(other: Reply) -> None:
    lo = Reply(0, b"ok|0:|1:{1#0:d2=f,d3=t}")
    hi = Reply(0, b"ok|0:|1:{1#3:d2=f,d3=t}")
    result = assessment([(lo, other), (hi, other)])
    assert result["grade"] == "inconclusive"
    assert result["variation"] == {
        "original_distinct": 2,
        "reconstructed_distinct": 1,
        "shared_distinct": 0,
        "equal_rounds": 0,
        "table_lengths_only": False,
    }


def test_read_vectors_decodes_typed_values_and_defaults() -> None:
    default, explicit = read_vectors(
        b"""[
          [null, false, {"$bytes":"0041ff"}],
          {"args":[{"nested":{"$input":"return-multiple"}}],
           "captures":[{"$input":"environment"},null,{"$input":"return-first"}],
           "calls":3}
        ]"""
    )
    assert default["args"] == [None, False, b"\0A\xff"]
    assert default["captures"] == [] and default["calls"] == 1
    assert explicit["args"] == [{"nested": Input.RETURN_MULTIPLE}]
    assert explicit["captures"] == [Input.ENVIRONMENT, None, Input.RETURN_FIRST]
    assert explicit["calls"] == 3


@pytest.mark.parametrize(
    "text",
    [
        b"[]",
        b'{"args":[]}',
        b'[{"args":[],"captures":null}]',
        b'[{"args":[],"calls":true}]',
        b'[{"args":[],"calls":5}]',
        b'[{"args":[],"args":[1]}]',
        b'[[{"x":1,"x":2}]]',
        b'[[{"$input":"shell"}]]',
        b'[[{"$bytes":"xz"}]]',
    ],
)
def test_read_vectors_rejects_invalid_plans(text: bytes) -> None:
    with pytest.raises(ValueError):
        read_vectors(text)


def test_evaluate_reconciles_rounds_in_original_side_order(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = read_vectors(b"[[false],[true]]")
    pair = Pair("lua54", b"\x1bfixture", b"return function(x) return x end")
    requests = [pair.packets(vector["args"]) for vector in plan]
    controls: list[str] = []
    batches: list[list[tuple[bytes, bytes]]] = []

    def fake_guest(
        profile: str, items: list[tuple[bytes, bytes]], **_: Any
    ) -> list[tuple[Reply, Reply]]:
        assert profile == pair.profile
        batches.append(items.copy())
        replies = dict(zip(requests[0], (OK, OK), strict=True))
        replies.update(zip(requests[1], (OK, OTHER), strict=True))
        return [(replies[a], replies[b]) for a, b in items]

    monkeypatch.setattr(check_runtime, "check_transport", controls.append)
    monkeypatch.setattr(check_runtime, "execute_pairs", fake_guest)
    report = evaluate(pair, plan, samples=3)
    assert controls == [pair.profile]
    assert batches == [requests, [(b, a) for a, b in requests], requests]
    assert report["grade"] == "behavior-mismatch"
    assert report["counts"] == {"behavior-match": 1, "behavior-mismatch": 1}
    mismatch = report["vectors"][1]
    assert mismatch["index"] == 1 and mismatch["reason"] == "return-or-state"
    assert len({row["sha256"] for row in mismatch["original"]}) == 1
    assert len({row["sha256"] for row in mismatch["reconstructed"]}) == 1
    assert mismatch["original"][0]["sha256"] != mismatch["reconstructed"][0]["sha256"]


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def _prepare_lua54(source: bytes, *, module: bool = False) -> Pair:
        luac = ARTIFACTS / "x86_64" / "5.4" / "luac"
        raw, _ = execute([str(luac), "-s", "-o", "-", "-"], source)
        return prepare(
            raw, "main" if module else "main.0", allow_captures=not module, module=module
        )

    def test_kvm_report_observes_callback_order_and_captured_state() -> None:
        pair = _prepare_lua54(
            b"""
local counter = 0
return function(first, second)
  counter = counter + 1
  local a,b,c = first(counter,nil)
  second(counter)
  return counter,a,b,c
end
"""
        )
        vectors = read_vectors(
            b"""[
              {"args":[{"$input":"return-multiple"},{"$input":"return-nil"}],
               "captures":[7]},
              {"args":[{"$input":"return-multiple"},{"$input":"return-nil"}],
               "captures":[7],"calls":3}
            ]"""
        )
        match = evaluate(pair, vectors, samples=2)
        assert match["grade"] == "behavior-match"
        assert match["synthetic_captures"] == 1
        assert match["vectors"][1]["original"][0]["return_counts"] == [4, 4, 4]

        reordered = replace(
            pair,
            source=b"""
return function(counter)
  return function(first, second)
    counter = counter + 1
    second(counter)
    first(counter,nil)
    return counter,counter,nil,2
  end
end
""",
        )
        wrong_order = evaluate(reordered, vectors[:1], samples=2)
        assert wrong_order["grade"] == "behavior-mismatch"
        assert wrong_order["vectors"][0]["reason"] == "return-or-state"

        reset = replace(
            pair,
            source=b"""
return function(counter)
  return function(first, second)
    local next_count = counter + 1
    first(next_count,nil)
    second(next_count)
    return next_count,next_count,nil,2
  end
end
""",
        )
        wrong_state = evaluate(reset, vectors, samples=2)
        assert [row["grade"] for row in wrong_state["vectors"]] == [
            "behavior-match",
            "behavior-mismatch",
        ]

    def test_kvm_report_distinguishes_missing_libraries() -> None:
        pair = _prepare_lua54(b"return function(n) return math.abs(n) end")
        vectors = read_vectors(b'[{"args":[-2],"captures":[{"$input":"environment"}]}]')
        blocked = evaluate(pair, vectors, samples=2)
        assert blocked["grade"] == "unsupported"
        assert blocked["vectors"][0]["reason"] == "blocked-dependency"
        enabled = evaluate(pair, vectors, samples=2, libraries=True)
        assert enabled["grade"] == "behavior-match"

    def test_kvm_callback_snapshots_keep_identity_across_calls() -> None:
        pair = _prepare_lua54(b"return function(cb,x) cb(x);cb(x);return 0 end")
        copy = replace(
            pair,
            source=b"return function(cb,x) cb(x);cb({value=1});return 0 end",
        )
        args = [Input.RETURN_NIL, {"value": 1}]
        observations = execute_pairs(
            pair.profile, [pair.packets(args, repeats=2), copy.packets(args, repeats=2)]
        )
        assert assessment([observations[0]])["grade"] == "behavior-match"
        result = assessment([observations[1]])
        assert result["grade"] == "behavior-mismatch" and result["reason"] == "return-or-state"

    def test_kvm_module_substitutes_record_calls_and_opaque_results() -> None:
        pair = _prepare_lua54(
            b"local service=require('example');service.first(17);return service.second(19)",
            module=True,
        )
        expected = replace(
            pair,
            source=b"local service=require('example');service.first(17);service.second(19);return 1",
        )
        reordered = replace(
            pair,
            source=b"local service=require('example');service.second(19);service.first(17);return 1",
        )
        opaque = _prepare_lua54(b"return {run=function() return 1 end}", module=True)
        requests = [
            pair.packets([]),
            expected.packets([], substitutes="one"),
            reordered.packets([], substitutes="one"),
            opaque.packets([], substitutes="nil"),
        ]
        observations = execute_pairs(pair.profile, requests)
        results = [assessment([row]) for row in observations]
        assert [(r["grade"], r["reason"]) for r in results] == [
            ("unsupported", "blocked-dependency"),
            ("behavior-match", None),
            ("behavior-mismatch", "return-or-state"),
            ("inconclusive", "unobserved-callback"),
        ]


@pytest.mark.parametrize(
    ("direct", "exit_status"), [("behavior-match", 2), ("behavior-mismatch", 1)]
)
def test_optional_failures_keep_completed_grade(
    direct: str,
    exit_status: int,
    fixtures: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json
    import sys

    path = fixtures / "dialects/luajit-v2.1-strip.luac"
    cases = tmp_path / "vectors.json"
    cases.write_text("[[]]")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_runtime.py",
            "run",
            str(path),
            "--module",
            "--inputs",
            str(cases),
            "--dump-replay",
            "--line-events",
        ],
    )
    monkeypatch.setattr(check_runtime, "digest", lambda _: "0" * 64)
    monkeypatch.setattr(check_runtime, "engine_path", lambda _: path)
    monkeypatch.setattr(check_runtime, "evaluate", lambda *a, **kw: dict(grade=direct))

    def unavailable(*a: Any, **kw: Any) -> None:
        raise ValueError("synthetic failure")

    monkeypatch.setattr(check_runtime, "recompile", unavailable)
    monkeypatch.setattr(check_runtime, "line_report", unavailable)
    assert check_runtime.main() == exit_status
    result = json.loads(capsys.readouterr().out)
    assert result["grade"] == direct
    assert result["incomplete_checks"] == {"dump_replay": "ValueError", "line_events": "ValueError"}
