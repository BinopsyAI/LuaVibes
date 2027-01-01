"""Keep live LuaJIT layout comparisons and recorder permutations distinct."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import check_runtime
import pytest
from check_runtime import _event_order, evaluate, read_vectors
from pattern_compilers import Compiler
from runtime_compare import Invocation, Pair
from runtime_vm import Reply


def log(*entries: bytes) -> bytes:
    return (
        str(len(entries)).encode() + b":" + b",".join(b"s" + row.hex().encode() for row in entries)
    )


def observed(*entries: bytes) -> Reply:
    return Reply(0, b"ok|1:t|0:|" + log(*entries) + b"|1:{1#0:}")


A = b"publish:2:s61,i2"
B = b"publish:2:s62,i3"


@pytest.mark.parametrize("unstable", [True, False])
def test_event_permutation_cannot_turn_into_a_pass(monkeypatch, unstable):
    left, right = observed(A, B, A), observed(A, A, B)
    rows = [(left, right), (right, left)] if unstable else [(left, right)] * 2
    monkeypatch.setattr(check_runtime, "check_transport", lambda _: None)

    def replay(profile, packets):
        a, b = rows.pop(0)
        return [(a, b) if packets[0][0].startswith(b"M") else (b, a)]

    monkeypatch.setattr(check_runtime, "execute_pairs", replay)
    report = evaluate(
        Pair("lua54", b"\x1bbinary", b"return true", module=True), read_vectors(b"[[]]"), samples=2
    )
    assert report["grade"] == ("inconclusive" if unstable else "behavior-mismatch")
    row = report["vectors"][0]
    assert row["event_order_only"] == [dict(call=1, events=3, changed_positions=2)]
    assert row["original"][0]["sha256"] != row["reconstructed"][0]["sha256"]
    assert A.hex() not in json.dumps(report)


@pytest.mark.parametrize(
    "first,second",
    [
        (observed(A, A, B), observed(A, B, B)),
        (observed(B, A), observed(B, A)),
        (observed(A, B), Reply(0, b"limit")),
        (observed(A, B), Reply(0, b"ok|1:f|0:|" + log(B, A) + b"|1:{1#0:}")),
        (observed(A, B), Reply(0, b"ok|1:t|0:|" + log(B, A) + b"|1:{1#3:}")),
        (observed(A, B), Reply(0, b"ok|1:t|0:|" + log(B, A))),
        (Reply(0, b"ok|" + log(A, B) + b"|0:"), Reply(0, b"ok|" + log(B, A) + b"|0:")),
        (Reply(0, b"ok|0:|" + log(A, B)), Reply(0, b"ok|0:|" + log(B, A))),
        (Reply(0, b"ok|0:|0:|2:s61,s62"), Reply(0, b"ok|0:|0:|2:s62,s61")),
        (observed(b"unrecognized:0:", A), observed(A, b"unrecognized:0:")),
        (Reply(0, b"ok|0:|0:|2:sf,sd"), Reply(0, b"ok|0:|0:|2:sd,sf")),
        (Reply(0, b"ok|0:|0:|" + log(A, B)), Reply(0, b"ok|0:|0:|" + log(A, B) + b";0:|0:")),
    ],
)
def test_only_complete_record_permutations_qualify(first, second):
    assert not _event_order(((first, second),), ())


def test_only_record_positions_are_compared_across_calls():
    def item(group, previous=b"0:"):
        return Reply(0, b"ok|0:|0:;0:|" + previous + b"|0:|" + group)

    a = item(log(A, B))
    b = item(log(B, A))
    plan = (Invocation(()),)
    assert _event_order(((a, b),), plan) == [dict(call=2, events=2, changed_positions=2)]
    assert not _event_order(((a, b),), (Invocation((), event=1),))
    assert not _event_order(((item(log(A, B), log(A, B)), item(log(A, B), log(B, A))),), plan)


SOURCE = """
local function visit(t) for k, v in pairs(t) do print(k, v) end end
local r = {priority=1, letter=2}
visit(r)
return true
"""


def arguments(tmp_path: Path, monkeypatch, body=SOURCE, *flags: str) -> None:
    path = tmp_path / "layout.luac"
    path.write_bytes(Compiler("luajit", "luajit-v2.0", "strip").dump(body))
    inputs = tmp_path / "rows.json"
    inputs.write_text("[[]]")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_runtime",
            "run",
            str(path),
            "--module",
            "--inputs",
            str(inputs),
            "--libraries",
            "--substitutes",
            "nil",
            "--samples",
            "2",
            "--compare-live-tables",
            *flags,
        ],
    )


def synthetic(monkeypatch, grades):
    def replay(pair, vectors, **kw):
        result = grades.pop(0)
        if result is None:
            raise ValueError("no alternate")
        return dict(grade=result)

    monkeypatch.setattr(check_runtime, "evaluate", replay)
    monkeypatch.setattr(check_runtime, "engine_path", lambda _: Path(__file__))
    monkeypatch.setattr(check_runtime, "digest", lambda _: "0" * 64)


@pytest.mark.parametrize(
    "base,live,status",
    [
        ("behavior-match", "behavior-mismatch", 1),
        ("behavior-mismatch", "behavior-match", 1),
        ("behavior-match", "behavior-match", 0),
        ("behavior-match", "inconclusive", 2),
        ("behavior-match", None, 2),
        ("behavior-mismatch", None, 1),
    ],
)
def test_live_comparison_does_not_hide_either_grade(
    tmp_path, monkeypatch, capsys, base, live, status
):
    arguments(tmp_path, monkeypatch)
    grades = [base, live]
    synthetic(monkeypatch, grades)
    assert check_runtime.main() == status
    assert not grades
    report = json.loads(capsys.readouterr().out)
    assert report["grade"] == base
    if live is None:
        assert report["incomplete_checks"] == dict(live_tables="ValueError")
    else:
        assert report["live_tables"]["grade"] == live
        assert report["live_tables"]["distinct"]


def test_identical_live_rendering_does_not_duplicate_evidence(tmp_path, monkeypatch, capsys):
    arguments(tmp_path, monkeypatch, "return 7")
    synthetic(monkeypatch, ["behavior-match"])
    assert check_runtime.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["live_tables"]["source_sha256"] == report["source_sha256"]
    assert not report["live_tables"]["distinct"]
    assert "grade" not in report["live_tables"]


def test_live_selection_and_both_versions_cannot_be_combined(tmp_path, monkeypatch, capsys):
    arguments(tmp_path, monkeypatch, SOURCE, "--jit-live-tables")
    with pytest.raises(SystemExit) as status:
        check_runtime.main()
    assert status.value.code == 2 and "jit-live-tables" in capsys.readouterr().err


def test_live_comparison_needs_luajit(tmp_path, monkeypatch, capsys):
    arguments(tmp_path, monkeypatch)
    (tmp_path / "layout.luac").write_bytes(Compiler("puc", "5.4.8", "strip").dump("return true"))
    synthetic(monkeypatch, [])
    assert check_runtime.main() == 2 and "LuaJIT" in capsys.readouterr().err


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def test_resident_source_reloaded_dump_and_live_template(tmp_path, monkeypatch, capsys):
        arguments(tmp_path, monkeypatch, SOURCE, "--dump-replay", "--line-events")
        assert check_runtime.main() == 1
        result = json.loads(capsys.readouterr().out)
        assert result["grade"] == "behavior-mismatch"
        assert result["vectors"][0]["event_order_only"] == [
            dict(call=1, events=2, changed_positions=2)
        ]
        assert result["dump_replay"]["grade"] == "behavior-match"
        assert result["live_tables"]["grade"] == "behavior-match"
        assert result["live_tables"]["distinct"]
        assert result["live_tables"]["source_sha256"] != result["source_sha256"]
        assert result["line_events"]["observed"] > 0
