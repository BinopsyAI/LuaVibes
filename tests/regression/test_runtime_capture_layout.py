"""Compare selected closures with ordered synthetic captures in the KVM guest."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import check_runtime
import pytest
from pattern_compilers import Compiler
from runtime_compare import compare, execute_pairs, packet, prepare
from runtime_extract import resolve
from targets import RELEASES

from luavibes import load

SOURCE = """
local skip, inherited, second, skip2 = 8, 10, 90, 7
return function(arg)
    local use = skip
    local padding = skip2
    local local_capture = arg
    local force = second
    local other_pad = 0
    local second_local = 0
    return function(flag, t)
        if flag then
            local_capture.count = local_capture.count + inherited
        else
            second_local.count = second_local.count + second
        end
        return t, local_capture, second_local, nil
    end
end
"""
TARGET = "main.0.0"
PROFILES = [
    Compiler("target", RELEASES["5.4"][0], "strip"),
    Compiler("luajit", "luajit-fr1", "strip"),
]


def _compile(writer: Compiler) -> bytes:
    try:
        writer.provenance()
    except OSError:
        pytest.skip(f"optional compiler unavailable for {writer.name}")
    return writer.dump(SOURCE)


@pytest.mark.parametrize("writer", PROFILES, ids=lambda writer: writer.name)
def test_capture_layout_preserves_mixed_parent_slots(writer: Compiler) -> None:
    raw = _compile(writer)
    _, selected = resolve(load(raw), TARGET)
    assert [(bool(uv.instack), uv.index) for uv in selected.upvalues] == [
        (True, 3),
        (False, 3),
        (True, 6),
        (False, 2),
    ]
    pair = prepare(raw, TARGET, allow_captures=True, capture_layout=True)
    assert pair.capture_layout and pair.capture_count == 4
    _, rebuilt = resolve(load(writer.dump(pair.source.decode())), "main.0.0.0")
    assert [(uv.instack, uv.index, uv.kind) for uv in rebuilt.upvalues] == [
        (uv.instack, uv.index, uv.kind) for uv in selected.upvalues
    ]


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize("writer", PROFILES, ids=lambda writer: writer.name)
    def test_capture_layout_cli_replays_in_vector_order(
        writer: Compiler,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        raw = _compile(writer)
        chunk = tmp_path / "selected.luac"
        chunk.write_bytes(raw)
        inputs = tmp_path / "inputs.json"
        first = {
            "args": [True, {"count": 2}],
            "captures": [{"$ref": 1}, 10, {"count": 3}, 90],
            "calls": 2,
        }
        second = {
            "args": [False, {"count": 2}],
            "captures": [{"count": 3}, 10, {"$ref": 1}, 90],
        }
        vectors = [first, second, first]
        inputs.write_text(json.dumps(vectors))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "check_runtime.py",
                "run",
                str(chunk),
                "--function",
                TARGET,
                "--inputs",
                str(inputs),
                "--capture-layout",
                "--line-events",
                "--dump-replay",
                "--samples",
                "2",
            ],
        )
        assert check_runtime.main() == 0
        result = json.loads(capsys.readouterr().out)
        assert result["capture_layout"] is True
        assert result["synthetic_captures"] == 4
        for report in (result, result["dump_replay"]):
            assert report["grade"] == "behavior-match"
            assert report["counts"] == {"behavior-match": 3}
            assert report["rounds"] == 2
            fingerprints = []
            for index, (row, counts) in enumerate(
                zip(report["vectors"], [[4, 4], [4], [4, 4]], strict=True)
            ):
                assert row["index"] == index
                assert row["grade"] == "behavior-match"
                assert row["original"] == row["reconstructed"]
                assert [sample["return_counts"] for sample in row["original"]] == [
                    counts,
                    counts,
                ]
                fingerprints.append(row["original"][0]["sha256"])
            assert fingerprints[0] == fingerprints[2] != fingerprints[1]

        trace = result["line_events"]
        assert trace["function"] == TARGET
        assert any(op["line_event"] and op["source_anchors"] for op in trace["instructions"])
        for index, trial in enumerate(trace["trials"]):
            assert trial["index"] == index and trial["accepted"] and trial["pcs"]
        pcs = [trial["pcs"] for trial in trace["trials"]]
        assert pcs[0] == pcs[2] != pcs[1]

    def test_capture_layout_observes_aliases_and_trailing_nil() -> None:
        raw = _compile(PROFILES[0])
        pair = prepare(raw, TARGET, allow_captures=True, capture_layout=True)
        shared = {"count": 2}
        original, recovered = pair.packets([True, shared], captures=[shared, 10, {"count": 3}, 90])

        def control(returns: str) -> bytes:
            source = (
                "return function(a, _, b, _) return function(_, t) "
                "a.count=a.count+10; return " + returns + " end end"
            )
            return packet(
                "S",
                source.encode(),
                [True, shared],
                captures=[shared, 10, {"count": 3}, 90],
            )

        requests = [
            (original, recovered),
            (original, control("t, a, b, nil")),
            (recovered, control("t, {count=12}, b, nil")),
            (recovered, control("t, a, b")),
        ]
        assert [compare(*replies) for replies in execute_pairs(pair.profile, requests)] == [
            "behavior-match",
            "behavior-match",
            "behavior-mismatch",
            "behavior-mismatch",
        ]
