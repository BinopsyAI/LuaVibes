"""Later limits preserve earlier observations without earning a match."""

from __future__ import annotations

import os

import pytest
from check_runtime import assessment
from runtime_compare import Input, compare, completed_steps, outcome, packet
from runtime_coverage import events
from runtime_vm import Reply, run_guest


@pytest.mark.parametrize(
    "marker,state,verdict",
    [
        (b"limit", "timeout", "timeout"),
        (b"event-limit", "event-limit", "unsupported"),
        (b"blocked", "blocked", "unsupported"),
    ],
)
def test_prefix_comparison_is_limited_to_completed_calls(marker, state, verdict):
    original = Reply(0, marker + b"|1:i1|0:;1:i2|0:")
    changed = Reply(0, marker + b"|1:i1|0:;1:i3|0:")
    truncated = Reply(0, marker + b"|1:i1|0:")
    assert outcome(original) == state and completed_steps(original) == [b"1:i1|0:", b"1:i2|0:"]
    assert compare(original, original) == compare(original, truncated) == verdict
    assert compare(original, Reply(0, marker)) == verdict
    assert compare(Reply(0, b"ok|1:i3|0:"), truncated) == "behavior-mismatch"
    assert compare(original, changed) == compare(changed, original) == "behavior-mismatch"
    report = assessment([(original, changed)] * 3)
    assert report["grade"] == "behavior-mismatch"
    assert report["reason"] == "different-completed-calls"
    assert report["original"][0]["return_counts"] == [1, 1]
    varying = assessment([(original, changed), (original, truncated)])
    assert varying["grade"] == "inconclusive"
    assert completed_steps(Reply(301, changed.output)) == []
    hits, limited = events(Reply(0, b"pc|1,3|" + original.output), 4)
    assert hits == [1, 3] and limited == original


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize(
        "profile", ["lua51", "lua54", "lua55", "lnum32", "luajit-v2.0", "luajit-fr1"]
    )
    def test_later_limit_does_not_erase_previous_calls(profile: str) -> None:
        stops = [
            ("for i=1,65 do cb() end", "event-limit", "unsupported"),
            ("return unavailable", "blocked", "unsupported"),
            ("while true do end", "timeout", "timeout"),
        ]

        def request(value, stop, times):
            code = f"""local first=true
return function(cb)
 if first then first=false; return {value},nil end
 {stop}
end"""
            return packet("S", code.encode(), [Input.RETURN_NIL], repeats=times)

        batch = [
            request(val, stop, times)
            for stop, _, _ in stops
            for val, times in ((1, 1), (1, 2), (2, 2))
        ]
        results = run_guest(profile, batch)
        for j, (_, state, verdict) in enumerate(stops):
            plain, same, other = results[3 * j : 3 * j + 3]
            assert outcome(plain) == "ok"
            assert outcome(same) == outcome(other) == state
            assert completed_steps(plain) == completed_steps(same)
            assert compare(same, same) == compare(plain, same) == verdict
            assert compare(same, other) == "behavior-mismatch"
