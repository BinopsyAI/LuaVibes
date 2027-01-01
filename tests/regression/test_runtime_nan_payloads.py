"""Check NaN observations using fixed, synthetic IEEE payloads in isolated guests."""

import os

import pytest
from check_runtime import assessment
from runtime_compare import compare, outcome, packet
from runtime_vm import run_guest


def nan_value(byte: int) -> str:
    return f'(">d"):unpack("\\127\\248\\000\\000\\000\\000\\000\\{byte:03}")'


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize("profile", ["lua53", "lua54", "lua55"])
    def test_nan_payloads_survive_results_arguments_and_recordings(profile: str) -> None:
        def source(byte: int, body: str) -> bytes:
            script = f"local n={nan_value(byte)};" + body
            return packet("T", script.encode(), [{}], libraries=True, substitutes="nil")

        cases = ["return n", "local row=...;row.n=n;return 1", "print(n)", "return n,0,nil"]
        replies = run_guest(profile, [source(k, body) for body in cases for k in (1, 1, 2)])
        assert all(outcome(v) == "ok" for v in replies)
        for pos in range(0, len(replies), 3):
            a, b, c = replies[pos : pos + 3]
            assert compare(a, b) == "behavior-match"
            assert compare(a, c) == "behavior-mismatch"
            assert assessment([(a, c)] * 3)["grade"] == "behavior-mismatch"
        assert replies[0].output.startswith(b"ok|1:dnan0x7ff8000000000001|")
        assert replies[2].output.startswith(b"ok|1:dnan0x7ff8000000000002|")

    @pytest.mark.parametrize("profile", ["lua51", "lua52", "lnum32", "luajit-v2.0", "luajit-fr1"])
    def test_unrepresentable_nan_never_confirms_a_match(profile: str) -> None:
        task = packet("T", b"local a=...; return a/a", [0.0], libraries=True)
        a, b = run_guest(profile, [task, task])
        assert outcome(a) == outcome(b) == "unsupported"
        assert compare(a, b) == "unsupported"
        assert assessment([(a, b)] * 3)["grade"] == "unsupported"
