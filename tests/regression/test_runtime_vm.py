"""Check guest transport without KVM, with explicitly enabled live comparisons.

Provision the pinned guest and the lua54 and lnum64 engine images separately.
Set LUAVIBES_TEST_KVM=1 to collect the live tests. They never provision images.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
import runtime_compare
import runtime_vm
from runtime_compare import compare, execute_pairs, packet
from runtime_vm import MAX_BATCH, MAX_PACKET, MAX_RESPONSE, Reply, parse_results, run_guest


def _source(body: str, args: list[Any]) -> bytes:
    return packet("S", f"return function(...) {body} end".encode(), args)


def test_guest_reply_preserves_binary_payload_and_order() -> None:
    payload = b"\x00\xff\nLV7 END\n"
    frame = b"LV7 BEGIN\nLV7 0 0 %d\n" % len(payload) + payload + b"LV7 1 301 0\nLV7 END\n"
    assert parse_results(frame, 2) == [Reply(0, payload), Reply(301, b"")]


@pytest.mark.parametrize(
    "frame",
    [
        b"",
        b"LV7 BEGIN\nLV7 1 0 0\nLV7 END\n",
        b"LV7 BEGIN\nLV7 0 303 0\nLV7 END\n",
        b"LV7 BEGIN\nLV7 0 121 1\nxLV7 END\n",
        b"LV7 BEGIN\nLV7 0 0 %d\nLV7 END\n" % (MAX_RESPONSE + 1),
        b"LV7 BEGIN\nLV7 0 0 50\nshort",
        b"LV7 BEGIN\nLV7 0 0 0\n",
        b"LV7 BEGIN\nLV7 0 0 0\nLV7 1 0 0\nLV7 END\n",
        b"LV7 BEGIN\nLV7 0 0 0\nLV7 END\nextra",
    ],
)
def test_guest_rejects_invalid_reply_frames(frame: bytes) -> None:
    with pytest.raises(ValueError):
        parse_results(frame, 1)


@pytest.mark.parametrize("count", [0, MAX_BATCH + 1])
def test_guest_rejects_invalid_reply_count(count: int) -> None:
    with pytest.raises(ValueError, match="invalid guest result size"):
        parse_results(b"LV7 BEGIN\nLV7 END\n", count)


def test_guest_rejects_oversized_reply_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = b"LV7 BEGIN\nLV7 0 0 0\nLV7 END\n"
    monkeypatch.setattr(runtime_vm, "MAX_OUTPUT", len(frame) - 1)
    with pytest.raises(ValueError, match="invalid guest result size"):
        parse_results(frame, 1)


def test_packet_distinguishes_duplicates_from_aliases() -> None:
    item: dict[str, Any] = {"value": 1}
    aliases = _source("return ...", [item, item])
    copies = _source("return ...", [item, item.copy()])
    assert aliases != copies
    assert aliases == _source("return ...", [item, item])
    assert _source("return ...", [None, None]) != _source("return ...", [None])

    ring: dict[str, Any] = {}
    ring["self"] = ring
    assert _source("return ...", [ring]) != _source("return ...", [{"self": {}}])


def test_packet_rejects_duplicate_encoded_keys() -> None:
    with pytest.raises(ValueError, match="duplicate encoded table key"):
        _source("return ...", [{b"key": 1, "key": 2}])


def test_packet_bounds_include_framing_and_arguments() -> None:
    with pytest.raises(ValueError):
        _source("return ...", [None] * 65)
    with pytest.raises(ValueError):
        packet("S", b" " * MAX_PACKET, [None])


@pytest.mark.parametrize(("batch_limit", "byte_limit"), [(4, 10_000), (10, 16)])
def test_pair_batching_preserves_order_and_duplicates(
    monkeypatch: pytest.MonkeyPatch, batch_limit: int, byte_limit: int
) -> None:
    # Each item is a unique opaque payload except the intentionally repeated
    # first pair. The test verifies batching, not the source packet encoding.
    first = (b"1234", b"5678")
    second = (b"abcd", b"efgh")
    pairs = [first, second, first]
    calls: list[list[bytes]] = []

    def fake_guest(profile: str, requests: list[bytes]) -> list[Reply]:
        assert profile == "lua54"
        calls.append(requests.copy())
        return [Reply(0, request) for request in requests]

    monkeypatch.setattr(runtime_compare, "MAX_BATCH", batch_limit)
    monkeypatch.setattr(runtime_compare, "MAX_INPUT", byte_limit)
    monkeypatch.setattr(runtime_compare, "run_guest", fake_guest)
    assert execute_pairs("lua54", pairs) == [(Reply(0, a), Reply(0, b)) for a, b in pairs]
    assert calls == [list(first + second), list(first)]


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def test_kvm_comparison_observes_lua_behavior() -> None:
        shared: dict[str, Any] = {"value": 1}
        ring: list[Any] = []
        ring.append(ring)
        cases: list[tuple[str, str, str, list[Any], str]] = [
            ("empty tuple vs nil", "return", "return nil", [], "behavior-mismatch"),
            ("trailing nil", "return 2,nil", "return 2", [], "behavior-mismatch"),
            ("signed zero", "return 0.0", "return -0.0", [], "behavior-mismatch"),
            (
                "input alias",
                "local a,b=...; a.value=2; return a==b,b.value",
                "local a,b=...; a.value=2; return true,2",
                [shared, shared],
                "behavior-match",
            ),
            (
                "distinct input tables",
                "local a,b=...; a.value=2; return a==b,b.value",
                "local a,b=...; a.value=2; return false,1",
                [shared, shared.copy()],
                "behavior-match",
            ),
            (
                "cyclic input",
                "local a=...;return a[1]==a",
                "return true",
                [ring],
                "behavior-match",
            ),
            (
                "output alias",
                "local a={};return a,a",
                "return {},{}",
                [],
                "behavior-mismatch",
            ),
            (
                "sparse table border",
                "return {1,nil,3}",
                "local a={};a[1]=1;a[3]=3;return a",
                [],
                "behavior-mismatch",
            ),
            (
                "detached input table mutation",
                "local a=...;local child=a.child;a.child=nil;child.x=1;return nil",
                "local a=...;a.child=nil;return nil",
                [{"child": {}}],
                "behavior-mismatch",
            ),
            ("global trap", "return missing_global", "return false", [], "unsupported"),
            ("instruction limit", "while true do end", "return false", [], "timeout"),
            (
                "ordinary runtime error",
                "local a=nil;return a.x",
                "return nil",
                [],
                "behavior-mismatch",
            ),
        ]
        requests = [
            (_source(left, args), _source(right, args)) for _, left, right, args, _ in cases
        ]
        for (name, _, _, _, expected), (left, right) in zip(
            cases, execute_pairs("lua54", requests), strict=True
        ):
            assert compare(left, right) == expected, name

    def test_kvm_lnum64_preserves_adjacent_integers() -> None:
        left, right, repeat = run_guest(
            "lnum64",
            [
                _source("return 9007199254740992", []),
                _source("return 9007199254740993", []),
                _source("return 9007199254740992", []),
            ],
        )
        assert compare(left, repeat) == "behavior-match"
        assert compare(left, right) == "behavior-mismatch"
