"""Address-shaped text is diagnostic only. Every reply retains its raw grade."""

import json

import pytest
from check_runtime import assessment
from runtime_compare import Invocation, fingerprint
from runtime_vm import Reply


def field(s: bytes) -> bytes:
    return b"s" + s.hex().encode("ascii")


def sample(token: bytes, other: bytes | None = None) -> Reply:
    first = field(b"table: 0x" + token)
    second = field(b"table: 0x" + (other or token))
    event = field(b"c1:2:" + first + b"," + second)
    return Reply(0, b"ok|1:" + first + b"|0:|1:" + event)


def test_diagnostic_preserves_raw_observations_and_repeated_references():
    a = sample(b"12345678", b"88888888")
    b = sample(b"000000000001fEaC", b"11111111")
    c = sample(b"abcdef", b"456789")
    report = assessment([(a, b), (c, b)])
    assert report["grade"] == "inconclusive"
    assert report["reason"] == "unstable-observations"
    variation = report["variation"]
    assert variation["shared_distinct"] == 0
    assert variation["object_address_text_only"] == {"distinct": 2, "occurrences": 3}
    assert report["original"][0]["sha256"] == fingerprint(a)
    assert "12345678" not in json.dumps(report)
    fixed = assessment([(a, b)] * 3)
    assert fixed["grade"] == "behavior-mismatch"
    assert "variation" not in fixed


@pytest.mark.parametrize(
    "item",
    [
        sample(b"ff00aa", b"bb00aa"),
        sample(b"too-short"),
        sample(b"12345"),
        sample(b"12345678901234567"),
        Reply(0, b"ok|1:" + field(b"function: 0xabcdef") + b"|0:"),
        Reply(0, b"ok|1:" + field(b"notatable: 0x112233") + b"|0:"),
        Reply(0, sample(b"cccccc").output + b";0:|0:"),
        Reply(0, b"limit"),
    ],
)
def test_other_variation_does_not_disappear(item):
    report = assessment([(sample(b"777777"), item), (sample(b"888888"), item)])
    assert report["grade"] == "inconclusive"
    assert "object_address_text_only" not in report["variation"]


def test_address_order_and_embedded_zero_bytes():
    def reply(a, b):
        return Reply(0, b"ok|1:" + field(b"\x00table: 0x" + a + b"\x00table: 0x" + b) + b"|0:")

    first, second = reply(b"010203", b"010203"), reply(b"aabbcc", b"aabbcc")
    changes = assessment([(first, second), (second, first)])["variation"]
    assert changes["object_address_text_only"] == {"occurrences": 2, "distinct": 1}
    other = reply(b"010203", b"aabbcc")
    mixed = assessment([(first, second), (other, first)])["variation"]
    assert "object_address_text_only" not in mixed


@pytest.mark.parametrize("returned", [True, False])
@pytest.mark.parametrize("encoded", [True, False])
def test_log_like_data_remains_data(returned, encoded):
    def message(value):
        item = b"table: 0x" + value
        content = b"print:1:" + (field(item) if encoded else item)
        data = b"1:" + field(content)
        return Reply(0, b"ok|" + (data + b"|0:" if returned else b"0:|" + data))

    left, right = message(b"abcdef"), message(b"123456")
    result = assessment([(left, right), (right, left)])
    assert result["grade"] == "inconclusive"
    assert ("object_address_text_only" in result["variation"]) != encoded


def test_callback_history_and_registered_arguments_cannot_supply_an_event_log():
    def history(value):
        text = field(b"print:1:" + field(b"table: 0x" + value))
        return Reply(0, b"ok|0:|0:;0:|0:|1:" + text + b"|0:")

    left, right = history(b"123456"), history(b"abcdef")
    for step in (Invocation(()), Invocation((), event=1)):
        result = assessment([(left, right), (right, left)], invoke=(step,))
        assert "object_address_text_only" not in result["variation"]
