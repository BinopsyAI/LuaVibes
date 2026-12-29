"""Make sparse, mixed and aliased Lua tables reproducible via JSON."""

from __future__ import annotations

import json
import os

import pytest
from check_runtime import read_vectors
from runtime_compare import (
    Input,
    KeyedTable,
    Returns,
    TableRef,
    compare,
    execute_pairs,
    packet,
    value,
)


def _args(data: bytes) -> bytes:
    (row,) = read_vectors(data)
    return packet("S", b"x", row["args"], captures=row["captures"])


def test_mixed_keys_include_zero_false_and_binary_strings() -> None:
    encoded = _args(
        b'[[{"$table":[[0,"a"],[false,0],[true,1],[1,2],["x",null],[{"$bytes":"00ff"},true]]}]]'
    )
    assert encoded.endswith(b"m6\nd0\ns61\nf\nd0\nt\nd1\nd1\nd2\ns78\nn\ns00ff\nt\n")


def test_depth_first_identity_in_a_callback_and_capture() -> None:
    root: dict[object, object] = {}
    root[5] = root
    root["x"] = {7: Input.RETURN_TRUE}
    raw = packet("S", b"x", [Returns((root, root["x"])), root], captures=[root["x"]])
    assert (
        _args(
            b'[{"args":[{"$returns":[{"$table":[[5,{"$ref":1}],["x",{"$table":[[7,{"$input":"return-true"}]]}]]},{"$ref":2}]},{"$ref":1}],"captures":[{"$ref":2}]}]'
        )
        == raw
    )


def test_reference_ordinals_are_local_to_a_single_vector() -> None:
    a, b = read_vectors(b'[[{},{"$ref":1}],[{"$ref":1}]]')
    assert packet("S", b"x", a["args"]).endswith(b"m0\nr1\n")
    with pytest.raises(ValueError, match="reference"):
        packet("S", b"x", b["args"])
    with pytest.raises(ValueError, match="reference"):
        value(TableRef(0))
    cyclic = value(KeyedTable(((1, TableRef(1)),)))
    assert cyclic == b"m1\nd1\nr1\n"


@pytest.mark.parametrize(
    "invalid",
    [
        {"$ref": 0},
        {"$ref": True},
        {"$ref": "1"},
        {"$ref": 1.5},
        {"$table": None},
        {"$table": [[1]]},
        {"$table": [[1, 2, 3]]},
        {"$table": [[[], 1]]},
        {"$table": [[None, 1]]},
        {"$table": [[{"$ref": 1}, 2]]},
        {"$table": [[i, True] for i in range(257)]},
        {"$table": [["k", 1], [{"$bytes": "6b"}, 2]]},
        {"$table": [[2, {"$ref": 2}]]},
    ],
)
def test_invalid_keys_and_unbound_references_are_rejected(invalid: object) -> None:
    with pytest.raises(ValueError):
        _args(json.dumps([[invalid]]).encode())


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "luajit-fr1"])
    def test_guest_preserves_sparse_keys_aliases_and_cycles(profile: str) -> None:
        (row,) = read_vectors(
            b'[[{"$table":[[1,"one"],[true,"yes"],[4,"four"],["self",{"$ref":1}]]},{"$ref":1}]]'
        )

        def program(code: bytes) -> bytes:
            return packet("S", b"return function(t,a) " + code + b" end", row["args"])

        native = program(b"a[0]=17;return t[1],t[true],t[4],a[2],t.self==a,t[0]")
        expected = program(b't[0]=17;return "one","yes","four",nil,true,17')
        different = program(b't[0]=17;return "one","yes","four",nil,false,17')
        matched, changed = execute_pairs(profile, [(native, expected), (native, different)])
        assert compare(*matched) == "behavior-match"
        assert compare(*changed) == "behavior-mismatch"


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def test_record_many_reads_and_late_writes_without_losing_effects() -> None:
        def run(text: bytes) -> bytes:
            return packet("S", b"return function(t) " + text + b" end", [Input.OBJECT])

        reads = run(b"for i=1,100 do local v=t[i] end;return 1")
        write = b"local v={} for i=1,100 do t[i]=v end;v.n="
        one = run(write + b"1")
        other = run(write + b"2")
        result = execute_pairs("lua54", [(reads, reads), (one, one), (one, other)])
        assert [compare(a, b) for a, b in result] == [
            "behavior-match",
            "behavior-match",
            "behavior-mismatch",
        ]


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def test_many_retained_tables_preserve_detached_aliases() -> None:
        raw = json.dumps(
            [[{"$table": [[i, {}] for i in range(1, 257)]}, {"$returns": [{"$ref": 257}]}]]
        ).encode()
        (row,) = read_vectors(raw)

        def run(mark: int, suffix: bytes) -> bytes:
            return packet(
                "S",
                b"return function(t,f) local x=t[256];t[256]=nil;"
                b"assert(x==f()); x.n=" + str(mark).encode() + suffix + b" end",
                row["args"],
                libraries=True,
            )

        pairs = []
        for suffix in (b"; return 1", b"; error('stop')"):
            pairs.extend([(run(1, suffix), run(1, suffix)), (run(1, suffix), run(2, suffix))])
        rows = execute_pairs("lua54", pairs)
        assert [compare(*r) for r in rows] == [
            "behavior-match",
            "behavior-mismatch",
            "inconclusive",
            "behavior-mismatch",
        ]

    def test_refuse_numeric_key_collisions_after_vm_conversion() -> None:
        keys = KeyedTable(((2**32, None), (2**32 + 1, True)))
        task = packet("S", b"return function(t) return 1 end", [keys])
        assert compare(*execute_pairs("lnum32-float", [(task, task)])[0]) == "unsupported"
        assert compare(*execute_pairs("lua54", [(task, task)])[0]) == "behavior-match"
