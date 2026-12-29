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
        {"$table": [[{"$ref": 2}, 2]]},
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


def test_reference_keys_preserve_input_identity_and_refuse_repeated_keys() -> None:
    ordered = _args(b'[[{},{"$table":[[{"$ref":1},4],[{"$ref":2},true]]}]]')
    assert ordered.endswith(b"m0\nm2\nr1\nd4\nr2\nt\n")
    with pytest.raises(ValueError, match="duplicate encoded table key"):
        _args(b'[[{"$table":[[{"$ref":1},null],[{"$ref":1},1]]}]]')


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "luajit-fr1"])
    def test_guest_tracks_keys_with_known_identities(profile: str) -> None:
        def packet_for(code: bytes, args: list[object]) -> bytes:
            return packet("S", b"return function(a,b,f,m) " + code + b" end", args)

        args: list[object] = [{}, {}, Input.RETURN_NIL, Input.OBJECT]

        def side(code: bytes) -> bytes:
            return packet_for(code, args)

        same = (side(b"return {[a]=b,[b]=a}"), side(b"return {[b]=a,[a]=b}"))
        swapped = (side(b"return {[a]=1}"), side(b"return {[b]=1}"))

        def transient(field: bytes) -> bytes:
            return side(b"a.n=" + field + b";f({[a]=true});a.n=nil")

        after = (transient(b"1"), transient(b"2"))
        # Both keys finish empty. At callback time only the first one
        # links to the value associated with that same key.
        links = (
            side(b"a.x=b; f({[a]=b}); a.x=nil"),
            side(b"a.x={}; f({[a]=b}); a.x=nil"),
        )
        unknown = side(b"return {[{}]=1}")
        mock = (side(b"return {[f]=1,[m]=2}"), side(b"return {[m]=2,[f]=1}"))
        writes = (side(b"m[a]=1"), side(b"m[b]=1"))
        env: list[object] = [Input.ENVIRONMENT, Input.OBJECT]
        environment = (packet_for(b"return {[a]=2}", env), packet_for(b"return {[a]=3}", env))
        (row,) = read_vectors(b'[[{},{"$table":[[{"$ref":1},4],[{"$ref":2},7]]}]]')
        keys = (
            packet_for(b"return b[a],b[b]", row["args"]),
            packet_for(b"return 4,7", row["args"]),
        )
        results = execute_pairs(
            profile,
            [same, swapped, after, links, (unknown, unknown), mock, writes, environment, keys],
        )
        assert [compare(a, b) for a, b in results] == [
            "behavior-match",
            "behavior-mismatch",
            "behavior-mismatch",
            "behavior-mismatch",
            "unsupported",
            "behavior-match",
            "behavior-mismatch",
            "behavior-mismatch",
            "behavior-match",
        ]
