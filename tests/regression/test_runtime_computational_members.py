"""Nonstandard computational library members are explicit, data-only fixtures."""

from __future__ import annotations

import json
import os
import re

import pytest
from check_runtime import read_vectors
from runtime_compare import (
    _LIBRARY_MEMBERS,
    CallbackSequence,
    Fixtures,
    Returns,
    compare,
    outcome,
    packet,
)
from runtime_vm import DRIVER, run_guest


def test_reserved_names_are_identical_in_the_guest_and_encoder() -> None:
    block = DRIVER.read_text().split("local builtin={", 1)[1].split("}", 1)[0]
    members = dict(re.findall(r'(\w+)="([^"]+)"', block))
    assert members == _LIBRARY_MEMBERS
    for namespace, words in members.items():
        for key in words.split():
            with pytest.raises(ValueError, match="reserved"):
                Fixtures(extensions=((namespace + "." + key, Returns(())),))


@pytest.mark.parametrize("name", ["string.initial", "table.right2", "math.square_root"])
def test_extended_members_need_libraries_and_substitutes(name: str) -> None:
    value = {"args": [], "extensions": {name: {"$returns": [1]}}}
    (vector,) = read_vectors(json.dumps([value]).encode())
    f = vector["fixtures"]
    assert f.extensions == ((name, Returns((1,))),)
    with pytest.raises(ValueError, match="libraries"):
        packet("T", b"return 1", [], fixtures=f, substitutes="missing")
    with pytest.raises(ValueError, match="substitute"):
        packet("T", b"return 1", [], fixtures=f, libraries=True)
    buf = packet("T", b"return 1", [], fixtures=f, libraries=True, substitutes="missing")
    assert b"X1\n" in buf and name.encode().hex().encode() in buf


@pytest.mark.parametrize(
    "name",
    [
        "string.dump",
        "string.rep",
        "string.__index",
        "string.char",
        "string.__mod",
        "table.move",
        "table.insert",
        "table.1",
        "table.a.b",
        "table.clone",
        "math.pi",
        "math.random",
        "math.randomseed",
        "math.*",
        "bit.extra",
    ],
)
def test_builtin_and_invalid_names_fail_before_launch(name: str) -> None:
    data = [{"args": [], "extensions": {name: {"$sequence": [[1]]}}}]
    with pytest.raises(ValueError, match="extension"):
        read_vectors(json.dumps(data).encode())


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize(
        "profile",
        ["lua51", "lua52", "lua53", "lua54", "lua55", "lnum32", "luajit-v2.0", "luajit-fr1"],
    )
    def test_private_members_keep_their_arguments_and_return_sequences(profile: str) -> None:
        f = Fixtures(
            extensions=(
                ("math.twice", Returns((9,))),
                ("table.offset", Returns((4, None))),
                ("string.head2", CallbackSequence((("a",), ("b",)))),
            )
        )

        def build(code: str) -> bytes:
            return packet("T", code.encode(), [], libraries=True, substitutes="nil", fixtures=f)

        code = (
            'local a=string.head2("ab"); local b=("cd"):head2(); '
            "return a,b,math.twice(6),math.floor(2.1),table.offset({})"
        )
        cases = [
            code,
            code,
            code.replace("twice(6)", "twice(7)"),
            'string.head2=nil;return ("cd"):head2(),string.head2',
            "return string.dump,math.random,math.randomseed,table.unsupplied",
            'return ("ab"):head2(),("cd"):head2(),("ef"):head2()',
        ]
        queries = [build(x) for x in cases]
        queries.append(
            packet("T", b"return table.offset,math.twice,string.head2", [], libraries=True)
        )
        replies = run_guest(profile, queries)
        assert all(outcome(v) == "ok" for v in replies)
        assert compare(replies[0], replies[1]) == "behavior-match"
        assert compare(replies[0], replies[2]) == "behavior-mismatch"
        assert re.match(rb"ok\|6:s61,s62,[di]9,[di]2,[di]4,n\|", replies[0].output)
        assert replies[3].output.startswith(b"ok|2:s61,n")
        assert replies[4].output.startswith(b"ok|4:n,n,n,n")
        assert replies[5].output.startswith(b"ok|3:s61,s62,n")
        assert replies[6].output.startswith(b"ok|3:n,n,n")
