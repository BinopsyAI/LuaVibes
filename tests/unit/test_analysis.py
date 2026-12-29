from __future__ import annotations

from pathlib import Path

from luavibes import load
from luavibes.analysis import analyze, dump_ssa
from luavibes.analysis.cfg import immediate_dominators
from luavibes.chunk.prototype import Prototype
from luavibes.opcodes import TABLES


def test_dominance_and_post_dominance() -> None:
    edges = {0: (1, 2), 1: (3,), 2: (3,), 3: (4,), 4: (3, 5), 5: (), 6: ()}
    assert immediate_dominators(edges, 0) == {0: 0, 1: 0, 2: 0, 3: 0, 4: 3, 5: 4}
    reverse = {n: tuple(k for k in edges if n in edges[k]) for n in edges}
    assert immediate_dominators(reverse, 5) == {5: 5, 4: 5, 3: 4, 1: 3, 2: 3, 0: 3}


def test_phi_and_constant_propagation() -> None:
    ops = {n: k for k, (n, _) in TABLES["5.3"].entries.items()}

    def ins(name: str, a: int = 0, bx: int = 0) -> int:
        return ops[name] | (a << 6) | (bx << 14)

    p = Prototype(None, 0, 0, 1, 0, 3, constants=[42, 42])
    p.code = [
        ins("TEST"),
        ins("JMP", 0, 131071 + 2),
        ins("LOADK", 1),
        ins("JMP", 0, 131071 + 1),
        ins("LOADK", 1, 1),
        ins("MOVE", 2, 1 << 9),
        ins("RETURN", 2, 2 << 9),
    ]
    info = analyze(p, "5.3")
    assert info.cfg.dominates(0, 5)
    assert info.cfg.ipdom[0] == 5
    assert info.cfg.blocks[5].live_in == {1}
    phi = info.phis[5][1]
    assert set(phi.incoming) == {2, 4}
    assert info.constants[phi.value] == info.constants[info.writes[5][2]] == 42
    p.constants[1] = 42.0
    changed = analyze(p, "5.3")
    assert changed.phis[5][1].value not in changed.constants


def test_ssa_diagnostics(fixtures: Path) -> None:
    text = dump_ssa(load(fixtures / "chunks/mips64-5.5-debug.luac"))
    assert all(token in text for token in ["idom=", "live_out=", "lifetimes", "phi(", "main.0"])


def test_retained_blocks_do_not_feed_live_ssa() -> None:
    ops = {name: k for k, (name, _) in TABLES["5.3"].entries.items()}

    def ins(name: str, a: int, bx: int) -> int:
        return ops[name] | (a << 6) | (bx << 14)

    p = Prototype(None, 0, 0, 1, 0, 3, constants=[41, 99])
    p.code = [
        ins("LOADK", 1, 0),
        ins("JMP", 0, 131071 + 4),
        ins("MOVE", 1, 0),
        ins("LOADK", 2, 1),
        ins("MOVE", 1, 2 << 9),
        ins("JMP", 0, 131071),
        ins("RETURN", 1, 2 << 9),
    ]
    live = analyze(p, "5.3")
    recovered = analyze(p, "5.3", inactive=True)
    assert recovered.cfg == live.cfg
    assert not live.reads[2] and not live.writes[3]
    assert recovered.reads[2][0] != (0, 0)
    assert recovered.reads[4][2] == recovered.writes[3][2]
    assert recovered.reads[6] == live.reads[6] == {1: live.writes[0][1]}
    assert recovered.constants == live.constants == {live.writes[0][1]: 41}
    for value, users in live.uses.items():
        assert recovered.uses[value] == users
        assert recovered.lifetimes[value] == live.lifetimes[value]


def test_retained_loop_has_a_separate_unknown_entry() -> None:
    ops = {name: k for k, (name, _) in TABLES["5.3"].entries.items()}
    p = Prototype(None, 0, 0, 1, 0, 2, constants=[3])
    p.code = [
        ops["RETURN"] | (2 << 23),
        ops["MOVE"] | (1 << 6),
        ops["LOADK"],
        ops["JMP"] | ((131071 - 3) << 14),
    ]
    ssa = analyze(p, "5.3", inactive=True)
    phi = ssa.phis[1][0]
    assert ssa.reads[1][0] == phi.value
    assert set(phi.incoming) == {-1, 1}
    assert phi.incoming[-1] != ssa.reads[0][0]
    assert not ssa.private_join(phi, 0, 4)
    assert ssa.uses[0, 0] == [0]


def test_portable_constant_folding_and_lua_truth() -> None:
    ops = {n: k for k, (n, _) in TABLES["5.3"].entries.items()}

    def command(name: str, a: int, b: int = 0, c: int = 0) -> int:
        return ops[name] | (a << 6) | (b << 23) | (c << 14)

    p = Prototype(None, 0, 0, 0, 0, 4, constants=[0, 22])
    p.code = [
        command("LOADK", 0),
        command("NOT", 1, 0),
        command("ADD", 2, 0, 257),
        command("MUL", 3, 2, 257),
        command("RETURN", 1, 4),
    ]
    s = analyze(p, "5.3")
    assert s.constants[s.writes[1][1]] is False
    assert s.constants[s.writes[3][3]] == 484
    p.constants[1] = 2**30
    s = analyze(p, "5.3")
    assert s.writes[3][3] not in s.constants


def test_length_and_negation_follow_the_number_layout(fixtures: Path) -> None:
    from luavibes import listing

    for version in TABLES:
        if version == "5.0":
            assert not any(name == "LEN" for name, _ in TABLES[version].entries.values())
            continue
        source = load(fixtures / f"chunks/x86_64-{version}-debug.luac")
        rows = listing(source)["functions"][0]["instructions"]
        lengths = [r for r in rows if r["name"] == "LEN"]
        assert lengths and all(r["semantic"] == "LEN" for r in lengths)
    codes = {op: code for code, (op, _) in TABLES["5.1"].entries.items()}
    p = Prototype(None, 0, 0, 0, 0, 3, constants=[b"a\0b"])
    p.code = [
        codes["LOADK"],
        codes["LEN"] | (1 << 6),
        codes["NOT"] | (2 << 6) | (1 << 23),
        codes["RETURN"] | (1 << 6) | (3 << 23),
    ]
    for path, number_type in (
        ("chunks/x86_64-5.1-debug.luac", float),
        ("dialects/lnum32-debug.luac", int),
        ("dialects/lnum64-debug.luac", int),
    ):
        header = load(fixtures / path).header
        result = analyze(p, "5.1", header=header)
        length = result.constants[result.writes[1][1]]
        assert type(length) is number_type and length == 3
        assert result.constants[result.writes[2][2]] is False


def test_float32_length_uses_the_stored_number_precision(fixtures: Path) -> None:
    from dataclasses import replace

    # Model the same string-length boundary without allocating 16 MiB on
    # each cross-architecture test interpreter.
    class LongString(bytes):
        def __len__(self):
            return length

    for version in ("5.1", "5.2", "5.3"):
        header = load(fixtures / f"chunks/x86_64-{version}-debug.luac").header
        narrow = replace(header, number_size=4, integer_size=4 if version == "5.3" else None)
        opcodes = {n: k for k, (n, _) in TABLES[version].entries.items()}
        p = Prototype(None, 0, 0, 0, 0, 2, constants=[LongString(b"s")])
        p.code = [
            opcodes["LOADK"],
            opcodes["LEN"] | (1 << 6),
            opcodes["RETURN"] | (1 << 6) | (2 << 23),
        ]
        for length, nearest in ((16777215, 16777215), (16777217, 16777216), (16777219, 16777220)):
            for layout in (header, narrow):
                info = analyze(p, version, header=layout)
                actual = info.constants[info.writes[1][1]]
                if version == "5.3":
                    assert type(actual) is int and actual == length
                else:
                    assert type(actual) is float and actual == (
                        nearest if layout.numeric32 else length
                    )
