"""SSA must distinguish the retained value from a branch-only assignment."""

from __future__ import annotations

import pytest

from luavibes.analysis import analyze
from luavibes.chunk.header import Header
from luavibes.chunk.prototype import Chunk, Prototype
from luavibes.jit.lower import IR_TABLE, lower
from luavibes.jit.opcodes import NAMES
from luavibes.jit.reader import JitPrototype
from luavibes.opcodes import TABLES


def op(name: str, a: int = 0, b: int = 0, c: int = 0) -> int:
    codes = {n: k for k, (n, _) in TABLES["5.1"].entries.items()}
    return codes[name] | (a << 6) | (b << 23) | (c << 14)


def jump(name: str, delta: int) -> int:
    return op(name) | ((delta + 131071) << 14)


def test_loop_update_reaches_only_the_taken_edge() -> None:
    ret = op("RETURN", 3, 2)
    p = Prototype(None, 0, 0, 4, 0, 4, code=[jump("FORLOOP", 1), ret, ret])
    ssa = analyze(p, "5.1", vm_effects=True)
    assert ssa.reads[1][3] == (3, 0)
    assert ssa.reads[2][3] == ssa.writes[0][3] != (3, 0)
    assert 3 in ssa.cfg.blocks[0].live_in
    p.code[1] = op("RETURN", 0, 1)
    assert 3 not in analyze(p, "5.1", vm_effects=True).cfg.blocks[0].live_in


def test_merge_with_a_dominating_conditional_definition() -> None:
    body = [jump("FORLOOP", 1), jump("JMP", 0), op("RETURN", 3, 2)]
    ssa = analyze(Prototype(None, 0, 0, 4, 0, 4, code=body), "5.1", vm_effects=True)
    phi = ssa.phis[2][3]
    assert phi.incoming == {0: ssa.writes[0][3], 1: (3, 0)}
    assert ssa.reads[2][3] == phi.value


def test_back_edge_includes_entry_value() -> None:
    body = [jump("FORLOOP", -1), op("RETURN", 3, 2)]
    ssa = analyze(Prototype(None, 0, 0, 4, 0, 4, code=body), "5.1", vm_effects=True)
    phi = ssa.phis[0][3]
    assert phi.incoming == {-1: (3, 0), 0: ssa.writes[0][3]}
    assert ssa.reads[1][3] == phi.value


def test_both_outcomes_reach_same_successor() -> None:
    body = [jump("FORLOOP", 0), op("RETURN", 3, 2)]
    ssa = analyze(Prototype(None, 0, 0, 4, 0, 4, code=body), "5.1", vm_effects=True)
    assert ssa.reads[0][3] == (3, 0)
    assert ssa.reads[1][3] == ssa.writes[0][3]


def test_iterator_result_is_always_written_but_control_is_conditional() -> None:
    ret = op("RETURN", 2, 3)
    body = [op("TFORLOOP", 0, 0, 1), jump("JMP", 1), ret, ret]
    ssa = analyze(Prototype(None, 0, 0, 4, 0, 4, code=body), "5.1", vm_effects=True)
    assert ssa.reads[2][2] == (2, 0)
    assert ssa.reads[3][2] == ssa.writes[0][2]
    assert ssa.reads[2][3] == ssa.reads[3][3] == ssa.writes[0][3]


def test_entering_companion_jump_does_not_copy() -> None:
    # The two incoming paths to the second JMP differ in whether TESTSET ran.
    body = [
        op("TEST", 0),
        jump("JMP", 1),
        op("TESTSET", 2, 1),
        jump("JMP", 1),
        op("RETURN", 2, 2),
        op("RETURN", 2, 2),
    ]
    ssa = analyze(Prototype(None, 0, 0, 3, 0, 3, code=body), "5.1", vm_effects=True)
    assert ssa.phis[3][2].incoming == {1: (2, 0), 2: ssa.writes[2][2]}
    assert ssa.reads[4][2] == (2, 0)
    assert ssa.reads[5][2] == ssa.phis[3][2].value
    assert not ssa.writes[3]


@pytest.mark.parametrize("version", ["LuaJIT 2.0", "LuaJIT 2.1"])
@pytest.mark.parametrize("copy", ["ISTC", "ISFC"])
def test_normalized_copy_with_another_jump_entry(version: str, copy: str) -> None:
    def word(name: str, a: int, d: int) -> int:
        return NAMES[version].index(name) | (a << 8) | (d << 16)

    words = [
        word("IST", 0, 2),
        word("JMP", 3, 32769),
        word(copy, 0, 1),
        word("JMP", 3, 32769),
        word("RET1", 0, 2),
        word("RET1", 0, 2),
    ]
    header = Header(version, "little", None, None, 4, None, 8, False, None, 0)
    p = JitPrototype(None, 0, 0, 3, 0, 3, code=words)
    normalized = lower(Chunk(header, p, 0, 0))
    info = analyze(normalized.main, "5.1", IR_TABLE, vm_effects=True)
    assert not info.writes[3]
    assert info.phis[3][0].incoming == {1: (0, 0), 2: info.writes[2][0]}
    assert info.reads[4][0] == (0, 0)
    assert info.reads[5][0] == info.phis[3][0].value


@pytest.mark.parametrize("version", ["5.1", "5.2", "5.3"])
def test_numeric_loop_legacy_variants(version: str) -> None:
    ops = {n: k for k, (n, _) in TABLES[version].entries.items()}
    ret = ops["RETURN"] | (3 << 6) | (2 << 23)
    p = Prototype(None, 0, 0, 4, 0, 4, code=[ops["FORLOOP"] | (131072 << 14), ret, ret])
    ssa = analyze(p, version, vm_effects=True)
    assert ssa.reads[1][3] == (3, 0)
    assert ssa.reads[2][3] == ssa.writes[0][3]


@pytest.mark.parametrize("start", ["LOADI", "LOADF", "MOVE"])
def test_lua54_empty_loop_preserves_only_the_float_index(start: str) -> None:
    ops = {n: k for k, (n, _) in TABLES["5.4"].entries.items()}

    def number(name: str, reg: int, value: int) -> int:
        return ops[name] | (reg << 7) | ((65535 + value) << 15)

    words = [
        number(start, 0, 2) if start != "MOVE" else ops[start],
        number("LOADI", 1, 1),
        number("LOADI", 2, 1),
        number("LOADI", 3, 42),
        ops["FORPREP"] | (1 << 15),
        ops["MOVE"] | (4 << 7),
        ops["FORLOOP"] | (2 << 15),
        ops["RETURN1"] | (3 << 7),
    ]
    p = Prototype(None, 0, 0, 1, 0, 5, code=words)
    info = analyze(p, "5.4", vm_effects=True)
    edge = info.cfg.blocks[0].write_edge
    assert edge and edge.kind == "fallthrough" and edge.target == 5
    initial, prepared = info.writes[3][3], info.writes[4][3]
    assert info.phis[7][3].incoming[0] == (initial if start == "LOADF" else prepared)
    assert (3 in edge.registers) == (start == "LOADF")
    if start == "LOADI":
        assert edge.registers == (1,)
        assert set(info.writes[4]) == {1, 3}
        assert info.reads[5][0] == info.phis[5][0].value
        assert info.phis[5][0].incoming[0] == info.writes[0][0]
    if start == "MOVE":
        assert edge.integer_on_skip == (3,)
        assert info.reads[4][3] == initial
        p.code[-1] = ops["RETURN0"]
        assert 3 not in analyze(p, "5.4", vm_effects=True).reads[4]
    else:
        assert not edge.integer_on_skip and 3 not in info.reads[4]
