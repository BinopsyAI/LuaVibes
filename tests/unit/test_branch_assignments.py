"""SSA must distinguish the retained value from a branch-only assignment."""

from __future__ import annotations

import pytest

from luavibes.analysis import analyze
from luavibes.chunk.prototype import Prototype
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


@pytest.mark.parametrize("version", ["5.1", "5.2", "5.3"])
def test_numeric_loop_legacy_variants(version: str) -> None:
    ops = {n: k for k, (n, _) in TABLES[version].entries.items()}
    ret = ops["RETURN"] | (3 << 6) | (2 << 23)
    p = Prototype(None, 0, 0, 4, 0, 4, code=[ops["FORLOOP"] | (131072 << 14), ret, ret])
    ssa = analyze(p, version, vm_effects=True)
    assert ssa.reads[1][3] == (3, 0)
    assert ssa.reads[2][3] == ssa.writes[0][3]
