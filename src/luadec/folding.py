"""Recognize boolean constants compiled into tests or double negation."""

from __future__ import annotations

from itertools import pairwise
from typing import TypeAlias

from .analysis.ssa import analyze
from .chunk.prototype import Chunk, Prototype
from .comparison import scalar
from .jit.opcodes import decode
from .jit.reader import JitPrototype
from .opcodes import OpcodeTable, instructions

Key: TypeAlias = tuple[type, object]


def folded_booleans(
    chunk: Chunk,
    p: Prototype,
    table: OpcodeTable | None,
    rebuilt: Prototype | None,
) -> set[Key]:
    if isinstance(p, JitPrototype):
        if not isinstance(rebuilt, JitPrototype):
            return set()
        after = list(decode(rebuilt, chunk.version))
        if not any(a.name == "NOT" and b.name == "NOT" and a.a == b.d for a, b in pairwise(after)):
            return set()
        old = list(decode(p, chunk.version))
        boolean_pcs: set[int] = set()
        for index in range(2, len(old)):
            a, jump, b = old[index - 2 : index + 1]
            if (
                a.name == b.name == "KPRI"
                and a.a == b.a
                and {a.d, b.d} == {1, 2}
                and jump.name == "JMP"
                and jump.target == index + 1
            ):
                boolean_pcs.update((index - 2, index))
        # Do not discount an independent literal with the same value.
        return {
            scalar(v == 2)
            for v in (1, 2)
            if boolean_pcs
            and not any(
                op.modes[2] == "pri" and op.d == v and op.pc not in boolean_pcs for op in old
            )
        }
    ssa = analyze(p, chunk.version, table, header=chunk.header)
    cfg = ssa.cfg
    explained: set[Key] = set()
    # A literal used only by TEST can be reduced to an unconditional jump.
    # An if/else assigning the two truth values can turn into "not not".
    doubly_negated = False
    if rebuilt is not None:
        code = list(instructions(rebuilt, chunk.version))
        doubly_negated = any(
            i.name == "NOT" and j.name == "NOT" and i.a == j.b for i, j in pairwise(code)
        )
    boolean_uses: dict[Key, list[bool]] = {}
    for i in cfg.code:
        if i.semantic != "LOADBOOL" or cfg.owner[i.pc] not in cfg.idom:
            continue
        value = ssa.writes[i.pc].get(i.a)
        uses = ssa.uses.get(value, []) if value else []
        test_only = bool(uses) and all(cfg.code[pc].name == "TEST" for pc in uses)
        paired = False
        if doubly_negated:
            for gap in (-2, -1, 1, 2):
                pc = i.pc + gap
                if not 0 <= pc < len(cfg.code):
                    continue
                other = cfg.code[pc]
                if (
                    other.semantic == "LOADBOOL"
                    and i.a == other.a
                    and (abs(gap) == 1 or cfg.code[min(i.pc, pc) + 1].name == "JMP")
                ):
                    paired = True
        key = scalar(bool(i.b) if i.name == "LOADBOOL" else i.name == "LOADTRUE")
        boolean_uses.setdefault(key, []).append(test_only or paired)
    explained.update(k for k, uses in boolean_uses.items() if all(uses))
    return explained
