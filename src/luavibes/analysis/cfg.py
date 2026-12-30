"""Basic blocks, control-flow edges and iterated immediate dominators."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from itertools import pairwise

from ..chunk.prototype import Prototype
from ..errors import ChunkError, ReconstructionError
from ..ir import (
    Effects,
    WriteEdge,
    c_tail_results,
    check,
    check_owners,
    effects,
    forprep_modes,
    owners,
    write_edge,
)
from ..opcodes import Instruction, OpcodeTable, instructions
from ..opcodes.tables import MM, RETURNS, TESTS


@dataclass(slots=True)
class Block:
    start: int
    stop: int
    successors: tuple[int, ...]
    predecessors: list[int] = field(default_factory=list)
    live_in: set[int] = field(default_factory=set)
    live_out: set[int] = field(default_factory=set)
    write_edge: WriteEdge | None = None


@dataclass(slots=True)
class Graph:
    code: list[Instruction]
    effects: list[Effects]
    blocks: dict[int, Block]
    owner: list[int]
    idom: dict[int, int]
    ipdom: dict[int, int]
    bindings: set[int]

    def dominates(self, parent: int, child: int) -> bool:
        while child in self.idom:
            if parent == child:
                return True
            if self.idom[child] == child:
                return False
            child = self.idom[child]
        return False


def _rpo(edges: dict[int, tuple[int, ...]], root: int) -> list[int]:
    stack = [(root, False)]
    seen = set()
    order = []
    while stack:
        node, visited = stack.pop()
        if visited:
            order.append(node)
        elif node not in seen:
            seen.add(node)
            stack.append((node, True))
            stack.extend((s, False) for s in edges[node] if s not in seen)
    order.reverse()
    return order


def immediate_dominators(edges: dict[int, tuple[int, ...]], root: int) -> dict[int, int]:
    """Cooper-Harvey-Kennedy, ignoring unreachable vertices."""
    order = _rpo(edges, root)
    rank = {v: i for i, v in enumerate(order)}
    pred: dict[int, list[int]] = {n: [] for n in order}
    for v in order:
        for dest in edges[v]:
            pred[dest].append(v)
    dom = {root: root}
    changed = True
    while changed:
        changed = False
        for v in order[1:]:
            incoming = (p for p in pred[v] if p in dom)
            new = next(incoming)
            for other in incoming:
                while new != other:
                    if rank[new] > rank[other]:
                        new = dom[new]
                    else:
                        other = dom[other]
            if dom.get(v) != new:
                dom[v] = new
                changed = True
    return dom


def _successors(i: Instruction) -> tuple[int, ...]:
    after, dest, n = i.pc + 1, i.target, i.name
    if n in RETURNS:
        return ()
    if n in TESTS or (n == "TFORLOOP" and i.version <= "5.1"):
        return after, after + 1
    if dest is None:
        return (after,)
    if n in ("FORLOOP", "TFORLOOP") or (n == "FORPREP" and i.modern):
        return after, dest
    return (dest,)


def possible_closes(code: list[Instruction], stack: int) -> dict[int, tuple[int, ...]]:
    """Find resource slots a normal path can close, in reverse registration order.

    Keep the set of pending resources separate from captured locals. Only
    TBC and the hidden fourth iterator result can register a close handler.
    A join admits a slot if any path can still carry it. Skip known nil and
    false initializers, but do not assume a call returns a particular value.
    """
    if not code or not code[0].modern or not any(i.name in ("TBC", "TFORPREP") for i in code):
        return {}

    def registration(op: Instruction, prev: Instruction | None) -> int:
        if op.name not in ("TBC", "TFORPREP"):
            return 0
        source = op.a if op.name == "TBC" else op.a + 3
        if source >= stack:
            return 0
        if prev and (
            (prev.name == "LOADNIL" and prev.a <= source <= prev.a + prev.b)
            or (prev.name in ("LOADFALSE", "LFALSESKIP") and prev.a == source)
        ):
            return 0
        # 5.5 swaps the closing value and the control before registering it.
        if op.name == "TFORPREP" and op.version == "5.5":
            source -= 1
        return 1 << source

    incoming = [-1] * len(code)
    incoming[0] = registration(code[0], None)
    todo = deque([0])
    queued = {0}
    closing: dict[int, int] = {}
    while todo:
        pc = todo.popleft()
        queued.remove(pc)
        i = code[pc]
        active = incoming[pc]
        if i.name == "CLOSE" or (i.name == "RETURN" and i.k):
            keep = (1 << i.a) - 1 if i.name == "CLOSE" else 0
            if active & ~keep:
                closing[pc] = active & ~keep
            active &= keep
        for dest in _successors(i):
            if not 0 <= dest < len(code):
                continue
            after = active | registration(code[dest], i)
            old = incoming[dest]
            if old == -1 or after & ~old:
                incoming[dest] = after if old == -1 else old | after
                if dest not in queued:
                    queued.add(dest)
                    todo.append(dest)
    return {
        pc: tuple(r for r in reversed(range(mask.bit_length())) if mask & (1 << r))
        for pc, mask in closing.items()
    }


def graph(
    p: Prototype, version: str, table: OpcodeTable | None = None, *, vm_effects: bool = False
) -> Graph:
    code = list(instructions(p, version, table))
    size = len(code)
    starts = {0, size}
    owned = owners(p, code)
    check_owners(code, owned)
    bindings = {pc for pc, parent in owned.items() if code[parent].name == "CLOSURE"}
    flow: list[Effects] = []
    closes = possible_closes(code, p.stack) if vm_effects else {}
    continuations: set[int] = set()
    native_assignments = vm_effects and not p.stack_version and not p.loop_layout
    modes = forprep_modes(p, code) if native_assignments else {}
    for i in code:
        if not i.known:
            raise ReconstructionError(
                f"pc {i.pc + 1}: unsupported instruction {i.name} ({i.word:#010x})"
            )
        e = effects(p, code, i, prep_mode=modes.get(i.pc))
        check(p, code, i, e)
        if i.pc in closes:
            e = replace(e, reads=tuple(dict.fromkeys((*e.reads, *closes[i.pc]))))
        if vm_effects and (results := c_tail_results(p, i)) is not None:
            e = replace(e, writes=tuple(results))
            continuations.add(i.pc)
        # The fallback metamethod is part of the preceding arithmetic instruction.
        if i.pc in bindings or i.name in MM:
            e = Effects()
        # TESTSET assigns only on the edge executing the following jump.
        if (
            not native_assignments
            and i.test_copy
            and i.pc + 1 < size
            and code[i.pc + 1].name == "JMP"
        ):
            e = Effects((i.b,))
        if not native_assignments and i.name == "JMP" and i.pc and code[i.pc - 1].test_copy:
            prev = code[i.pc - 1]
            e = Effects((prev.b,), (prev.a,))
        flow.append(e)
        successors = _successors(i)
        if successors != (i.pc + 1,):
            if any(t < 0 or t > size for t in successors):
                raise ChunkError(f"invalid successor of pc {i.pc + 1}")
            starts.update(successors)
            starts.add(i.pc + 1)
    boundaries = sorted(starts)
    blocks: dict[int, Block] = {}
    owner: list[int] = []
    for start, stop in pairwise(boundaries):
        successors = tuple(dict.fromkeys(v for v in _successors(code[stop - 1]) if v < size))
        if stop - 1 in continuations:
            successors = (stop,)
        block = blocks[start] = Block(start, stop, successors)
        if (
            native_assignments
            and (edge := write_edge(p, code[stop - 1], modes.get(stop - 1))) is not None
        ):
            if edge.target in successors and len(successors) == 2:
                block.write_edge = edge
            elif edge.target in successors:
                # The two outcomes can share a destination. The net effect
                # then depends on both the old and the newly assigned value.
                tail = flow[stop - 1]
                reads = tuple(dict.fromkeys((*tail.reads, *edge.registers)))
                flow[stop - 1] = replace(tail, reads=reads)
        owner.extend([start] * (stop - start))
    for b in blocks.values():
        for v in b.successors:
            blocks[v].predecessors.append(b.start)
    edges = {v: b.successors for v, b in blocks.items()}
    reverse = {v: tuple(b.predecessors) for v, b in blocks.items()}
    # Synthetic exit joins distinct returns. Endless loops have no post-dominator.
    reverse[size] = tuple(
        v for v, b in blocks.items() if not b.successors or b.stop - 1 in continuations
    )
    dom = immediate_dominators(edges, 0)
    post = immediate_dominators(reverse, size)
    return Graph(code, flow, blocks, owner, dom, post, bindings)
