"""Basic blocks, control-flow edges and iterated immediate dominators."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

from ..chunk.prototype import Prototype
from ..errors import ChunkError, ReconstructionError
from ..ir import Effects, check, check_owners, effects, owners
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


def graph(p: Prototype, version: str, table: OpcodeTable | None = None) -> Graph:
    code = list(instructions(p, version, table))
    size = len(code)
    starts = {0, size}
    owned = owners(p, code)
    check_owners(code, owned)
    bindings = {pc for pc, parent in owned.items() if code[parent].name == "CLOSURE"}
    flow: list[Effects] = []
    for i in code:
        if not i.known:
            raise ReconstructionError(
                f"pc {i.pc + 1}: unsupported instruction {i.name} ({i.word:#010x})"
            )
        e = effects(p, code, i)
        check(p, code, i, e)
        # The fallback metamethod is part of the preceding arithmetic instruction.
        if i.pc in bindings or i.name in MM:
            e = Effects()
        # TESTSET assigns only on the edge executing the following jump.
        if i.test_copy and i.pc + 1 < size and code[i.pc + 1].name == "JMP":
            e = Effects((i.b,))
        if i.name == "JMP" and i.pc and code[i.pc - 1].test_copy:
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
        blocks[start] = Block(start, stop, successors)
        owner.extend([start] * (stop - start))
    for b in blocks.values():
        for v in b.successors:
            blocks[v].predecessors.append(b.start)
    edges = {v: b.successors for v, b in blocks.items()}
    reverse = {v: tuple(b.predecessors) for v, b in blocks.items()}
    # Synthetic exit joins distinct returns. Endless loops have no post-dominator.
    reverse[size] = tuple(v for v, b in blocks.items() if not b.successors)
    dom = immediate_dominators(edges, 0)
    post = immediate_dominators(reverse, size)
    return Graph(code, flow, blocks, owner, dom, post, bindings)
