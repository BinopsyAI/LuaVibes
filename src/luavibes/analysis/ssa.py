"""Pruned iterated dominance-frontier SSA, liveness and value propagation."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import TypeAlias

from ..chunk.header import Header
from ..chunk.prototype import Constant, Local, Prototype
from ..errors import LuaError
from ..opcodes import OpcodeTable
from .cfg import Block, Graph, graph, immediate_dominators
from .constants import FOLDABLE, evaluate, same

Value: TypeAlias = tuple[int, int]


@dataclass(slots=True)
class Phi:
    reg: int
    value: Value
    incoming: dict[int, Value] = field(default_factory=dict)


@dataclass(slots=True)
class SSA:
    cfg: Graph
    phis: dict[int, dict[int, Phi]]
    reads: list[dict[int, Value]]
    writes: list[dict[int, Value]]
    uses: dict[Value, list[int]]
    lifetimes: dict[Value, tuple[int, int]]
    constants: dict[Value, Constant]
    entries: dict[tuple[int, int], Value]

    def private_join(self, phi: Phi, start: int, end: int) -> bool:
        """Every incoming edge must originate inside the expression."""
        return all(pred >= 0 and start < self.cfg.blocks[pred].stop <= end for pred in phi.incoming)


def _liveness(g: Graph) -> None:
    use: dict[int, set[int]] = {}
    kill: dict[int, set[int]] = {}
    for v, b in g.blocks.items():
        use[v], kill[v] = set(), set()
        for pc in range(b.start, b.stop):
            use[v].update(set(g.effects[pc].reads) - kill[v])
            guarded: tuple[int, ...] = ()
            if pc == b.stop - 1 and b.write_edge:
                guarded = b.write_edge.registers + b.write_edge.integer_on_skip
            kill[v].update(reg for reg in g.effects[pc].writes if reg not in guarded)
    todo = deque(reversed(g.blocks))
    queued = set(todo)
    while todo:
        v = todo.popleft()
        queued.remove(v)
        block = g.blocks[v]
        block.live_out = set().union(*(g.blocks[s].live_in for s in block.successors))
        live = block.live_out
        if edge := block.write_edge:
            live = set()
            for s in block.successors:
                incoming = g.blocks[s].live_in
                defined = edge.registers + edge.integer_on_skip
                live.update(incoming.difference(defined) if s == edge.target else incoming)
        new = use[v] | (live - kill[v])
        if new != block.live_in:
            block.live_in = new
            for p in block.predecessors:
                if p not in queued:
                    todo.append(p)
                    queued.add(p)


def _place(g: Graph, bindings: dict[int, set[int]]) -> dict[int, dict[int, Phi]]:
    fronts: dict[int, set[int]] = defaultdict(set)
    defs: dict[int, set[int]] = defaultdict(set)
    budget = 2_000_000
    phis: dict[int, dict[int, Phi]] = {v: {} for v in g.idom}
    for v in g.idom:
        b = g.blocks[v]
        for pc in range(v, b.stop):
            for reg in g.effects[pc].writes:
                edge = b.write_edge
                if pc == b.stop - 1 and edge and reg in edge.registers:
                    # Equivalent to splitting the edge with a definition.
                    # At a join it needs a phi even if the branch dominates
                    # the destination. A sole predecessor can pass it directly.
                    dest = edge.target
                    successor = g.blocks[dest]
                    if reg in successor.live_in or reg in bindings.get(dest, ()):
                        defs[reg].add(dest)
                        if dest == 0 or any(p != v and p in g.idom for p in successor.predecessors):
                            phis[dest][reg] = Phi(reg, (reg, -1))
                    continue
                defs[reg].add(v)
        previous = [p for p in b.predecessors if p in g.idom]
        if len(previous) > 1 or (previous and v == 0):
            for p in previous:
                while p != g.idom[v]:
                    if v in fronts[p]:
                        break
                    fronts[p].add(v)
                    p = g.idom[p]
                    budget -= 1
                    if budget < 0:
                        raise LuaError("dominance frontier limit exceeded")
                if v == 0:
                    fronts[0].add(0)
    for reg, starts in sorted(defs.items()):
        work = list(starts)
        while work:
            for v in fronts[work.pop()]:
                # A debug binding observes its initializer even if no
                # executable instruction ever reads the local afterwards.
                # Do not invent a VM read or change runtime live-in sets.
                if (reg in g.blocks[v].live_in or reg in bindings.get(v, ())) and reg not in phis[
                    v
                ]:
                    phis[v][reg] = Phi(reg, (reg, -1))
                    if v not in starts:
                        work.append(v)
    return phis


def _propagate(p: Prototype, ssa: SSA, captured: set[int], header: Header | None) -> None:
    """Only fold exact, portable values. Captured slots can change across calls."""
    constants = ssa.constants
    copies: dict[Value, list[Value]] = defaultdict(list)
    pending: dict[Value, list[int]] = defaultdict(list)
    merges: dict[Value, list[Phi]] = defaultdict(list)
    for phis in ssa.phis.values():
        for phi in phis.values():
            if phi.reg not in captured:
                for value in phi.incoming.values():
                    merges[value].append(phi)
    for pc, i in enumerate(ssa.cfg.code):
        for reg, value in ssa.writes[pc].items():
            if reg in captured:
                continue
            n = i.name
            if n in ("LOADK", "LOADKX"):
                constant_index = ssa.cfg.effects[pc].constants[0]
                if constant_index not in p.extended_literals:
                    constants[value] = p.constants[constant_index]
            elif n == "LOADI":
                constants[value] = i.sbx
            elif n == "LOADF":
                constants[value] = float(i.sbx)
            elif n == "LOADNIL":
                constants[value] = None
            elif i.semantic == "LOADBOOL":
                truth = bool(i.b) if n == "LOADBOOL" else n == "LOADTRUE"
                constants[value] = (1.0 if truth else None) if p.stack_version else truth
            elif n == "MOVE" or i.test_copy:
                copies[ssa.reads[pc][i.b]].append(value)
            elif n == "JMP" and pc and ssa.cfg.code[pc - 1].test_copy:
                copies[ssa.reads[pc][ssa.cfg.code[pc - 1].b]].append(value)
            elif i.semantic in FOLDABLE:
                for arg in ssa.reads[pc].values():
                    pending[arg].append(pc)
    queue = deque(constants)
    while queue:
        value = queue.popleft()
        for dest in copies.get(value, ()):
            constants[dest] = constants[value]
            queue.append(dest)
        for pc in pending.get(value, ()):
            inputs = ssa.reads[pc]
            i = ssa.cfg.code[pc]
            result = ssa.writes[pc][i.a]
            if result in constants or not all(v in constants for v in inputs.values()):
                continue
            registers = {r: constants[v] for r, v in inputs.items()}
            folded = evaluate(i, registers, p.constants, header)
            if folded is not None:
                if p.stack_version and isinstance(folded, bool):
                    constants[result] = 1.0 if folded else None
                else:
                    constants[result] = folded
                queue.append(result)
        for phi in merges.get(value, ()):
            if phi.value in constants:
                continue
            c = constants[value]
            if all(v in constants and same(c, constants[v]) for v in phi.incoming.values()):
                constants[phi.value] = c
                queue.append(phi.value)


def local_slots(p: Prototype) -> Iterator[tuple[int, Local]]:
    """Map debug records to stack slots using Lua's active-local ordering."""
    if p.local_registers:
        yield from zip(p.local_registers, p.locals, strict=True)
        return
    active: list[int] = []
    for var in p.locals:
        active = [end for end in active if end > var.start]
        reg = len(active)
        if reg >= p.stack and var.start < var.end:
            raise LuaError("more active locals than stack slots")
        if reg < p.stack:
            yield reg, var
        if var.start < var.end:
            active.append(var.end)


def _inactive_graph(g: Graph) -> Graph | None:
    """Analyze retained blocks separately, without edges into the live program."""
    if len(g.blocks) == len(g.idom):
        return None
    dead = {k: v for k, v in g.blocks.items() if k not in g.idom}
    if not any(g.effects[pc].reads for v in dead.values() for pc in range(v.start, v.stop)):
        return None
    blocks = {
        key: Block(
            key,
            b.stop,
            tuple(d for d in b.successors if d in dead),
            [k for k in b.predecessors if k in dead],
        )
        for key, b in dead.items()
    }
    # Give each disconnected region an entry even when it is an
    # infinite loop with no predecessor-free block. Walk in PC order.
    visited: set[int] = set()
    entries = []
    for key, block in blocks.items():
        if key in visited:
            continue
        entries.append(key)
        block.predecessors.append(-1)
        todo = [key]
        while todo:
            pc = todo.pop()
            if pc not in visited:
                visited.add(pc)
                todo.extend(blocks[pc].successors)
    blocks[-1] = Block(-1, -1, tuple(entries))
    dom = immediate_dominators({k: b.successors for k, b in blocks.items()}, -1)
    return replace(g, blocks=blocks, idom=dom, ipdom={})


def analyze(
    p: Prototype,
    version: str,
    table: OpcodeTable | None = None,
    *,
    header: Header | None = None,
    inactive: bool = False,
    vm_effects: bool = False,
) -> SSA:
    """Analyze the entry path, optionally naming values in disconnected source.

    Inactive blocks are isolated from live definitions and constant propagation.
    The original CFG and its reachability information remain authoritative.
    Pass vm_effects=True for the inspection view with implicit resource reads,
    native branch-specific assignments and C tail-call continuations.
    """
    # Inspection includes implicit VM uses. Source recovery models resource
    # lifetime through the lexical scope, not extra operands of a return.
    g = graph(p, version, table, vm_effects=vm_effects)
    _liveness(g)
    starts: dict[int, list[int]] = defaultdict(list)
    bindings: dict[int, set[int]] = defaultdict(set)
    for reg, local in local_slots(p):
        starts[local.start].append(reg)
        if local.start < local.end and not local.name.startswith(b"("):
            bindings[local.start].add(reg)
    reads: list[dict[int, Value]] = [{} for _ in g.code]
    writes: list[dict[int, Value]] = [{} for _ in g.code]
    uses: dict[Value, list[int]] = defaultdict(list)
    lifetime: dict[Value, tuple[int, int]] = {}
    serial = [0] * p.stack
    active = [[(reg, 0)] for reg in range(p.stack)]
    captured: set[int] = set()
    entries: dict[tuple[int, int], Value] = {}

    def define(reg: int, pc: int) -> Value:
        serial[reg] += 1
        value = reg, serial[reg]
        active[reg].append(value)
        lifetime[value] = pc, pc
        return value

    def use(reg: int, pc: int, override: Value | None = None) -> Value:
        value = override if override is not None else active[reg][-1]
        uses[value].append(pc)
        start, end = lifetime.get(value, (0, pc))
        lifetime[value] = min(start, pc), max(end, pc)
        return value

    def rename(g: Graph, root: int, phis: dict[int, dict[int, Phi]]) -> None:
        children: dict[int, list[int]] = defaultdict(list)
        for v, parent in g.idom.items():
            if v != parent:
                children[parent].append(v)
        for reg, phi in phis[root].items():
            phi.incoming[-1] = use(reg, root)
        # Explicit enter/exit events avoid consuming Python frames for long CFGs.
        stack: list[tuple[int, list[int] | None]] = [(root, None)]
        while stack:
            v, pushed = stack.pop()
            if pushed is not None:
                for reg in pushed:
                    active[reg].pop()
                continue
            block = g.blocks[v]
            pushed = []
            if v != root:
                immediate = g.blocks[g.idom[v]]
                edge = immediate.write_edge
                if edge and edge.target == v:
                    for reg in edge.registers:
                        if reg not in phis[v]:
                            active[reg].append(writes[immediate.stop - 1][reg])
                            pushed.append(reg)
            if root < 0 and v != root and g.idom[v] == root:
                # A skipped block may still refer to a surrounding
                # lexical name. Give it a distinct unknown version for
                # each entry, without reading a live parameter or phi.
                for reg in block.live_in:
                    active[reg].append((reg, -1 - v))
                    pushed.append(reg)
            for reg, phi in phis[v].items():
                phi.value = define(reg, v)
                pushed.append(reg)
            for pc in range(v, block.stop):
                for reg in starts.get(pc, ()):
                    entries[pc, reg] = active[reg][-1]
                e = g.effects[pc]
                if g.code[pc].name == "CLOSURE":
                    captured.update(e.reads)
                for reg in e.reads:
                    reads[pc][reg] = use(reg, pc)
                if pc == block.stop - 1 and block.write_edge:
                    # Unknown numeric mode. A skipped floating-point loop
                    # preserves the old slot. Retain the dependency only
                    # when a consumer on the skip path can observe it.
                    edge = block.write_edge
                    for reg in edge.integer_on_skip:
                        if any(
                            s != edge.target and reg in g.blocks[s].live_in
                            for s in block.successors
                        ):
                            reads[pc][reg] = use(reg, pc)
                for reg in e.writes:
                    writes[pc][reg] = define(reg, pc)
                    if (
                        pc == block.stop - 1
                        and block.write_edge
                        and reg in block.write_edge.registers
                    ):
                        active[reg].pop()
                    else:
                        pushed.append(reg)
            for s in block.successors:
                for reg, phi in phis[s].items():
                    override = None
                    edge = block.write_edge
                    if edge and s == edge.target and reg in edge.registers:
                        override = writes[block.stop - 1][reg]
                    phi.incoming[v] = (reg, -1 - s) if v < 0 else use(reg, block.stop - 1, override)
            stack.append((v, pushed))
            stack.extend((child, None) for child in reversed(children[v]))

    phis = _place(g, bindings)
    rename(g, 0, phis)
    ssa = SSA(g, phis, reads, writes, dict(uses), lifetime, {}, entries)
    _propagate(p, ssa, captured, header)
    if inactive and (extra := _inactive_graph(g)):
        _liveness(extra)
        # Distinct entry versions cannot become uses of the live input slots.
        active = [[(r, -1)] for r in range(p.stack)]
        more = _place(extra, bindings)
        rename(extra, -1, more)
        del more[-1]
        phis.update(more)
        ssa.uses = dict(uses)
    return ssa
