"""Restore generic-for declarations and compiler-specific iterator choices."""

from __future__ import annotations

from ..analysis import SSA, Value
from ..analysis.ssa import local_slots
from ..chunk.prototype import IteratorInput, Prototype
from .ast import Expr, Statement
from .lift import Lifter
from .names import Names


def _sites(p: Prototype, ssa: SSA, reg: int, values: set[Value]) -> list[IteratorInput]:
    """Trace a generator through MOV and inherited UGET capture descriptors."""
    sites = [
        site
        for site in p.jit_iterator_inputs
        if site.instack and site.index == reg and ssa.reads[site.pc].get(reg) in values
    ]

    def visit(child: Prototype, slots: set[int], direct: bool) -> None:
        incoming = {
            i for i, uv in enumerate(child.upvalues) if uv.instack == direct and uv.index in slots
        }
        if not incoming:
            return
        sites.extend(
            site
            for site in child.jit_iterator_inputs
            if not site.instack and site.index in incoming
        )
        for nested in child.children:
            visit(nested, incoming, False)

    for pc in {pc for value in values for pc in ssa.uses.get(value, ())}:
        op = ssa.cfg.code[pc]
        if op.name == "CLOSURE" and ssa.reads[pc].get(reg) in values and op.a != reg:
            visit(p.children[op.bx], {reg}, True)
    return sites


def _specialized(p: Prototype, ssa: SSA, value: Value) -> bool:
    sites = _sites(p, ssa, value[0], {value})
    # A generic site on the same binding can result from a runtime
    # fallback. A spelling that forces specialization cannot match both.
    return bool(sites) and all(site.specialized for site in sites)


def iterator_aliases(
    p: Prototype, ssa: SSA, names: Names, candidates: dict[str, int], blocked: set[str]
) -> dict[int, tuple[int, str]]:
    """Recover an unambiguous local alias such as 'local pairs = pairs'."""
    # A parameter named pairs is harmless when *another* function
    # reads the bare global. Keep its debug spelling if neither this
    # function nor a nested closure needs the unshadowed name.
    for index, var in local_slots(p):
        if var.start != 0 or index >= p.params or var.name not in (b"pairs", b"next"):
            continue
        name = var.name.decode("ascii")
        old = names.params[index]
        if (
            old != name
            and old in names.scopes
            and name not in blocked
            and name not in names.scopes
            and _specialized(p, ssa, (index, 0))
        ):
            names.params[index] = name
            names.scopes[name] = names.scopes.pop(old)
            names.starts[0, index] = name
            for key, label in names.values.items():
                if label == old:
                    names.values[key] = name
    result = {}
    for name, pc in candidates.items():
        reg = ssa.cfg.code[pc].a
        value = ssa.writes[pc].get(reg)
        if (
            not value
            or reg < p.params
            or ssa.cfg.owner[pc] not in ssa.cfg.idom
            or any(
                dst <= pc < block.stop
                for block in ssa.cfg.blocks.values()
                for dst in block.successors
                if dst <= block.start
            )
            or any(
                reg in group and value in group[reg].incoming.values()
                for group in ssa.phis.values()
            )
            or any(reg in row for row in ssa.writes[pc + 1 :])
            or any(
                op.name == "CLOSURE" and reg in ssa.cfg.effects[op.pc].reads
                for op in ssa.cfg.code[:pc]
            )
            or not _specialized(p, ssa, value)
        ):
            continue
        # The classifier sees just the spelling 'pairs' or 'next'. A
        # matching GGET supplies a conservative spelling in stripped
        # chunks. Never contradict a surviving debug local.
        if p.locals and not any(
            slot == reg
            and local.name == name.encode("ascii")
            and ssa.entries.get((local.start, reg)) == value
            for slot, local in local_slots(p)
        ):
            continue
        prior = names.values.get(value)
        if prior:
            first, end = names.scopes.pop(prior)
            names.starts[first, reg] = name
        else:
            first, end = pc + 1, len(p.code)
        names.scopes[name] = first, end
        names.values[value] = name
        result[reg] = pc, name
    return result


def _initializer_chain(ssa: SSA, reg: int, values: set[Value]) -> bool:
    """Earlier SSA values in the slot only feed the final initialization."""
    final = max(values, key=ssa.lifetimes.__getitem__)
    return all(
        ssa.reads[pc].get(reg) == value and reg in ssa.writes[pc]
        for value in values - {final}
        for pc in ssa.uses.get(value, ())
    )


def stripped_iterators(
    p: Prototype, ssa: SSA, names: Names, blocked: set[str], aliases: set[int]
) -> set[int]:
    """Recover a necessary iterator spelling from an unambiguous lexical slot."""
    if (
        p.locals
        or p.stack > 145
        or not any(site.specialized for _, proto in p.walk() for site in proto.jit_iterator_inputs)
    ):
        return set()
    definitions: dict[int, set[Value]] = {}
    for value in ssa.lifetimes:
        definitions.setdefault(value[0], set()).add(value)
    renamed: set[int] = set()
    unavailable = blocked | names.scopes.keys()
    for reg, values in sorted(definitions.items()):
        if reg in aliases or (reg >= p.params and not _initializer_chain(ssa, reg, values)):
            continue
        sites = _sites(p, ssa, reg, values)
        if not sites or not all(site.specialized for site in sites):
            continue
        spellings = ("pairs", "next") if any(s.called for s in sites) else ("next", "pairs")
        label = next((name for name in spellings if name not in unavailable), None)
        if label is None:
            break
        names.declaration_order[label] = names.regs[reg]
        names.regs[reg] = label
        if reg < p.params:
            names.params[reg] = label
        names.used.add(label)
        unavailable.add(label)
        renamed.add(reg)
    return renamed


def _initializer(loop: Statement, first: int, lift: Lifter) -> bool:
    # The first local may have originally been a function, or part of a
    # simultaneous declaration. The debug start identifies the whole group.
    if not loop.body:
        return False
    decl = loop.body[0]
    if not decl.local or decl.pc != loop.pc or not decl.lhs:
        return False
    scope = lift.names.scopes.get(decl.lhs[0].text)
    if not scope:
        return False
    start = scope[0]
    names: list[str] = []
    while (name := lift.names.starts.get((start, first + len(names)))) is not None:
        names.append(name)
    if names[: len(decl.lhs)] != [v.text for v in decl.lhs]:
        return False
    assignments = loop.body[1 : 1 + len(names)]
    if len(assignments) != len(names):
        return False
    for index, stmt in enumerate(assignments):
        dest = first + len(loop.rhs) - 3 + index
        if (
            stmt.kind != "assign"
            or stmt.local
            or len(stmt.lhs) != 1
            or len(stmt.rhs) != 1
            or stmt.lhs[0].reg != dest
            or dest in lift.cells
            or dest in lift.spilled
        ):
            return False
        # A recursive local function is already visible in its initializer.
        if stmt.pc >= start and not (
            stmt.pc == start == loop.pc + 1 and stmt.rhs[0].kind == "function"
        ):
            return False
        if dest < first + len(names):
            if stmt.lhs[0].text != names[dest - first]:
                return False
        else:
            value = lift.ssa.writes[stmt.pc].get(dest)
            if value is None or lift.ssa.uses.get(value):
                return False
    decl.lhs = tuple(Expr("name", name) for name in names)
    decl.rhs = tuple(stmt.rhs[0] for stmt in assignments)
    loop.locals.update(names)
    del loop.body[1 : 1 + len(names)]
    return True


def _controls(previous: list[Statement], loop: Statement, lift: Lifter) -> None:
    # A legacy JMP consumes its control tuple indirectly at the latch. Do
    # not create extra locals in that call frame when these are its only uses.
    assert loop.dest is not None
    inputs = list(loop.rhs)
    for j in reversed(range(len(inputs))):
        arg = inputs[j]
        if arg.kind != "reg":
            continue
        if not previous or loop.start in lift.targets:
            break
        stmt = previous[-1]
        if (
            stmt.kind != "assign"
            or stmt.local
            or len(stmt.lhs) != 1
            or len(stmt.rhs) != 1
            or stmt.lhs[0].reg != arg.reg
            or stmt.lhs[0].text != arg.text
            or arg.reg in lift.cells
            or arg.reg in lift.spilled
            or arg.text in lift.names.scopes
            or arg.text in lift.volatile
        ):
            break
        value = lift.ssa.writes[stmt.pc].get(arg.reg)
        if value is None or any(
            pc not in (loop.pc, loop.dest, loop.dest + 1) for pc in lift.ssa.uses.get(value, ())
        ):
            break
        if any(x.reg == arg.reg for e in inputs[j + 1 :] for x in e.walk()):
            break
        inputs[j] = stmt.rhs[0].single()
        loop.start = stmt.start
        previous.pop()
    loop.rhs = tuple(inputs)


def restore_initializers(items: list[Statement], lift: Lifter) -> None:
    """Use the original locals and expressions when the debug records agree."""
    out: list[Statement] = []
    for s in items:
        if s.kind == "forin" and s.pc in lift.excess_iterators and s.dest is not None:
            # Discarding several surplus values and an open result list
            # obscures the boundary between controls and initializers.
            ambiguous = len(s.rhs) > 4 and s.rhs[-1].expand
            if not ambiguous and _initializer(s, lift.excess_iterators[s.pc], lift):
                _controls(out, s, lift)
        out.append(s)
    items[:] = out
