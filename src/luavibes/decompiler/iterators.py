"""Restore Lua 5.2 generic-for declarations shifted by excess iterator expressions."""

from __future__ import annotations

from .ast import Expr, Statement
from .lift import Lifter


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
