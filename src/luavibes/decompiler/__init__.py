"""Structured source reconstruction. No interpreter, binary loader or input execution."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace

from ..analysis import analyze
from ..chunk.prototype import Chunk, Prototype
from ..disassembler.operands import operands
from ..errors import ReconstructionError
from ..inspection.selection import resolve
from ..literals import global_identifier, identifier
from ..opcodes import OpcodeTable, instructions
from ..patterns.policy import Evidence
from ..patterns.signatures import profile
from .ast import Expr, Statement, render
from .expressions import recover_return_joins, recover_values
from .hints import NameHint, suggestions, surviving_slots
from .iterators import iterator_aliases, restore_initializers, stripped_iterators
from .jit_borders import preserve_iterated_hashes, preserve_sparse_tables, trimmed_open_lists
from .jit_layout import ERASED_VALUE
from .jit_order import LegacyOrder, iterated_records, physical_order
from .jit_records import RecordHelpers, mark_record_prefixes, record_layouts
from .lift import Lifter
from .names import ChunkNames, Names
from .result import Diagnostic, LineMap, Origin, Reconstruction, make_map, native
from .scopes import (
    capture_attributes,
    declared_closed_captures,
    declared_loop_captures,
    defer_storage,
    jit_skips,
    local_captures,
    ordered_fields,
    private_tables,
    restore_scopes,
    unreachable_scopes,
)
from .simplify import jit_table_fallbacks, simplify
from .structure import Structurer, forward_skips, unreachable_guards50


def _redirect_continues(items: list[Statement], next_label: int) -> None:
    """Move residual jumps to an enclosing loop head to a forward tail label.

    A Lua 5.1 break can be threaded through several latches. A forward skip
    leaves each intervening loop and resets the flag before the next test.
    """

    def visit(body: list[Statement]) -> None:
        nonlocal next_label
        for index, stmt in enumerate(body):
            if index and stmt.kind in ("while", "repeat") and body[index - 1].kind == "label":
                head = body[index - 1].dest
                jumps = [s for s in stmt.walk() if s.kind == "goto" and s.dest == head]
                if jumps:
                    if stmt.kind == "repeat":
                        # A transfer to the header must bypass the until test.
                        stmt.body.append(
                            Statement(
                                "if", stmt.pc, rhs=stmt.rhs, body=[Statement("break", stmt.pc)]
                            )
                        )
                        stmt.kind = "while"
                        stmt.rhs = (Expr("literal", "true"),)
                    for jump in jumps:
                        jump.dest = next_label
                    stmt.body.append(Statement("label", stmt.pc, dest=next_label))
                    next_label += 1
            if stmt.body:
                visit(stmt.body)
            if stmt.other:
                visit(stmt.other)

    visit(items)


def _loop_variables(items: list[Statement], lift: Lifter) -> None:
    for s in items:
        _loop_variables(s.body, lift)
        _loop_variables(s.other, lift)
        if s.kind not in ("for", "forin"):
            continue
        bindings = list(s.lhs)
        if s.pc in lift.excess_iterators and s.dest is not None:
            # Recreate leading locals in stack order. Their observable values
            # depend on the iterator call frame, including any holes.
            first = lift.excess_iterators[s.pc]
            stop = first + len(s.rhs) - 3
            cfg = lift.ssa.cfg
            live = cfg.blocks[cfg.owner[s.pc + 1]].live_in
            reads: dict[int, int] = {}
            for pc in range(s.pc + 1, s.dest):
                for reg in lift.ssa.reads[pc]:
                    if first <= reg < stop and reg in live:
                        reads.setdefault(reg, pc)
            for reg in range(first, max(reads, default=first - 1) + 1):
                read = reads.get(reg)
                text = lift.names.at(read, reg) if read is not None else lift.names.regs[reg]
                bindings.append(Expr("reg", text, reg=reg))
        variables = []
        init = []
        for var in bindings:
            reg = var.reg
            if lift.v == "5.0":
                variables.append(Expr("name", var.text))
                continue
            original = (
                lift.names.regs[reg] if reg in lift.cells or reg in lift.spilled else var.text
            )
            name = Expr("name", original)
            if reg in lift.cells:
                init.append(
                    Statement(
                        "assign",
                        s.pc,
                        (Expr("name", lift.cells[reg]),),
                        (Expr("table", args=(name,)),),
                    )
                )
            elif reg in lift.spilled:
                slot = Expr("reg", f"{lift.names.spill}[{lift.index_text(reg)}]", reg=reg)
                init.append(Statement("assign", s.pc, (slot,), (name,)))
            variables.append(name)
        count = len(s.lhs)
        s.lhs = tuple(variables[:count])
        if len(variables) > count:
            leading = tuple(variables[count:])
            init.insert(0, Statement("assign", s.pc, leading, (s.lhs[0],), local=True))
        s.body[:0] = init
        s.locals.update(x.text for x in variables)
        if s.kind == "for" and s.rhs[-1] == Expr("literal", "1"):
            s.rhs = s.rhs[:-1]
        # Locals introduced in a loop need fresh bindings on every iteration.
        if s.dest is not None:
            s.locals.update(
                n
                for n, (start, end) in lift.names.scopes.items()
                if s.pc < start <= s.dest and end <= s.dest + 1
            )
    if lift.v == "5.2" and lift.excess_iterators and lift.names.scopes:
        restore_initializers(items, lift)


def _references(expressions: tuple[Expr, ...]) -> set[str]:
    return {
        part.text
        for expr in expressions
        for part in expr.walk()
        if part.kind in ("reg", "capture") and "[" not in part.text
    }


def _declare(
    items: list[Statement],
    allowed: set[str],
    declared: set[str],
    jumps: bool,
    order: dict[str, str],
    separate: set[str] | frozenset[str] = frozenset(),
) -> list[str]:
    used: set[str] = set()
    for s in items:
        left = {x.text for x in s.lhs if x.kind == "reg"}
        reads = _references(s.rhs)
        self_function = len(s.rhs) == 1 and s.rhs[0].kind == "function"
        if (
            not jumps
            and s.kind == "assign"
            and len(left) == len(s.lhs)
            and left <= allowed
            and not left & (used | declared | separate)
            and (not left & reads or self_function)
        ):
            s.local = True
            declared.update(left)
        used.update(_references(s.lhs) | reads)
        nested = _nested_names(s.body) | _nested_names(s.other)
        used.update(nested - s.locals)
    return sorted((used & allowed) - declared, key=lambda key: order.get(key, key))


def _nested_names(items: list[Statement]) -> set[str]:
    refs: set[str] = set()
    for s in items:
        refs.update(_references(s.lhs) | _references(s.rhs))
        refs.update((_nested_names(s.body) | _nested_names(s.other)) - s.locals)
    return refs


def _block_locals(items: list[Statement], lift: Lifter, top: list[str]) -> list[str]:
    """Keep a scratch binding where it is initialized instead of reserving a frame slot."""
    if not top or lift.compact:
        return top
    isolated = local_captures(items, lift)
    names = lift.names
    debug_boundary = bool(lift.p.locals and lift.reset_slots) and any(
        end in (lift.reset_slots or {}) or end - 1 in (lift.reset_slots or {})
        for name, (_, end) in names.scopes.items()
        if name in top
    )
    if (
        not isolated
        and not lift.folder.published_values
        and not lift.folder.retained_slots
        and not debug_boundary
        and not lift.folder.register_windows
        and not (
            lift.v in ("5.4", "5.5") and any(t.kind == "close" for s in items for t in s.walk())
        )
        and not (
            lift.v in ("5.4", "5.5")
            and not lift.captured
            and not lift.p.stack_version
            and not lift.folder.delayed_method
            and all(
                op.name != "TBC"
                and (op.name != "CLOSE" or (op.pc and lift.code[op.pc - 1].name == "TFORLOOP"))
                for op in lift.code
            )
        )
    ):
        # A generic for closes its iterator after the body. A private
        # scratch binding in the body cannot affect that fourth result.
        return top
    eligible = set(top) - lift.volatile - lift.reference_bindings
    eligible.difference_update(
        names.regs[reg]
        for reg in lift.captured
        if reg in lift.cells or names.regs[reg] in lift.volatile
    )
    # A later unconditional initialization starts a fresh lifetime before
    # a closure can see this slot. Earlier, private uses may stay in an arm.
    if lift.captured:
        for stmt in items:
            if stmt.kind == "assign":
                for v in stmt.lhs:
                    if (
                        v.kind == "reg"
                        and v.text in top
                        and v.reg in lift.captured
                        and stmt.last < lift.folder.first_capture.get(v.reg, 0)
                        and v.text == names.regs[v.reg]
                        and v.text not in lift.reference_bindings
                    ):
                        eligible.add(v.text)
    eligible.difference_update(lift.nil_slots)
    eligible.update(isolated.intersection(top))
    if not eligible:
        return top
    groups: list[tuple[Statement, set[str]]] = []

    def initializer(block: list[Statement], i: int, name: str) -> bool:
        """Debug locals in a declaration list all start after the last initializer."""
        if name not in names.scopes:
            return True
        first = names.scopes[name][0]
        stmt = block[i]
        if first <= stmt.last + 1:
            return stmt.start < first
        # Splitting independent initializers is safe only if the rest of
        # the list occupies adjacent slots and never reads the new name.
        while stmt.last + 1 < first and i + 1 < len(block):
            nxt = block[i + 1]
            if (
                nxt.kind != "assign"
                or not nxt.lhs
                or stmt.last + 1 != nxt.start
                or stmt.lhs[-1].reg + 1 != nxt.lhs[0].reg
                or name in _references(nxt.rhs)
                or any(names.scopes.get(v.text, (-1, -1))[0] != first for v in nxt.lhs)
            ):
                return False
            i += 1
            stmt = nxt
        return first == stmt.last + 1

    def visit(block: list[Statement], bound: set[str], latch: set[str] | None = None) -> set[str]:
        free: set[str] = set()
        for i, stmt in enumerate(block):
            reads = _references(stmt.rhs)
            if stmt.kind == "repeat":
                # The until condition shares the lexical scope of the
                # body and reads its final bindings on each iteration.
                free.update(visit(stmt.body, bound | stmt.locals, reads))
                continue
            left = _references(stmt.lhs)
            # A branch-local recursive function captures the binding
            # introduced by this exact CLOSURE. Keep ordinary reads,
            # incoming captures and loop-carried cells separate.
            own_capture = (
                lift.v == "5.1"
                and lift.folder.paired_tests
                and len(stmt.lhs) == len(stmt.rhs) == 1
                and stmt.rhs[0].kind == "function"
                and (ref := stmt.lhs[0]).kind == "reg"
                and ref.text in isolated
                and ref.text in reads
                and ref.reg not in lift.cells
                and 0 <= stmt.pc < len(lift.code)
                and (op := lift.code[stmt.pc]).name == "CLOSURE"
                and op.a == ref.reg
                and lift.folder.first_capture.get(ref.reg) == stmt.pc
                and ref.reg in lift.ssa.cfg.effects[stmt.pc].reads
            )
            if (
                stmt.kind == "assign"
                and not stmt.local
                and len(left) == len(stmt.lhs)
                and left
                and left <= eligible
                and not left & (bound | free)
                and (own_capture or not left & reads)
                and all(
                    v.kind == "reg" and (v.reg >= 0 or v.text in names.field_slots)
                    for v in stmt.lhs
                )
                and all(initializer(block, i, n) for n in left)
            ):
                groups.append((stmt, left))
                bound.update(left)
            free.update((reads | left) - bound)
            for arm in (stmt.body, stmt.other):
                if arm:
                    free.update(visit(arm, bound | stmt.locals))
        if latch:
            free.update(latch - bound)
        return free

    # A register can be reused by both arms. Every read of its chosen
    # name must have a dominating declaration in the same lexical scope.
    free = visit(items, set())
    while True:
        size = len(free)
        for _, group in groups:
            if group & free:
                free.update(group)
        if size == len(free):
            break
    moved: set[str] = set()
    for stmt, group in groups:
        if not group & free:
            stmt.local = True
            moved.update(group)
    return [n for n in top if n not in moved]


def _local_lines(names: list[str]) -> list[str]:
    """Group hoisted declarations without moving or reordering initializers."""
    lines: list[str] = []
    for name in names:
        if not lines or len(lines[-1]) + len(name) + 2 > 96:
            lines.append("local " + name)
        else:
            lines[-1] += ", " + name
    return lines


def _declare_loops(items: list[Statement], lift: Lifter, jumps: bool, separate: set[str]) -> None:
    for s in items:
        if s.locals:
            declared = {x.text for x in s.lhs}
            # No hoisted declaration may consume the legacy iterator slots.
            pos = 0
            if s.body and s.body[0].local and s.body[0].pc == s.pc:
                declared.update(x.text for x in s.body[0].lhs)
                pos = 1
            local = _declare(
                s.body, s.locals, declared, jumps, lift.names.declaration_order, separate
            )
            if local and not jumps:
                local = _block_locals(s.body, lift, local)
            if local:
                s.body[pos:pos] = [
                    Statement("raw", s.pc, rhs=(Expr("raw", line),)) for line in _local_lines(local)
                ]
        _declare_loops(s.body, lift, jumps, separate)
        _declare_loops(s.other, lift, jumps, separate)


def _restore_placeholders(items: list[Statement], lift: Lifter) -> None:
    """Reuse recorded underscores only for unused results of one declaration."""
    placeholders = lift.names.placeholders
    if len(placeholders) < 2 or "_" not in placeholders:
        return
    # '_' is an ordinary variable. A read, assignment, capture or shadowed
    # global can make a repeated name observable. Require the first '_' to
    # be present already, and each renamed binding to occur only once.
    counts = Counter(
        part.text
        for outer in items
        for stmt in outer.walk()
        for expr in (*stmt.lhs, *stmt.rhs)
        for part in expr.walk()
        if part.kind in ("reg", "capture") and part.text in placeholders
    )
    for stmt in items:
        if not stmt.local or stmt.kind != "assign" or len(stmt.lhs) < 2:
            continue
        group = [x for x in stmt.lhs if x.kind == "reg" and x.text in placeholders]
        if (
            len(group) >= 2
            and any(x.text == "_" for x in group)
            and 0 <= stmt.pc < len(lift.code)
            and lift.code[stmt.pc].name in ("CALL", "VARARG")
            and all(
                counts[x.text] == 1
                and x.reg not in lift.captured
                and (value := lift.ssa.writes[stmt.pc].get(x.reg)) is not None
                and not lift.ssa.uses.get(value)
                for x in group
            )
        ):
            stmt.lhs = tuple(
                replace(x, text="_") if x.kind == "reg" and x.text in placeholders else x
                for x in stmt.lhs
            )


def _declarations(
    items: list[Statement], lift: Lifter, jumps: bool, *, fixed: int = 0
) -> list[str]:
    prelude = []
    local = "" if lift.compact else "local "
    if lift.pending_results and not lift.compact:
        prelude.append(f"local {lift.pending_results}")
    declared = set(lift.names.params[: lift.p.params + int(lift.vararg_name)])
    if fixed:
        prelude.append("local " + ", ".join(lift.names.regs[:fixed]))
        declared.update(lift.names.regs[:fixed])
    implicit_arg = lift.v == "5.1" and (
        lift.p.flags & 4
        or (
            lift.p.flags == 3
            and not lift.p.locals
            and lift.p.params < lift.p.stack
            and lift.names.params[lift.p.params] == "arg"
        )
    )
    if (implicit_arg or (lift.v == "5.0" and lift.p.flags)) and any(
        lift.p.params in (*e.reads, *e.writes) for e in lift.ssa.cfg.effects
    ):
        var = lift.names.params[lift.p.params]
        if lift.compact and lift.p.params in lift.spilled:
            lift.auxiliary_table = True
            prelude.append(f"{lift.names.spill}[{lift.index_text(lift.p.params)}] = arg")
        elif var != "arg":
            prelude.append(f"local {var} = arg")
        declared.add(var)
    for reg, cell in lift.cells.items():
        value = lift.names.params[reg] if lift.names.params[reg] in declared else ""
        prelude.append(f"{local}{cell} = {{{value}}}")
    # A wide frame can use all 200 locals for parameters. Folding may
    # have removed every spilled temporary, including in nested loops.
    if lift.auxiliary_table or (
        lift.spilled
        and any(
            node.reg in lift.spilled
            for item in items
            for stmt in item.walk()
            for expr in (*stmt.lhs, *stmt.rhs)
            for node in expr.walk()
        )
    ):
        # Copy incoming values before replacing a formal with the table.
        # Explicit keys preserve the register indices across nil arguments.
        saved = ", ".join(
            f"[{lift.index_text(reg)}] = {lift.names.params[reg]}"
            for reg in range(lift.p.params)
            if reg in lift.spilled
        )
        prefix = "local " if lift.spill_parameter is None else ""
        prelude.insert(0, f"{prefix}{lift.names.spill} = {{{saved}}}")
    if pad := lift.padding_helper:
        select_name = lift.names.chunk.builtin("select")
        unpack_name = lift.names.chunk.builtin("unpack")
        emit_values = lift.auxiliary("unpack_range")
        # TSETM does nothing for zero results. Otherwise the nils and
        # results must reach a single bulk copy. The temporary table only
        # has positive keys. Reading from 1-gap supplies exactly gap nils
        # without copying the open tuple through recursive stack frames.
        # LuaJIT's C stack has 8000 slots including unpack's three inputs.
        # For wider tuples only pass a table and two indices between calls.
        prelude.extend(
            [
                f"{local}function {emit_values}(t, first, last)",
                "  if last - first < 7997 then",
                f"    return {unpack_name}(t, first, last)",
                "  end",
                "  return t[first], t[first + 1], t[first + 2], t[first + 3],",
                "    t[first + 4], t[first + 5], t[first + 6], t[first + 7],",
                f"    {emit_values}(t, first + 8, last)",
                "end",
                f"{local}function {pad}(gap, ...)",
                f"  local count = {select_name}('#', ...)",
                "  if count == 0 then return end",
                f"  return {emit_values}({{...}}, 1 - gap, count)",
                "end",
            ]
        )
    if lift.helper and lift.v in ("5.0", "5.5"):
        # Both versions provide a counted argument table, implicit in 5.0
        # and explicitly named in 5.5. Preserve holes without a global lookup.
        varargs = "..." if lift.v == "5.0" else "...arg"
        prelude.extend(
            [
                f"{local}function {lift.helper}(t, offset, {varargs})",
                "  for i = 1, arg.n do",
                "    t[offset + i] = arg[i]",
                "  end",
                "end",
            ]
        )
    elif lift.helper:
        select_name = lift.names.chunk.builtin("select")
        prelude.extend(
            [
                f"{local}function {lift.helper}(t, offset, ...)",
                f"  for i = 1, {select_name}('#', ...) do",
                f"    t[offset + i] = {select_name}(i, ...)",
                "  end",
                "end",
            ]
        )
    separate: set[str] = set()
    if lift.reference_bindings:
        writes = Counter(
            t.text for outer in items for s in outer.walk() for t in s.lhs if t.kind == "reg"
        )
        separate = {name for name in lift.reference_bindings if writes[name] == 1}
    separate.update(lift.entry_slots)
    if not jumps:
        private_tables(items, lift)
    _declare_loops(items, lift, jumps, separate)
    # An isolated dead scope cannot jump over a live declaration.
    if jumps and unreachable_scopes(items, lift):
        jumps = False
    elif not jumps and lift.folder.jit:
        jit_skips(items, lift)
    top = _declare(
        items,
        set(lift.names.regs) | set(lift.names.scopes) | set(lift.names.field_slots),
        declared,
        jumps,
        lift.names.declaration_order,
        separate,
    )
    if top and not jumps:
        top = _block_locals(items, lift, top)
    if (
        lift.entry_slots
        and not prelude
        and not lift.spilled
        and len(lift.names.regs) + lift.names.extra_slots <= 145
    ):
        # Even an unused nil local contributes to the register numbers
        # of later expressions. Keep physical order across r9 / r10.
        initial = [n for n in lift.entry_slots if n not in declared]
        top = initial + [n for n in top if n not in initial]
    if not jumps:
        top = _close_reused_slots(items, lift, top)
    only_cells = len(prelude) == len(lift.cells)
    if top:
        if lift.folder.jit and not lift.p.locals:
            # Preserve the numeric order of hoisted stripped registers
            # even when --infer-names replaces one of the placeholders.
            order = {name: n for n, name in enumerate(lift.names.regs)}
            top.sort(key=lambda name: order.get(name, len(order)))
        prelude.extend(_local_lines(top))
    _restore_placeholders(items, lift)
    if not jumps:
        restore_scopes(items, lift)
        ordered_fields(items, lift)
        if only_cells and prelude and lift.folder.jit:
            defer_storage(items, lift, top, prelude)
    return prelude


def _close_reused_slots(items: list[Statement], lift: Lifter, top: list[str]) -> list[str]:
    """End a lexical scope before the next expression reuses its first slot."""
    if (
        not lift.folder.register_windows
        or lift.spilled
        or lift.compact
        or not any(s.local for s in items)
    ):
        return top
    first_use: dict[str, int] = {}
    last: dict[str, int] = {}
    moved: set[str] = set()
    for i, stmt in enumerate(items):
        for name in _nested_names([stmt]):
            first_use.setdefault(name, i)
            last[name] = i
    out: list[Statement] = []
    active: dict[int, int] = {}
    for i, stmt in enumerate(items):
        consumer = stmt
        if (
            active
            and stmt.kind == "goto"
            and i + 4 < len(items)
            and items[i + 1].kind == "raw"
            and items[i + 1].rhs[0].kind == "unreachable"
            and items[i + 2].kind == "do"
            and items[i + 3].kind == "label"
            and items[i + 3].dest == stmt.dest
        ):
            # The next live expression can reclaim a slot just before
            # the jump. The skipped block has its own private bindings.
            consumer = items[i + 4]
        # A debug-backed declaration can reuse a scratch slot even when
        # its initializer is a closure rather than a call.
        closed_scratch = False
        if (
            lift.v in ("5.4", "5.5")
            and lift.p.locals
            and stmt.kind == "assign"
            and stmt.local
            and stmt.lhs
            and stmt.lhs[0].kind == "reg"
            and stmt.lhs[0].reg in active
            and stmt.lhs[0].reg not in lift.cells
            and lift.names.starts.get((stmt.last + 1, stmt.lhs[0].reg)) == stmt.lhs[0].text
            and 0 <= stmt.start < len(lift.code)
            and stmt.lhs[0].reg in lift.ssa.writes[stmt.start]
            and stmt.lhs[0].reg not in lift.ssa.reads[stmt.start]
        ):
            reuse = stmt.lhs[0].reg
            first = active[reuse]
            region = out[first:]
            old = [v for part in region if part.local for v in part.lhs]
            if all(
                v.kind == "reg"
                and v.reg >= reuse
                and v.reg not in lift.cells
                and v.text not in lift.names.scopes
                and v.text not in lift.volatile
                and v.text not in lift.reference_bindings
                and last.get(v.text, i) < i
                for v in old
            ):
                out[first:] = [
                    Statement(
                        "do", region[0].pc, body=region, start=region[0].start, last=region[-1].last
                    )
                ]
                active = {k: j for k, j in active.items() if j < first}
                closed_scratch = True
        if (
            not closed_scratch
            and active
            and consumer.kind in ("assign", "call", "return")
            and consumer.rhs
            and (len(consumer.rhs) == 1 or consumer.kind == "return")
            and consumer.rhs[0].kind in ("call", "method")
            and consumer.rhs[0].pc >= 0
            and (op := lift.code[consumer.rhs[0].pc]).name in ("CALL", "TAILCALL")
            and op.a in active
            and (
                op.a in lift.ssa.writes[consumer.start]
                or op.a == lift.folder.method_base(consumer.start)
            )
            and op.a not in lift.ssa.reads[consumer.start]
        ):
            # This is the first reuse of the slot. Even if the proof
            # fails, a later call cannot close the same lifetime.
            first = active.pop(op.a)
            region = out[first:]
            old = [v for part in region if part.local for v in part.lhs]
            # With no symbols the next binding may reuse the printed
            # name as well as the slot. Its initializer must be private.
            replaceable = {v.text for v in old}
            fresh = {v.text for v in stmt.lhs}
            # A later immutable capture belongs to a subsequent slot
            # lifetime. The old local's slot can be reclaimed when the
            # whole call precedes that first capture.
            before_immutable_capture = (
                lift.folder.jit is not None
                and not lift.p.locals
                and consumer is stmt
                and len(stmt.lhs) == 1
                and stmt.lhs[0].text in replaceable
                and op.a in lift.folder.immutable_slots
                and op.a not in lift.cells
                and lift.folder.first_capture.get(op.a, -1) > stmt.last
                and bool(lift.folder.visible)
                and not lift.folder.visible[stmt.pc] & (1 << op.a)
                and lift.ssa.cfg.owner[region[0].pc] == lift.ssa.cfg.owner[stmt.pc]
            )
            replacement = (
                stmt.kind == "assign"
                and not stmt.local
                and op.name == "CALL"
                and op.c == len(stmt.lhs) + 1
                and len(fresh) == len(stmt.lhs) > 0
                and not fresh & (_references(stmt.rhs) | lift.nil_slots)
                and (before_immutable_capture or not fresh & lift.volatile)
                and all(
                    v.kind == "reg"
                    and v.reg == op.a + j
                    and (before_immutable_capture or v.reg not in lift.captured)
                    and (v.text in replaceable or (first_use.get(v.text) == i and v.text in top))
                    for j, v in enumerate(stmt.lhs)
                )
            )
            if old and all(
                v.kind == "reg"
                and v.reg >= op.a
                and (
                    v.reg not in lift.captured
                    or v.reg in lift.inactive_captures
                    or (before_immutable_capture and replacement and v.reg == op.a)
                )
                and (last.get(v.text, -1) < i or (replacement and v.text in fresh))
                and (v.text not in lift.names.scopes or lift.names.scopes[v.text][1] == stmt.start)
                for v in old
            ):
                out[first:] = [
                    Statement(
                        "do", region[0].pc, body=region, start=region[0].start, last=region[-1].last
                    )
                ]
                active = {k: j for k, j in active.items() if j < first}
                if replacement:
                    stmt.local = True
                    moved.update(fresh)
        if stmt.kind not in ("assign", "call", "return") or stmt.body or stmt.other:
            active.clear()
        elif stmt.local and stmt.lhs and stmt.lhs[0].kind == "reg" and stmt.lhs[0].reg >= 0:
            active[stmt.lhs[0].reg] = len(out)
        out.append(stmt)
    end = lift.folder.final_slots
    if end is not None and end in active and out[-1].last == len(lift.code) - 2:
        start = active[end]
        region = out[start:]
        if all(
            v.kind == "reg"
            and v.reg >= end
            and v.reg not in lift.captured
            and (
                v.text not in lift.names.scopes
                or lift.names.scopes[v.text][1] == len(lift.code) - 1
            )
            for part in region
            if part.local
            for v in part.lhs
        ):
            out[start:] = [
                Statement(
                    "do", region[0].pc, body=region, start=region[0].start, last=region[-1].last
                )
            ]
    items[:] = out
    return [name for name in top if name not in moved]


def _early_sections(
    items: list[Statement], lift: Lifter, flag: str | None, raw: Prototype
) -> list[Statement]:
    """2.4 to 3.0 end the main chunk's lexical scope at each function.

    A local declared before a named function is forgotten by the compiler
    but still takes up a stack slot. Close synthetic temporaries in a
    conditional block and start new declarations in the next section.
    """
    from ..stack.frames import frames
    from ..stack.model import StackPrototype
    from ..stack.source import prepare

    version = lift.p.stack_version
    assert version is not None and isinstance(raw, StackPrototype)
    levels = frames(raw, version)
    incoming = 0
    result: list[Statement] = []
    start = 0
    for j in range(len(items) + 1):
        definition = items[j] if j < len(items) else None
        if definition and not (
            definition.kind == "assign"
            and len(definition.rhs) == 1
            and definition.rhs[0].kind == "function"
        ):
            continue
        section = items[start:j]
        outgoing = 0
        if definition:
            site = levels[native(lift.p, definition.pc)]
            if site and site.after:
                outgoing = site.after.top
        # The writer resets its symbol table without clearing live stack
        # entries. A declaration without initializers emits ADJUST, which
        # reuses that prefix and trims any extra synthetic temporaries.
        fixed = max(incoming, outgoing)
        if section or fixed:
            prelude = _declarations(section, lift, bool(flag), fixed=fixed)
            if flag:
                prelude.insert(0, "local " + flag)
            section[:0] = [Statement("raw", -1, rhs=(Expr("raw", line),)) for line in prelude]
            prepare(section, version, lift.names.allocate)
            if (
                not outgoing
                and definition
                and (prelude or any(s.local for s in section))
                and not _references(definition.lhs)
            ):
                result.append(Statement("if", -1, rhs=(Expr("literal", "1"),), body=section))
            else:
                result.extend(section)
        if definition:
            prepare([definition], version, lift.names.allocate)
            result.append(definition)
        incoming = outgoing
        start = j + 1
    return result


def decompile(
    chunk: Chunk,
    *,
    table: OpcodeTable | None = None,
    annotate: bool = False,
    strict: bool = False,
    function: str | None = None,
    infer_names: bool = False,
    use_patterns: bool = True,
    jit_live_tables: bool = False,
    capture_layout: bool = False,
) -> str:
    """Return recovered source. For line origins and caveats use reconstruct()."""
    return reconstruct(
        chunk,
        table=table,
        annotate=annotate,
        strict=strict,
        source_map=False,
        function=function,
        infer_names=infer_names,
        use_patterns=use_patterns,
        jit_live_tables=jit_live_tables,
        capture_layout=capture_layout,
    ).source


def reconstruct(
    chunk: Chunk,
    *,
    table: OpcodeTable | None = None,
    annotate: bool = False,
    strict: bool = False,
    source_map: bool = True,
    function: str | None = None,
    infer_names: bool = False,
    use_patterns: bool = True,
    jit_live_tables: bool = False,
    capture_layout: bool = False,
) -> Reconstruction:
    """Reconstruct source and optional native PC mappings, without running a VM."""
    rejected: set[tuple[str, int]] = set()
    boxed_loops: set[str] = set()
    boxed_recursive: set[str] = set()
    boxed_closed: set[str] = set()
    # A nested closure may already contain a proposed parent name when
    # folding reveals that the physical slot serves multiple bindings.
    # Re-render from the original chunk with ambiguous suggestions excluded.
    while True:
        before = len(rejected) + len(boxed_loops) + len(boxed_recursive) + len(boxed_closed)
        result = _reconstruct(
            chunk,
            table=table,
            annotate=annotate,
            source_map=source_map,
            function=function,
            infer_names=infer_names,
            use_patterns=use_patterns,
            jit_live_tables=jit_live_tables,
            capture_layout=capture_layout,
            excluded=rejected,
            boxed_loops=boxed_loops,
            boxed_recursive=boxed_recursive,
            boxed_closed=boxed_closed,
        )
        if len(rejected) + len(boxed_loops) + len(boxed_recursive) + len(boxed_closed) == before:
            if strict:
                result.require_strict()
            return result


def _reconstruct(
    chunk: Chunk,
    *,
    table: OpcodeTable | None,
    annotate: bool,
    source_map: bool,
    function: str | None,
    infer_names: bool,
    use_patterns: bool,
    jit_live_tables: bool,
    capture_layout: bool,
    excluded: set[tuple[str, int]],
    boxed_loops: set[str],
    boxed_recursive: set[str],
    boxed_closed: set[str],
) -> Reconstruction:
    if chunk.inspection_only:
        raise ReconstructionError(f"source recovery unavailable for {chunk.version}, use --disasm")
    whole = chunk
    legacy_order = physical_order(whole)
    compiler_profile = profile(chunk) if use_patterns and table is None else None
    decisions: list[Evidence] = []
    rejected: list[Evidence] = []
    root, proto = resolve(chunk, function)
    standalone = root != "main"
    if capture_layout and (not standalone or not proto.upvalues or len(proto.upvalues) > 200):
        raise ReconstructionError("capture layout requires a selected child with 1 to 200 upvalues")
    if standalone:
        chunk = replace(chunk, main=proto)
    original = chunk
    issues: list[Diagnostic] = []
    frames: dict[str, list[Origin]] = {}
    hints: list[NameHint] = []
    helpers: Counter[str] = Counter()
    wrapped: set[str] = set()
    missing = (
        [k for k in chunk.symbols.missing_lines if k == root or k.startswith(root + ".")]
        if chunk.symbols
        else []
    )
    if missing:
        issues.append(
            Diagnostic(
                "partial-symbols",
                f"no trusted lines for {len(missing)} functions",
            )
        )
    if chunk.is_stack:
        from ..stack.lower import IR_TABLE as stack_table
        from ..stack.lower import lower as lower_stack

        if table is not None:
            raise ReconstructionError("register opcode tables cannot decode stack bytecode")
        chunk = lower_stack(chunk)
        table = stack_table
    if chunk.is_jit:
        from ..jit.lower import IR_TABLE, lower

        if table is not None:
            raise ReconstructionError("PUC-Lua opcode tables cannot decode LuaJIT")
        chunk = lower(chunk)
        table = IR_TABLE
    luau_rows = {}
    luau_paths: dict[str, str] = {}
    if chunk.is_luau:
        from ..luau.disasm import listing as luau_listing
        from ..luau.lower import IR_TABLE as luau_table
        from ..luau.lower import lower as luau_lower

        if table is not None:
            raise ReconstructionError("PUC-Lua opcode tables cannot decode Luau")
        if annotate:
            luau_rows = {
                f["path"]: f["instructions"]
                for f in luau_listing(whole, function=root)["functions"]
            }
        chunk = luau_lower(chunk)
        table = luau_table
        canonical = {getattr(p, "index", None): key for key, p in whole.main.walk()}
        luau_paths = {key: canonical[p.native_id] for key, p in chunk.main.walk()}
        if len(set(luau_paths.values())) < len(luau_paths):
            issues.append(
                Diagnostic(
                    "shared-prototype",
                    "one prototype is emitted in multiple lexical contexts",
                    severity="info",
                )
            )
        if any(p.extended_literals for _, p in chunk.main.walk()):
            issues.append(
                Diagnostic(
                    "luau-literal", "special literals need matching integer or vector support"
                )
            )
    if original.stripped and not original.symbols:
        issues.append(
            Diagnostic(
                "stripped", "original names and source lines are unavailable", severity="info"
            )
        )
    version = chunk.version
    reserved: set[str] = set()
    iterator_globals: dict[str, dict[str, int]] = {}
    nested_globals: dict[str, set[str]] = {}
    if original.is_luau and any(
        v.startswith("vector.") for _, p in chunk.main.walk() for v in p.extended_literals.values()
    ):
        reserved.add("vector")
    if version <= "5.1":
        for path, proto in chunk.main.walk():
            for inst in instructions(proto, version, table):
                if inst.name in ("GETGLOBAL", "SETGLOBAL") and inst.bx < len(proto.constants):
                    key = proto.constants[inst.bx]
                    if name := global_identifier(key, chunk.header.variant):
                        reserved.add(name)
                        if original.is_jit and name in ("next", "pairs"):
                            # Only the final bare access can safely be
                            # hidden by a declaration in this frame.
                            iterator_globals.setdefault(path, {})[name] = (
                                inst.pc if inst.name == "GETGLOBAL" else -1
                            )
        for frame, accesses in iterator_globals.items():
            ancestor = frame
            while ancestor != "main":
                ancestor = ancestor.rpartition(".")[0]
                nested_globals.setdefault(ancestor, set()).update(accesses)
    # Suggested labels must not turn a future bare global into an
    # explicit _ENV access. That would change which expression and
    # declaration patterns apply, including inside nested functions.
    global_keys: set[str] = set()
    if infer_names and version > "5.1":
        for _, proto in chunk.main.walk():
            for ins in instructions(proto, version, table):
                if ins.name not in ("GETTABUP", "SETTABUP"):
                    continue
                key = ins.c if ins.name == "GETTABUP" else ins.b
                index = key if ins.modern else key - ins.rk_base
                if 0 <= index < len(proto.constants):
                    value = proto.constants[index]
                    if isinstance(value, bytes) and (label := identifier(value)):
                        global_keys.add(label)
    scope = ChunkNames(reserved, version)
    if jit_live_tables and original.is_jit:
        scope.aliases["unpack"] = scope.reserve("unpack_values")
        scope.aliases["next"] = scope.reserve("next_key")
    if original.is_luau:
        scope.aliases["rawequal"] = scope.reserve("same_value")
        scope.aliases["table.pack"] = scope.reserve("pack_results")
        scope.aliases["table.unpack"] = scope.reserve("unpack_results")
    initial = []
    if original.is_luau:
        # A DUPCLOSURE template belongs to its native parent prototype,
        # across calls of that parent and all its expanded lexical sites.
        # A per-call cache would change equality of captured functions.
        cache = ""
        for _, owner in chunk.main.walk():
            for slot in owner.shared_closures:
                if not owner.children[slot].upvalues:
                    continue
                if not cache:
                    cache = scope.reserve("closure_instances")
                    initial.append(f"local {cache} = {{}}")
                scope.closure_cache.setdefault(
                    (owner.native_id, slot), f"{cache}[{len(scope.closure_cache) + 1}]"
                )
    ups = []
    parameters: list[str] = []
    # A selected child has no enclosing function. Make its external bindings
    # explicit, keeping a separate cell for each upvalue, in wire order.
    # Very wide closure environments would exceed Lua's parameter limit.
    capture_table = standalone and not capture_layout and len(chunk.main.upvalues) > 180
    if capture_table:
        parameters.append(scope.reserve("capture_values"))
    for idx, _u in enumerate(chunk.main.upvalues):
        if standalone:
            if capture_table:
                ups.append(f"{parameters[0]}[{idx + 1}]")
            else:
                label = identifier(_u.name)
                if (
                    not label
                    or label in ("arg", "global")
                    or len(label) > 100
                    or (label == "_ENV" and version <= "5.1")
                ):
                    label = f"upvalue_{idx}"
                name = scope.reserve(label)
                parameters.append(name)
                ups.append("%" + name if original.is_stack else name)
            continue
        if idx == 0 and version > "5.1":
            if _u.name not in (None, b"_ENV", b""):
                issues.append(
                    Diagnostic(
                        "external-upvalue",
                        "the first upvalue was not named _ENV in the debug records",
                    )
                )
            ups.append("_ENV")
        else:
            issues.append(
                Diagnostic(
                    "external-upvalue", f"initial value of top-level upvalue {idx} is unavailable"
                )
            )
            name = scope.reserve(f"upvalue_{idx}")
            ups.append(name)
            initial.append("local " + name)

    paths = {id(p): path for path, p in chunk.main.walk()}
    upvalue_writes: dict[int, set[int]] = {}

    def emit(
        p: Prototype,
        bindings: list[str],
        occupied: set[str],
        depth: int,
        previous: dict[str, str] | None = None,
    ) -> str:
        path = paths[id(p)]
        ssa = analyze(
            p,
            version,
            table,
            header=chunk.header,
            inactive=version >= "5.1" and not original.is_luau and not p.stack_version,
        )
        # A nested local may shadow an unrelated local, but never one
        # referenced as an upvalue or a 5.1 bare global.
        bound_names = {name.partition("[")[0] for name in bindings}
        # A child that uses a renamed upvalue must still reserve the old
        # placeholder. Otherwise a child register can lose its collision
        # suffix, changing the order of hoisted declarations there.
        inherited = {key: old for key, old in (previous or {}).items() if key in bound_names}
        bound_names.update(inherited.values())
        if p.stack_version:
            bound_names.update(name.removeprefix("%") for name in bindings)
            bound_names.update(occupied)
        names = Names(p, ssa, scope, bound_names, depth)
        # Lua 5.1's compatibility parser reserves arg after the fixed
        # parameters. A function using ... keeps the slot but enters with nil.
        restored_arg = False
        if (
            version == "5.1"
            and not p.native_pcs
            and not p.locals
            and p.params < p.stack
            and "arg" not in names.used
        ):
            if p.flags == 3 and p.stack <= 145 and (path, p.params) not in excluded:
                uses = ssa.uses.get((p.params, 0), ())
                restored_arg = (
                    bool(uses)
                    and not any(p.params in writes for writes in ssa.writes)
                    and all(ssa.cfg.code[pc].name != "CLOSURE" for pc in uses)
                )
            if p.flags == 7 or restored_arg:
                names.regs[p.params] = names.params[p.params] = names.allocate("arg")
        aliases = {}
        specialized_iterators: set[int] = set()
        if original.is_jit:
            blocked = bound_names | nested_globals.get(path, set())
            accesses = iterator_globals.get(path, {})
            aliases = iterator_aliases(
                p,
                ssa,
                names,
                {
                    label: pc
                    for label, pc in accesses.items()
                    if pc >= 0
                    and label not in blocked
                    and (path, ssa.cfg.code[pc].a) not in excluded
                },
                blocked | accesses.keys(),
            )
            specialized_iterators = stripped_iterators(
                p,
                ssa,
                names,
                blocked | accesses.keys(),
                set(aliases) | {reg for fn, reg in excluded if fn == path},
            )
        proposals = (
            {
                reg: hint
                for reg, hint in suggestions(p, ssa).items()
                if (path, reg) not in excluded
                and reg not in aliases
                and reg not in specialized_iterators
                and not (restored_arg and reg == p.params)
            }
            if infer_names
            else {}
        )
        for reg, (suggestion, _, _) in proposals.items():
            # LuaJIT predicts specialized generic iteration by *spelling*.
            # Never turn a guessed local or upvalue into an ISNEXT trigger.
            if original.is_jit and suggestion in ("pairs", "next"):
                suggestion += "_value"
            proposed = names.allocate(suggestion, avoid=global_keys)
            names.declaration_order[proposed] = names.regs[reg]
            names.regs[reg] = proposed
        lift = Lifter(
            p,
            ssa,
            version,
            chunk.header.variant,
            names,
            bindings,
            lambda child, bound, used: emit(
                child,
                bound,
                used | occupied,
                depth + 1,
                inherited | names.declaration_order if infer_names else None,
            ),
            compiler_profile,
            infer_loop_captures=path not in boxed_loops,
            infer_recursive_siblings=path not in boxed_recursive,
            infer_closed_captures=path not in boxed_closed,
        )
        lift.outer_names = occupied
        if legacy_order and p.templates:
            lift.folder.legacy_order = LegacyOrder(p, ssa, live=jit_live_tables)
            lift.folder.private_arguments.update(lift.folder.legacy_order.returned_tree())
        if original.is_jit and not jit_live_tables and p.templates:
            mark_record_prefixes(lift.folder)
        flat = lift.run()
        if version == "5.1" and not p.native_pcs and not p.stack_version:
            recover_return_joins(lift.folder, flat)
        if version in ("5.4", "5.5"):
            capture_attributes(lift, upvalue_writes)
        # Pattern evidence uses original paths now. Diagnostics and map
        # rows are rebased once, after every selected child is rendered.
        origin_path = luau_paths.get(path, root + path[4:])
        decisions.extend(lift.guidance.evidence(p, origin_path))
        rejected.extend(m.evidence(p, origin_path) for m in lift.guidance.conflicts)
        wrapped.update(f"{path}.{n}" for n in lift.wrapped_children)
        for pc in lift.folder.falsy_tests:
            issues.append(
                Diagnostic(
                    "falsy-alternative",
                    "both branches reach the same field value, so nil represents a falsy "
                    "alternative that the compiler cannot distinguish from false",
                    path,
                    native(p, pc) + 1,
                    "info",
                )
            )
        for risky in lift.excess_iterators:
            issues.append(
                Diagnostic(
                    "legacy-iterator",
                    "excess iterator expressions expose compiler-specific frame slots and can depend on garbage collection timing",
                    path,
                    native(p, risky) + 1,
                )
            )
        dead = frozenset(pc for pc, block in enumerate(ssa.cfg.owner) if block not in ssa.cfg.idom)
        if version == "5.0" and dead:
            flat, omitted = unreachable_guards50(flat, dead)
            for start, last in omitted:
                issues.append(
                    Diagnostic(
                        "unreachable-condition",
                        f"unreachable loop test at PCs {start + 1} through {last + 1} omitted from source",
                        path,
                        start + 1,
                        "info",
                    )
                )
        struct = Structurer(
            flat,
            lift.code,
            dead,
            allocate=names.allocate,
            native_pcs=p.native_pcs,
            loop_hints=p.loop_hints,
            preserve_branches=lift.folder.register_windows or version in ("5.4", "5.5"),
            jump_bases=p.jit_jump_bases if lift.folder.jit else None,
            rotated_while=version == "5.0" or p.stack_version in ("3.1", "3.2"),
        )
        items = struct.run()
        named_slots = set(names.scopes)
        named_slots.update(lift.entry_slots)
        if lift.folder.register_windows:
            # Stripping debug data cannot turn a formal parameter into
            # a temporary. Keep a final reassignment to its original slot.
            named_slots.update(names.params[: p.params])
        struct.labels = simplify(
            items,
            lift.folder,
            named_slots,
            retained=set(lift.guidance.retain) | lift.folder.retained_slots,
            historical=bool(p.stack_version),
            jit_dead=dead if original.is_jit else frozenset(),
        )
        lift.folder.guarded_calls(items)
        if original.is_jit and struct.labels:
            struct.labels = jit_table_fallbacks(items, lift.folder, live=jit_live_tables)
        if lift.folder.register_windows and not lift.compact:
            if not recover_values(lift.folder, items, lift.helper):
                lift.helper = None
        if original.is_jit:

            def padding_name() -> str:
                if lift.padding_helper is None:
                    lift.padding_helper = lift.auxiliary("pad_results")
                return lift.padding_helper

            gaps = trimmed_open_lists(lift.folder, items, padding_name if jit_live_tables else None)
            for pc, width in sorted(gaps.items()):
                message = (
                    f"deferred {width} nil slots until the open tail returns to preserve the dumped array border"
                    if jit_live_tables
                    else f"restored {width} nil slots from TSETM. Direct source execution can change the array border. Use --jit-live-tables to defer padding"
                )
                issues.append(
                    Diagnostic("jit-open-holes", message, path, native(p, pc) + 1, "info")
                )

        if lift.helper or lift.padding_helper:
            helpers[path] = int(bool(lift.helper)) + 2 * int(bool(lift.padding_helper))
        if original.is_jit and any(h.dump_nil_keys for h in p.jit_tables.values()):
            erased = {
                part.pc
                for node in items
                for stmt in node.walk()
                for expr in (*stmt.lhs, *stmt.rhs)
                for part in expr.walk()
                if part.kind == "literal" and part.text == ERASED_VALUE
            }
            for pc in sorted(erased):
                issues.append(
                    Diagnostic(
                        "template-overwrite",
                        "a temporary template value was erased during compilation. "
                        "The marked false is a placeholder for that unknown value",
                        path,
                        native(p, pc) + 1,
                        "info",
                    )
                )
        if p.stack_version:
            from ..stack.source import fold_guards

            fold_guards(items, ssa)
        _loop_variables(items, lift)
        if proposals:
            used = _nested_names(items)
            observed = surviving_slots(items, ssa, names.regs)
            origin = luau_paths.get(path, root + path[4:])
            for reg, (_, pc, reason) in proposals.items():
                label = names.regs[reg]
                if label in used and observed.get(reg) != {pc}:
                    excluded.add((path, reg))
                elif label in used:
                    hints.append(NameHint(origin, reg, label, native(p, pc) + 1, reason))
        params = names.params[: p.params]
        if p.variadic(version):
            params.append("..." + (names.params[p.params] if lift.vararg_name else ""))
        lines: list[str] = []
        mapping = LineMap(path, lift, frames) if source_map else None
        if annotate and original.is_luau:
            for row in luau_rows[luau_paths[path]]:
                if mapping:
                    mapping.rows.append(Origin(path, "annotation", row["pc"] - 1))
                lines.append(
                    f"-- {row['pc']:4} [{row['line'] or '-'}] {row['name']} {row['operands']}".rstrip()
                )
        elif annotate and original.is_stack:
            from ..stack.model import StackPrototype

            raw = dict(original.main.walk())[path]
            if not isinstance(raw, StackPrototype):
                raise ReconstructionError("expected native stack rows")
            for index, row in enumerate(raw.rows):
                if mapping:
                    mapping.rows.append(Origin(path, "annotation", index))
                position = raw.lines[index] if raw.lines else 0
                lines.append(
                    f"-- {index + 1:4} [{position or '-'}] {row.name} {row.operands}".rstrip()
                )
        elif annotate and not original.is_jit:
            for i in lift.code:
                if mapping:
                    mapping.rows.append(Origin(path, "annotation", i.pc))
                line = str(p.lines[i.pc]) if p.lines else "-"
                lines.append(f"-- {i.pc + 1:4} [{line}] {i.name} {operands(i)}".rstrip())
        flag = None
        if version <= "5.1" and not original.is_jit and struct.labels:
            _redirect_continues(items, len(flat) + 1)
            for s in (stmt for item in items for stmt in item.walk()):
                if (
                    s.kind == "goto"
                    and s.dest is not None
                    and s.dest < len(flat)
                    and flat[s.dest].pc <= s.pc
                ):
                    raise ReconstructionError(
                        f"pc {s.pc + 1}: unstructured Lua {version} backward edge"
                    )
            flag = lift.auxiliary("skip_to")
            # A generated label can be the compiler's first use of a
            # numeric constant. Match the prototype's numeric type.
            items = forward_skips(items, flag, lift.index_text)
        early_main = not depth and p.stack_version is not None and p.stack_version < "3.1"
        if early_main:
            items = _early_sections(items, lift, flag, original.main)
        else:
            if flag and not lift.compact:
                lines.append(f"local {flag}")
            lines.extend(_declarations(items, lift, bool(struct.labels)))
        if specialized_iterators:
            used = {
                name
                for item in items
                for stmt in item.walk()
                for name in _references((*stmt.lhs, *stmt.rhs))
            }
            for reg in sorted(specialized_iterators):
                label = names.regs[reg]
                if label in used:
                    issues.append(
                        Diagnostic(
                            "iterator-spelling",
                            f"used {label} to preserve LuaJIT iterator specialization. "
                            "The original binding name is unavailable",
                            path,
                            severity="info",
                        )
                    )
        for reg, (pc, name) in aliases.items():
            if not any(
                s.kind == "assign"
                and s.local
                and s.pc == pc
                and len(s.lhs) == len(s.rhs) == 1
                and s.lhs[0].text == name
                and s.rhs[0].kind == "name"
                and s.rhs[0].text == name
                for item in items
                for s in item.walk()
            ):
                # A hoisted declaration would hide the global on the
                # right-hand side. Rebuild the tree without this alias.
                excluded.add((path, reg))
            elif not p.locals:
                issues.append(
                    Diagnostic(
                        "iterator-alias",
                        f"used {name} for a local loaded from that global to preserve LuaJIT "
                        "ISNEXT. The original identifier is unavailable",
                        path,
                        native(p, pc) + 1,
                        "info",
                    )
                )
        if source_order := lift.folder.legacy_order:
            if not lift.compact:
                records = RecordHelpers()
                layout = record_layouts(source_order, items, records, lift.auxiliary)
                for pc, (code, message) in sorted(layout.items()):
                    issues.append(Diagnostic(code, message, path, native(p, pc) + 1, "info"))
                if records.functions:
                    helpers[path] += records.functions
                lines.extend(records.declarations(lift.names.chunk))
            source_order.restore_insertions(items)
            for site in sorted(source_order.nested_sites):
                message = (
                    "kept nested LuaJIT field writes separate for direct execution"
                    if source_order.live
                    else "object order indicates a nested LuaJIT constructor. "
                    "Use --jit-live-tables to keep dynamic writes separate"
                )
                issues.append(
                    Diagnostic("template-nesting", message, path, native(p, site) + 1, "info")
                )
            for site in sorted(source_order.iteration_sites):
                if site in source_order.insertions:
                    message = (
                        "targeted loaded LuaJIT iteration order using computed keys. "
                        "The empty string concatenations are generated"
                    )
                elif site in source_order.live_sites:
                    message = (
                        "targeted loaded LuaJIT iteration order. Recompiling can change the dump"
                    )
                elif site in source_order.unmatched_live_sites:
                    message = (
                        "could not reproduce loaded LuaJIT iteration order as a literal constructor"
                    )
                else:
                    message = (
                        "the table reader can change key iteration order. Use --jit-live-tables "
                        "when running the source directly"
                    )
                issues.append(
                    Diagnostic("template-iteration", message, path, native(p, site) + 1, "info")
                )
            inferred = source_order.changed | {
                pc for pc, _ in lift.folder.consumed if pc in source_order.stores
            }
            if inferred:
                issues.append(
                    Diagnostic(
                        "template-order",
                        "inferred literal field placement using LuaJIT table node order. "
                        "Other insertion orders can produce the same dump",
                        path,
                        native(p, min(inferred)) + 1,
                        "info",
                    )
                )
        if mapping:
            mapping.rows.extend(
                Origin(path, "prelude") for _ in range(len(lines) - len(mapping.rows))
            )
        if p.stack_version and not early_main:
            from ..stack.source import prepare

            prepare(items, p.stack_version, names.allocate)
            if p.unreachable_children:
                from ..stack.source import retain_children

                retain_children(items, lift)
                for pc in p.unreachable_children.values():
                    issues.append(
                        Diagnostic(
                            "unreachable-closure",
                            "the body is retained in a disabled block with placeholder captures",
                            path,
                            pc + 1,
                            "info",
                        )
                    )
        if lift.shared_definitions:
            items[:0] = lift.shared_definitions
        sparse_tables, open_templates, closed_templates = preserve_sparse_tables(lift.folder, items)
        if original.version == "LuaJIT 2.1":
            for pc in iterated_records(p, ssa):
                issues.append(
                    Diagnostic(
                        "jit-traversal",
                        "possible traversal through pairs or next. Direct source, a loaded dump "
                        "and separate LuaJIT runs can visit the same keys in different orders",
                        path,
                        native(p, pc) + 1,
                        "info",
                    )
                )
        for pc in sorted(preserve_iterated_hashes(lift.folder, items)):
            issues.append(
                Diagnostic(
                    "iterated-template",
                    "emitted separate writes to restore the empty hash part of a table "
                    "used by pairs. Iteration order can depend on the runtime",
                    path,
                    native(p, pc) + 1,
                    "info",
                )
            )
        for pc in sorted(sparse_tables):
            issues.append(
                Diagnostic(
                    "serialized-array-border",
                    "used compile-time placeholders and keyed nils to preserve the dumped "
                    "array storage when a sparse table is extended",
                    path,
                    native(p, pc) + 1,
                    "info",
                )
            )
        for pc in sorted(open_templates):
            issues.append(
                Diagnostic(
                    "open-template-border",
                    "used a compile-time nil reservation to preserve the dumped array border "
                    "without closing the open list tail",
                    path,
                    native(p, pc) + 1,
                    "info",
                )
            )
        for pc in sorted(closed_templates):
            issues.append(
                Diagnostic(
                    "closed-template-border",
                    "used indexed fields to preserve the dumped array border "
                    "and the original single-value stores",
                    path,
                    native(p, pc) + 1,
                    "info",
                )
            )
        if restored_arg and not any(
            part.kind == "vararg"
            for item in items
            for stmt in item.walk()
            for expr in (*stmt.lhs, *stmt.rhs)
            for part in expr.walk()
        ):
            # Without ... in this function, recompilation initializes arg
            # as a table. Keep the explicit nil binding in that case.
            excluded.add((path, p.params))
        if names.loop_captures and not declared_loop_captures(items, lift):
            # Hoisting would share a mutable upvalue between iterations.
            # Re-render with fresh cells when lexical placement fails.
            boxed_loops.add(path)
        if names.closed_captures and not declared_closed_captures(items, lift):
            # A hoisted declaration keeps the value alive past CLOSE.
            boxed_closed.add(path)
        if names.recursive_siblings:
            # The intended local scope did not survive statement folding.
            boxed_recursive.add(path)
        lines.extend(render(items, record=mapping.record if mapping else None))
        if mapping:
            frames[path] = mapping.rows
        if not depth and not p.params and not lift.vararg_name:
            return "\n".join(lines)
        definition = "function(" + ", ".join(params) + ")\n"
        definition += "".join("  " + line + "\n" for line in lines) + "end"
        if not depth:
            wrapped.add("main")
            if mapping:
                frames[path] = [Origin(path, "wrapper"), *mapping.rows, Origin(path, "delimiter")]
            return "return (" + definition + ")(...)"
        return definition

    try:
        bridge = None
        if capture_layout:
            from .capture_layout import layout

            bridge = layout(original, ups, scope)
            parameters = bridge.parameters
        result = emit(chunk.main, ups, reserved, int(standalone))
        if standalone:
            if original.is_stack and original.version < "3.1":
                name = scope.reserve("recovered_function")
                result = "function " + name + result.removeprefix("function")
                issues.append(
                    Diagnostic(
                        "named-export", f"early Lua exports the global {name}", severity="info"
                    )
                )
            else:
                result = "return " + result
            if source_map:
                frames["main"] = [
                    Origin("main", "wrapper"),
                    *frames["main"],
                    Origin("main", "delimiter"),
                ]
            if parameters:
                indent = "    " if bridge else "  "
                nested = indent + result.replace("\n", "\n" + indent)
                factory_setup: list[str] = []
                endings = ["end"]
                if bridge:
                    factory_setup = bridge.setup
                    endings.insert(0, "  end)()")
                    issues.append(
                        Diagnostic(
                            "capture-layout",
                            "generated a lexical parent for the original capture slots",
                            severity="info",
                        )
                    )
                if capture_table:
                    # Treat the input table as arguments, just like positional
                    # captures. Each factory call owns its mutable bindings.
                    values = parameters[0]
                    cells = scope.reserve("capture_cells")
                    loop_index = scope.reserve("capture_index")
                    factory_setup = [
                        f"  local {cells} = {{}}",
                        f"  for {loop_index} = 1, {len(ups)} do",
                        f"    {cells}[{loop_index}] = {values}[{loop_index}]",
                        "  end",
                        f"  {values} = {cells}",
                    ]
                signature = f"return function({', '.join(parameters)})"
                result = "\n".join([signature, *factory_setup, nested, *endings])
                if source_map:
                    frames["main"] = [
                        *(Origin("main", "wrapper") for _ in range(1 + len(factory_setup))),
                        *frames["main"],
                        *(Origin("main", "delimiter") for _ in endings),
                    ]
                note = (
                    f"supply one table with slots 1 through {len(ups)}"
                    if capture_table
                    else f"supply {len(ups)} upvalue arguments in slot order"
                )
                issues.append(Diagnostic("capture-factory", note, severity="info"))
    except RecursionError as exc:
        raise ReconstructionError(
            "function or expression nesting exceeds the emission limit"
        ) from exc
    live_padding = jit_live_tables and any(
        d.code in ("jit-open-holes", "jit-record-tail") for d in issues
    )
    for alias, builtin in scope.builtins.items():
        issues.append(
            Diagnostic(
                "jit-live-helper"
                if live_padding and builtin in ("select", "unpack", "next")
                else "standard-helper",
                f"requires the standard {builtin} function at chunk entry",
            )
        )
        initial.append(f"local {alias} = {builtin}")
    text = "\n".join([*initial, result])
    rows = (
        [Origin("main", "prelude") for _ in initial] + frames.get("main", []) if source_map else []
    )
    if not result and source_map:
        rows.append(Origin("main", "empty"))
    text = text or "-- empty chunk"
    if luau_paths:
        rows = [replace(row, path=luau_paths[row.path]) for row in rows]
        issues = [replace(issue, function=luau_paths[issue.function]) for issue in issues]
        hints = list(dict.fromkeys(hints))
    elif standalone:
        rows = [replace(row, path=root + row.path[4:]) for row in rows]
        issues = [replace(issue, function=root + issue.function[4:]) for issue in issues]
    if original.is_jit and annotate:
        from ..jit.disasm import disassemble

        positions: dict[int, tuple[str, int | None]] = {}
        comments = disassemble(
            whole, function=root, positions=positions if source_map else None
        ).splitlines()
        text = "\n".join("-- " + line for line in comments) + "\n" + text
        if source_map:
            annotations = []
            for n in range(len(comments)):
                function_path, at = positions.get(n, (root, None))
                annotations.append(
                    Origin(function_path, "annotation" if at is not None else "listing", at)
                )
            rows = annotations + rows
    result_map = make_map(whole, text, rows, issues, root=root) if source_map else None
    evidence = tuple(dict.fromkeys(decisions))
    conflicts = tuple(dict.fromkeys(rejected))
    if (evidence or conflicts) and result_map is not None:
        result_map["compiler_profile"] = compiler_profile
        result_map["pattern_evidence"] = [fact.as_dict() for fact in evidence]
        result_map["pattern_conflicts"] = [fact.as_dict() for fact in conflicts]
    if infer_names and result_map is not None:
        result_map["inferred_names"] = [asdict(h) for h in hints]
    if standalone and result_map is not None:
        result_map.update(
            selected_function=root, capture_parameters=parameters, capture_table=capture_table
        )
        if capture_layout:
            result_map["capture_layout"] = True
    rebuilt_paths: dict[str, str] = {}
    if helpers or wrapped:
        for path, _ in chunk.main.walk():
            parent, _, number = path.rpartition(".")
            index = int(number) + helpers[parent] if parent else 0
            dest = f"{rebuilt_paths[parent]}.{index}" if parent else "main"
            rebuilt_paths[path] = dest + ".0" if path in wrapped else dest
    outcome = Reconstruction(
        text,
        tuple(issues),
        result_map,
        helpers.total() + len(wrapped),
        rebuilt_paths,
        root,
        tuple(parameters),
        capture_table,
        tuple(hints),
        evidence,
        conflicts,
        capture_layout,
    )
    return outcome
