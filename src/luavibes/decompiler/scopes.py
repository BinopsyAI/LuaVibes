"""Recover lexical declarations from closure descriptors and explicit closes."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING

from .ast import Expr, Statement
from .bindings import close_level, loop_depth, short_circuit_call
from .fold import _literal_table

if TYPE_CHECKING:
    from .lift import Lifter


def local_captures(items: list[Statement], lift: Lifter) -> set[str]:
    """Identify closed names that can be declared inside an exclusive arm."""
    if not lift.captured or lift.compact or lift.p.stack_version or lift.folder.delayed_method:
        return set()
    cfg = lift.ssa.cfg
    last_back_edge = max(
        (b.stop for b in cfg.blocks.values() if any(dst <= b.start for dst in b.successors)),
        default=0,
    )
    loops = loop_depth(lift.ssa) if last_back_edge and lift.names.scopes else []
    outside_loop = {
        name
        for name, (first, end) in lift.names.scopes.items()
        if 0 < first < end < len(loops) and not loops[first - 1] and not loops[end]
    }
    outside_loop.update(lift.repeat_resources.values())
    outside_loop.update(lift.names.loop_captures)
    if lift.v == "5.1" and lift.folder.jit is None and lift.p.locals:
        # A debug lifetime ending at a physical CLOSE can be local to
        # an interior arm, even when that arm runs on every iteration.
        masks = lift.reset_slots or {}
        outside_loop.update(
            name
            for (start, reg), name in lift.names.starts.items()
            if (scope := lift.names.scopes.get(name)) is not None
            and scope[0] == start
            and masks.get(scope[1], 0) & (1 << reg)
            and cfg.code[scope[1]].name == "CLOSE"
        )
    # The block-local pass will also require a declaration to dominate
    # every read, including the capture. Separate arms may initialize
    # the same slot before either closure is visible on that path.
    visible = lift.folder.visible
    writes: Counter[str] = Counter()
    early = set()
    after_capture = set()
    for s in items:
        for t in s.walk():
            for v in t.lhs:
                if v.kind == "reg":
                    writes[v.text] += 1
                    if t.start < last_back_edge:
                        early.add(v.text)
                    if v.reg < 0 or not 0 <= t.pc < len(visible) or visible[t.pc] & (1 << v.reg):
                        after_capture.add(v.text)
    return {
        name
        for name in lift.volatile
        if (writes[name] == 1 or name in lift.names.scopes or name not in after_capture)
        and (name not in early or name in outside_loop)
        and "[" not in name
        and name not in lift.reference_bindings
        and name not in lift.nil_slots
    }


def defer_storage(items: list[Statement], lift: Lifter, top: list[str], prelude: list[str]) -> None:
    """Place scratch locals and fresh cells after earlier captured bindings."""
    if lift.p.locals or lift.spilled or lift.compact or lift.entry_slots:
        return
    slots = {name: reg for reg, name in enumerate(lift.names.regs)}
    if any(name not in slots for name in top):
        return
    bound = set(lift.cells) | {slots[name] for name in top}
    floor = min(bound)
    if floor <= lift.p.params or not any(r < floor for r in lift.captured):
        return
    # Retain the original initialization point of parameters and all
    # entry values. A later binding must precede every native use of its
    # slot, even an earlier, unrelated use as a temporary.
    first = min(
        (lift.folder.first_capture.get(r, len(lift.code)) for r in bound),
        default=len(lift.code),
    )
    for pc in range(first):
        if bound.intersection(lift.ssa.reads[pc]) or bound.intersection(lift.ssa.writes[pc]):
            first = pc
            break
    if first == 0:
        return
    names = set(lift.cells.values()) | set(top)
    earlier = False
    for pos, item in enumerate(items):
        # Keep the declarations in the same outer scope, including
        # when only one arm of the next statement needs them.
        if any(
            max(stmt.start, stmt.pc, stmt.last) >= first
            or (stmt.latch is not None and stmt.latch.last >= first)
            or any(
                e.reg in bound
                or (e.kind in ("reg", "name", "capture") and e.text.partition("[")[0] in names)
                for expr in (*stmt.lhs, *stmt.rhs)
                for e in expr.walk()
            )
            for stmt in item.walk()
        ):
            if earlier:
                items[pos:pos] = [
                    Statement("raw", -1, rhs=(Expr("prelude", line),)) for line in prelude
                ]
                prelude.clear()
            return
        if item.local and any(0 <= e.reg < floor and e.reg in lift.captured for e in item.lhs):
            earlier = True


def declared_loop_captures(items: list[Statement], lift: Lifter) -> bool:
    """Check that each inferred iteration binding was declared in its loop body."""
    expected = lift.names.loop_captures
    puc51 = lift.v == "5.1" and lift.folder.jit is None
    declared: set[str] = set()
    for item in items:
        for loop in item.walk():
            if not loop.latch or not loop.body:
                continue
            block = loop.body
            end = loop.latch.pc - 1
            if loop.kind in ("for", "forin"):
                if puc51:
                    body_end = _arm_end(block)
                    if (
                        body_end in (end - 1, end)
                        and lift.code[body_end].name == "CLOSE"
                        and (
                            body_end == end
                            or (
                                lift.code[end].name == "CLOSE"
                                and lift.code[end].a < lift.code[body_end].a
                            )
                        )
                    ):
                        # A full body closes its locals before the latch.
                        # A second close can release the iterator variables.
                        declared.update(
                            slot.text
                            for stmt in block
                            if stmt.local
                            for slot in stmt.lhs
                            if expected.get(slot.text) == (stmt.pc, body_end)
                        )
                if puc51:
                    for item in block:
                        for scope in item.walk():
                            if scope.kind not in ("do", "if"):
                                continue
                            for branch in (scope.body, scope.other):
                                if not branch:
                                    continue
                                close = (
                                    scope.latch.pc
                                    if scope.kind == "do" and scope.latch is not None
                                    else _arm_end(branch)
                                )
                                # A final numeric-for arm can close directly
                                # before FORLOOP when the index is not captured.
                                if (
                                    0 <= close < end or (close == end and loop.kind == "for")
                                ) and lift.code[close].name == "CLOSE":
                                    declared.update(
                                        slot.text
                                        for stmt in branch
                                        if stmt.local
                                        for slot in stmt.lhs
                                        if expected.get(slot.text) == (stmt.pc, close)
                                    )
                if lift.folder.jit:
                    # A branch can close its locals either at the latch or
                    # on a forward jump over the sibling arm.
                    for part in block if loop.kind == "forin" else block[-1:]:
                        for scope in part.walk():
                            if scope.kind != "if":
                                continue
                            for branch in (scope.body, scope.other):
                                if not branch:
                                    continue
                                close = _arm_end(branch)
                                if not 0 <= close <= end or lift.code[close].name != "CLOSE":
                                    continue
                                if part is not block[-1] or close not in (end - 1, end):
                                    jump = lift.code[close + 1]
                                    if (
                                        loop.kind != "forin"
                                        or branch is not scope.body
                                        or not scope.other
                                        or jump.name != "JMP"
                                        or jump.target is None
                                        or not close + 2 < jump.target <= end + 1
                                        or _arm_end(scope.other) > jump.target
                                    ):
                                        continue
                                declared.update(
                                    slot.text
                                    for stmt in branch
                                    if stmt.local
                                    for slot in stmt.lhs
                                    if expected.get(slot.text) == (stmt.pc, close)
                                )
                # The guard branches over the locals' close. A second
                # CLOSE may release the iteration variable at the latch.
                arm = block[-1]
                if arm.kind != "if" or arm.other or arm.last < 0:
                    continue
                jump = lift.code[arm.last]
                if jump.name != "JMP" or jump.target not in (end, end + 1):
                    continue
                if jump.target == end:
                    end -= 1
                block = arm.body
            elif loop.kind != "while":
                continue
            while block:
                for stmt in block:
                    if stmt.local:
                        for slot in stmt.lhs:
                            if expected.get(slot.text) == (stmt.pc, end):
                                declared.add(slot.text)
                inner = block[-1]
                if inner.kind != "do" or inner.latch is None or inner.latch.pc != end - 1:
                    break
                end, block = inner.latch.pc, inner.body
    return declared == expected.keys()


def _closed_capture_entry(
    declaration: Statement, plan: tuple[int, int] | None, end: int
) -> int | None:
    if plan is None or plan[1] != end:
        return None
    start = plan[0]
    if declaration.pc == start:
        return start
    # A folded short circuit uses the fallback write as its assignment PC,
    # but the call in its left operand is the dominating initializer.
    if (
        declaration.start <= start <= declaration.last
        and len(declaration.lhs) == len(declaration.rhs) == 1
        and (rhs := declaration.rhs[0]).kind == "bin"
        and rhs.text in ("and", "or")
        and rhs.args[0].kind in ("call", "method")
        and rhs.args[0].pc == start
    ):
        return start
    return None


def _arm_end(block: list[Statement]) -> int:
    # Include the latch of a final nested loop. In Lua 5.1 its
    # TFORLOOP and JMP follow the last body line.
    return max(max(s.last, s.latch.last if s.latch else -1) for s in block[-1].walk()) + 1


def declared_closed_captures(items: list[Statement], lift: Lifter) -> bool:
    """Require every new lexical binding to end at the proven physical close."""
    pending = dict(lift.names.closed_captures)
    for item in items:
        for scope in item.walk():
            for block in (scope.body, scope.other):
                if not block:
                    continue
                # Explicit do blocks carry the close. In a branch the
                # close immediately follows the last source instruction.
                if scope.kind == "do" and scope.latch is not None:
                    end = scope.latch.pc
                elif scope.kind in ("do", "if", "while", "for", "forin", "repeat"):
                    end = _arm_end(block)
                else:
                    continue
                for statement in block:
                    if statement.local:
                        for slot in statement.lhs:
                            if (
                                _closed_capture_entry(statement, pending.get(slot.text), end)
                                is not None
                            ):
                                del pending[slot.text]
    return not pending


def capture_attributes(lift: Lifter, writes: dict[int, set[int]]) -> None:
    """Check modern const descriptors against writes in the entire closure tree."""
    # Frames are emitted inside out. A SETUPVAL in a grandchild can
    # modify this frame's binding via an inherited upvalue. A descriptor
    # alone must never produce an illegal assignment to a const local.
    modified = {op.b for op in lift.code if op.name == "SETUPVAL"}
    constants: set[str] = set()
    other: set[str] = set()
    for op in lift.code:
        if op.name == "CLOSURE":
            child = lift.p.children[op.bx]
            changed = writes.get(id(child))
            for pos, uv in enumerate(child.upvalues):
                if uv.index is None:
                    continue
                mutable = changed is None or pos in changed
                if uv.instack:
                    label = lift.names.capture(op.pc, uv.index)
                    (constants if uv.kind == 1 and not mutable else other).add(label)
                    if mutable:
                        lift.mutable_captures.add(label)
                elif mutable:
                    modified.add(uv.index)
    writes[id(lift.p)] = modified
    lift.constant_captures = constants - other


def _constants(items: list[Statement], lift: Lifter) -> None:
    """An instack capture proves that the initializer occupied a register."""
    if not lift.constant_captures:
        return
    writes = Counter(v.text for s in items for t in s.walk() for v in t.lhs if v.kind == "reg")
    for item in items:
        for s in item.walk():
            if s.kind not in ("assign", "close") or not s.local or not s.rhs:
                continue
            refs = _refs(s.rhs)
            s.readonly = frozenset(
                i
                for i, v in enumerate(s.lhs)
                if v.kind == "reg"
                and (s.kind != "close" or i != s.close_index)
                and v.text in lift.constant_captures
                and writes[v.text] == 1
                and v.text not in refs
                and s.rhs[min(i, len(s.rhs) - 1)].kind not in ("literal", "wrapped")
            )


def _refs(values: tuple[Expr, ...]) -> set[str]:
    return {e.text for value in values for e in value.walk() if e.kind in ("reg", "capture")}


def _inactive_region(node: Statement, lift: Lifter) -> bool:
    """A single-entry region may include a complete skipped loop or resource."""
    cfg = lift.ssa.cfg
    return all(
        part.kind not in ("goto", "label", "raw")
        and 0 <= part.pc < len(cfg.code)
        and cfg.owner[part.pc] not in cfg.idom
        for part in node.walk()
    )


def _private_region(region: list[Statement], lift: Lifter, resume: int) -> Statement:
    """Keep locals belonging to the skipped region inside its do block."""
    cfg = lift.ssa.cfg
    entering = cfg.blocks[cfg.owner[resume]].live_in
    seen: set[str] = set()
    private: set[str] = set()
    for part in region:
        seen.update(_refs(part.rhs))
        if part.kind == "assign" and len(part.lhs) == len(part.rhs) == 1:
            slot = part.lhs[0]
            op = cfg.code[part.pc]
            scope = lift.names.scopes.get(slot.text)
            if (
                slot.kind == "reg"
                and slot.reg >= lift.p.params
                and (slot.reg not in lift.captured or slot.reg in lift.inactive_captures)
                and slot.text not in seen
                and slot.text not in lift.nil_slots
                and not (op.name == "MOVE" and op.b > slot.reg)
                and (scope is None or part.start < scope[0] <= scope[1] <= resume)
                and slot.reg not in cfg.blocks[cfg.owner[part.pc]].live_in
                and slot.reg not in entering
            ):
                private.add(slot.text)
                part.local = True
        seen.update(_refs(part.lhs))
        for arm in (part.body, part.other):
            for stmt in arm:
                for node in stmt.walk():
                    seen.update(_refs((*node.lhs, *node.rhs)))
    return Statement(
        "do", region[0].pc, body=region, locals=private, start=region[0].start, last=region[-1].last
    )


def unreachable_scopes(items: list[Statement], lift: Lifter) -> bool:
    """Check whether every goto jumps over an isolated dead block."""
    if lift.spilled or lift.compact or not lift.folder.register_windows:
        return False
    pending = [items]
    jumps = isolated = 0
    while pending:
        body = pending.pop()
        out: list[Statement] = []
        for s in body:
            pending.extend(arm for arm in (s.body, s.other) if arm)
            if s.kind == "goto":
                jumps += 1
            if s.kind == "label" and 0 <= s.start < len(lift.code):
                at = len(out)
                while at and _inactive_region(out[at - 1], lift):
                    at -= 1
                if (
                    2 <= at < len(out)
                    and out[at - 1].kind == "raw"
                    and out[at - 1].rhs[0].kind == "unreachable"
                    and out[at - 2].kind == "goto"
                    and out[at - 2].dest == s.dest
                ):
                    isolated += 1
                    out[at:] = [_private_region(out[at:], lift, s.start)]
            out.append(s)
        body[:] = out
    return jumps > 0 and jumps == isolated


def jit_skips(items: list[Statement], lift: Lifter) -> None:
    """Distinguish a LuaJIT forward goto from the two jumps of 'if false'."""
    if not lift.folder.jit or lift.compact or lift.spilled:
        return
    code = lift.code
    pending = [items]
    while pending:
        body = pending.pop()
        out: list[Statement] = []
        for i, s in enumerate(body):
            if (
                s.kind == "if"
                and not s.other
                and s.rhs == (Expr("literal", "false"),)
                and len(s.body) > 1
                and s.body[0].kind == "raw"
                and s.body[0].rhs[0].kind == "unreachable"
                and 0 <= s.pc == s.start == s.last
                and code[s.pc].name == "JMP"
                and (s.pc == 0 or code[s.pc - 1].name != "JMP")
                and i + 1 < len(body)
                and 0 <= (dest := body[i + 1].start) < len(code)
                and code[s.pc].target == dest
                and all(_inactive_region(part, lift) for part in s.body[1:])
                # A skipped Boolean load can belong to a value-producing
                # short circuit. Require an actual source operation.
                and any(part.kind in ("call", "return") for part in s.body[1:])
            ):
                label = lift.p.native_pcs[dest] + 1
                out.extend(
                    (
                        Statement("goto", s.pc, dest=label),
                        s.body[0],
                        _private_region(s.body[1:], lift, dest),
                        Statement("label", dest, dest=label),
                    )
                )
            else:
                pending.extend(arm for arm in (s.body, s.other) if arm)
                out.append(s)
        body[:] = out


def private_tables(items: list[Statement], lift: Lifter) -> None:
    """End a temporary table's lifetime at its only store into another table."""
    modern = lift.v in ("5.4", "5.5")
    if (not lift.folder.register_windows and not modern) or lift.spilled or lift.compact:
        return
    code, ssa = lift.code, lift.ssa
    out: list[Statement] = []
    for i, stmt in enumerate(items):
        for arm in (stmt.body, stmt.other):
            if arm:
                private_tables(arm, lift)
        out.append(stmt)
        if (
            i + 1 == len(items)
            or stmt.kind != "assign"
            or len(stmt.lhs) != 1
            or stmt.lhs[0].kind not in ("index", "field")
            or len(stmt.rhs) != 1
            or (ref := stmt.rhs[0]).kind != "reg"
            or ref.reg < lift.p.params
            or lift.folder.observed(ref, stmt.pc)
            or ref.text in lift.nil_slots
            or ref.text in _refs(stmt.lhs)
            or not 0 <= stmt.pc == stmt.start == stmt.last
            or code[stmt.pc].c != ref.reg
        ):
            continue
        op = code[stmt.pc]
        saved_for_upvalue = (
            modern
            and lift.folder.infer_order
            and op.name == "SETTABUP"
            and not op.k
            and stmt.lhs[0].args[0].kind == "name"
            and lift.folder.released_table_store_slot(op, ref.reg)
        )
        if not saved_for_upvalue and (
            not lift.folder.register_windows or op.name not in ("SETTABLE", "SETFIELD", "SETI")
        ):
            continue
        # A saved local would force the following calculation higher.
        # An indexed write can also have a saved receiver and key below
        # the value, all three being released by the same instruction.
        resume = items[i + 1].start
        owner = ssa.reads[stmt.pc].get(ref.reg)
        if (
            not owner
            or not owner[1]
            or resume != stmt.pc + 1
            or resume >= len(code)
            or ((scope := lift.names.scopes.get(ref.text)) and scope[1] != resume)
        ):
            continue
        floor = ref.reg if saved_for_upvalue else min(ssa.writes[resume], default=-1)
        if (
            floor < 0
            and lift.folder.jit
            and resume + 1 < len(code)
            and code[resume + 1].name == "JMP"
        ):
            # A comparison followed by a jump can expose the new
            # frame even before the compiler next writes this slot.
            floor = lift.p.jit_jump_bases.get(lift.p.native_pcs[resume + 1], -1)
        if not max(0, ref.reg - 2) <= floor <= ref.reg or any(
            r >= floor for r in ssa.reads[resume]
        ):
            continue
        start, last = ssa.lifetimes[owner]
        if (
            code[start].name != "NEWTABLE"
            or ssa.writes[start].get(ref.reg) != owner
            or last != stmt.pc
        ):
            continue
        at = len(out) - 2
        while at >= 0 and out[at].pc > start:
            field = out[at]
            # A child constructor may itself have a private scope.
            # Its last instruction stores that child into this table.
            put = field.body[-1] if field.kind == "do" and field.locals and field.body else field
            if (
                put.kind != "assign"
                or field.last + 1 != out[at + 1].start
                or len(put.lhs) != 1
                or put.lhs[0].kind not in ("field", "index")
                or put.lhs[0].args[0].text != ref.text
                or put.lhs[0].args[0].reg != ref.reg
                or ssa.reads[put.pc].get(ref.reg) != owner
                or ref.text in _refs((*put.lhs[0].args[1:], *put.rhs))
            ):
                break
            at -= 1
        if at < 0 or (not saved_for_upvalue and at == len(out) - 2):
            continue
        init = out[at]
        if (
            init.kind == "assign"
            and init.pc == start
            and init.last + 1 == out[at + 1].start
            and ssa.cfg.owner[init.last] == ssa.cfg.owner[resume]
            and lift.folder._private_fill(init.pc, init.last, ref.reg)
            and len(init.lhs) == len(init.rhs) == 1
            and init.lhs[0].kind == "reg"
            and init.lhs[0].text == ref.text
            and init.rhs[0].kind == "table"
            and ref.text not in _refs(init.rhs)
            and (
                not saved_for_upvalue
                or (
                    at == len(out) - 2
                    and _literal_table(init.rhs[0])
                    and lift.folder._field_order(init, stmt) == "value"
                )
            )
        ):
            labels = {ref.text}
            for reg in reversed(range(floor, ref.reg)):
                if not at:
                    break
                prev = out[at - 1]
                if (
                    reg < lift.p.params
                    or reg in lift.captured
                    or prev.kind != "assign"
                    or len(prev.lhs) != 1
                    or prev.lhs[0].kind != "reg"
                    or prev.lhs[0].reg != reg
                    or prev.lhs[0].text in lift.nil_slots
                    or prev.last + 1 != out[at].start
                    or ssa.cfg.owner[prev.start] != ssa.cfg.owner[start]
                    or not any(
                        expr.kind == "reg" and expr.reg == reg and expr.text == prev.lhs[0].text
                        for expr in stmt.lhs[0].args
                    )
                    or (source := ssa.writes[prev.pc].get(reg)) is None
                    or ssa.uses.get(source) != [stmt.pc]
                    or prev.lhs[0].text in _refs(prev.rhs)
                ):
                    break
                labels.add(prev.lhs[0].text)
                at -= 1
            else:
                out[at:] = [
                    Statement(
                        "do",
                        out[at].pc,
                        body=out[at:],
                        locals=labels,
                        start=out[at].start,
                        last=last,
                    )
                ]
    items[:] = out


def ordered_fields(items: list[Statement], lift: Lifter) -> None:
    """Keep the value before the key for detached LuaJIT template stores."""
    jit = lift.folder.jit
    if not jit or not jit.templates or lift.compact or lift.spilled:
        return
    ssa = lift.ssa
    label = ""
    # The compiler interns an assignment's literal key before the RHS.
    # Some dumps omit the nil fields reserved in a constructor. For a
    # detached store with the opposite order, the recorded scratch slot
    # can hold the value until the store without inventing a reservation.
    pending = [items]
    while pending:
        body = pending.pop()
        for i, s in enumerate(body):
            if s.body:
                pending.append(s.body)
            if s.other:
                pending.append(s.other)
            if (
                s.kind != "assign"
                or not 0 <= s.start < s.pc == s.last
                or len(s.lhs) != 1
                or s.lhs[0].kind not in ("field", "index")
                or (base := s.lhs[0].args[0]).kind != "reg"
                or len(s.rhs) != 1
                or s.rhs[0].kind in ("reg", "literal", "function", "wrapped")
                or (op := lift.code[s.pc]).name != "SETTABLE"
                or op.b < op.rk_base
                or not 0 <= base.reg == op.a == op.c - 1
                or op.c in lift.captured
                or not (owner := ssa.reads[s.pc].get(op.a))
                or not owner[1]
                or ssa.lifetimes[owner][0] not in jit.templates
                or not (value := ssa.reads[s.pc].get(op.c))
                or not value[1]
                or ssa.lifetimes[value][1] != s.pc
                or not s.start <= (at := ssa.lifetimes[value][0]) < s.pc
                or ssa.cfg.owner[s.start] != ssa.cfg.owner[s.pc]
                or lift.folder._field_order(replace(s, last=s.pc - 1), s) != "value"
            ):
                continue
            # A later closure can reuse the receiver's physical register.
            # Keep the earlier TDUP in its own slot only if this table's
            # lifetime ends before capture and no open cell reaches the store.
            if op.a in lift.captured and (
                s.rhs[0].kind != "table"
                or s.start + 1 != s.pc
                or at not in jit.templates
                or ssa.lifetimes[owner][1] >= lift.folder.first_capture.get(op.a, 0)
                or not lift.folder.visible
                or lift.folder.visible[s.pc] & (1 << op.a)
            ):
                continue
            if not label:
                label = lift.names.allocate("field_value")
            ref = Expr("name", label)
            save = Statement("assign", at, (ref,), s.rhs, local=True, start=s.start, last=s.pc - 1)
            store = replace(s, start=s.pc, rhs=(ref,))
            body[i] = Statement("do", at, body=[save, store], start=s.start, last=s.pc)


def _resources(items: list[Statement], lift: Lifter) -> None:
    """Attach TBC to its original private local rather than to an alias."""
    writes = Counter(v.text for s in items for t in s.walk() for v in t.lhs if v.kind == "reg")
    last: dict[str, int] = {}
    for stmt in items:
        for sub in stmt.walk():
            for ref in _refs((*sub.lhs, *sub.rhs)):
                last[ref] = max(last.get(ref, -1), sub.last)

    def visit(body: list[Statement]) -> None:
        result: list[Statement] = []
        for i, s in enumerate(body):
            for arm in (s.body, s.other):
                if arm:
                    visit(arm)
            direct = s.kind == "close"
            if direct or (s.kind == "do" and s.body and s.body[0].kind == "close"):
                marker = s if direct else s.body[0]
                ref = marker.rhs[0]
                init = result[-1] if result else None
                count = 1
                if (
                    init
                    and init.local
                    and init.kind == "assign"
                    and init.lhs
                    and init.lhs[0].reg == ref.reg + 1
                    and lift.code[init.pc].name == "LOADNIL"
                    and len(result) > 1
                    and (call := result[-2]).kind == "assign"
                    and call.local
                    and len(call.lhs) == len(call.rhs) == 1
                    and call.lhs[0].reg == ref.reg
                    and call.last + 1 == init.start
                    and call.rhs[0].kind in ("call", "method")
                    and lift.code[call.pc].name == "CALL"
                    and lift.code[call.pc].c == 2
                ):
                    # A single-result call followed by nil padding in
                    # the same declaration needs parentheses, or the
                    # call's additional results would fill those slots.
                    init = replace(
                        call,
                        lhs=call.lhs + init.lhs,
                        rhs=(call.rhs[0].single(),),
                        last=init.last,
                    )
                    count = 2
                # A final return already closes this entire suffix.
                terminal = i + 1 == len(body) and s.latch is None
                if (
                    init is not None
                    and init.kind == "assign"
                    and init.local
                    and init.lhs
                    and len(init.rhs) == 1
                    and init.last + 1 == marker.pc
                    and ref.kind == "reg"
                    and ref.reg == lift.code[marker.pc].a
                    and 0 <= (pos := ref.reg - init.lhs[0].reg) < len(init.lhs)
                    and init.lhs[pos].text == ref.text
                    and ref.text not in lift.mutable_captures
                    and all(
                        v.kind == "reg"
                        and v.reg == init.lhs[0].reg + j
                        and v.reg not in lift.cells
                        and v.reg not in lift.spilled
                        and (
                            direct
                            or terminal
                            or (s.latch is not None and last[v.text] < s.latch.pc)
                        )
                        for j, v in enumerate(init.lhs)
                    )
                    and writes[ref.text] == 1
                    and not _refs(init.lhs) & _refs(init.rhs)
                ):
                    del result[-count:]
                    bound = replace(
                        marker,
                        lhs=init.lhs,
                        rhs=init.rhs,
                        start=init.start,
                        local=True,
                        close_index=pos,
                    )
                    if direct:
                        result.append(bound)
                        continue
                    s.body[0] = bound
                    s.start = init.start
                    # The containing arm, function return or outer
                    # resource already closes this suffix.
                    if i + 1 == len(body) and (
                        s.latch is None or lift.code[s.latch.pc].a < init.lhs[0].reg
                    ):
                        result.extend(s.body)
                        continue
                elif not direct and terminal and s.body[-1].kind == "return":
                    result.extend(s.body)
                    continue
            if (
                s.kind == "do"
                and s.latch is None
                and len(s.body) == 1
                and s.body[0].kind == "do"
                and s.body[0].latch is not None
                and s.pc >= 0
                and lift.ssa.cfg.owner[s.pc] not in lift.ssa.cfg.idom
            ):
                # The resource block now owns the only initializer.
                s = s.body[0]
            result.append(s)
        body[:] = result

    visit(items)
    # Removing a terminal resource block can expose the compiler's
    # final empty return after the structurer has already run.
    if (
        items
        and items[-1].kind == "return"
        and not items[-1].rhs
        and items[-1].pc == len(lift.code) - 1
    ):
        items.pop()


def _split_jit_declarations(body: list[Statement], lift: Lifter, ends: dict[int, int]) -> None:
    """Find a lexical boundary within a single LuaJIT KNIL."""
    code = lift.code
    split: list[Statement] = []
    for part in body:
        if (
            part.local
            and part.kind == "assign"
            and len(part.lhs) > 1
            and len(part.rhs) == 1
            and part.rhs[0].kind == "literal"
            and part.rhs[0].text == "nil"
            and 0 <= part.pc == part.start == part.last < len(code)
            and (op := code[part.pc]).name == "LOADNIL"
            and tuple(v.reg for v in part.lhs) == tuple(range(op.a, op.b + 1))
            and all(v.kind == "reg" and v.reg not in lift.cells for v in part.lhs)
        ):
            # KNIL coalesces adjacent declarations, even when a do
            # block starts between them. Its close can identify the
            # suffix whose locals belong inside that block.
            for idx, ref in enumerate(part.lhs[1:], 1):
                span = lift.names.scopes.get(ref.text)
                if (
                    span
                    and span[0] == part.pc + 1
                    and ends.get(span[1]) == ref.reg
                    and all(lift.names.scopes.get(v.text) == span for v in part.lhs[idx:])
                    and all(
                        (outer := lift.names.scopes.get(v.text)) is None
                        or (outer[0] == span[0] and outer[1] > span[1])
                        for v in part.lhs[:idx]
                    )
                ):
                    split.append(replace(part, lhs=part.lhs[:idx]))
                    part = replace(part, lhs=part.lhs[idx:])
                    break
        split.append(part)
    body[:] = split


def _nested_closes(
    lift: Lifter,
    body: list[Statement],
    out: list[Statement],
    active: dict[int, int],
    ends: dict[int, int],
    mentions: dict[str, list[int]],
    depth: int,
    outer: tuple[int, int, int],
) -> list[tuple[int, int, int]]:
    """Collect the descending close levels whose locals are all accounted for."""
    start, reg, end = outer
    # A run of native fall-through closes can end several
    # nested scopes without an intervening source statement.
    cfg, native = lift.ssa.cfg, lift.p.native_pcs
    boundaries = [(start, reg, end)]
    for close in range(end - 1, max(-1, end + depth - 120), -1):
        level = ends.get(close, -1)
        outer_start, outer_level, _ = boundaries[-1]
        first = active.get(level, -1)
        inner_block, outer_block = cfg.owner[close], cfg.owner[close + 1]
        if (
            level <= outer_level
            or not outer_start < first < len(out)
            or (native and native[close] + 1 != native[close + 1])
            or (
                inner_block != outer_block
                and (
                    cfg.blocks[inner_block].successors != (outer_block,)
                    or cfg.blocks[outer_block].predecessors != [inner_block]
                )
            )
            or not cfg.dominates(cfg.owner[out[first].pc], inner_block)
        ):
            break
        boundaries.append((first, level, close))

    if len(boundaries) == 1:
        return []
    # Each segment owns exactly the bindings it releases.
    # A prior do block has already released its bindings.
    first_close = boundaries[-1][2]
    for n, (first, level, close) in enumerate(boundaries):
        following_scope = boundaries[n + 1] if n + 1 < len(boundaries) else None
        stop = following_scope[0] if following_scope else len(out)
        segment = out[first:stop]
        slots = [(part, slot) for part in segment if part.local for slot in part.lhs]
        if following_scope and any(slot.reg >= following_scope[1] for _, slot in slots):
            return []
        if n == 0:
            continue  # the existing outer-scope checks already ran
        if any(
            part.start < out[first].start
            or part.last >= first_close
            or (part.latch is not None and part.latch.pc >= first_close)
            or (part.local and any(v.reg < level for v in part.lhs))
            for node in segment
            for part in node.walk()
        ):
            return []
        if any(
            (span := lift.names.scopes.get(slot.text)) is not None and span[1] != close
            for _, slot in slots
        ):
            return []
        captures = [(part, slot) for part, slot in slots if slot.text in lift.volatile]
        if any(slot.text not in lift.names.scopes for _, slot in captures) or any(
            not mentions.get(slot.text) or body[mentions[slot.text][0]] is not part
            for part, slot in (captures if native else slots)
        ):
            return []
        registers = {slot.reg for _, slot in captures}
        released = (lift.folder.visible[close] >> level) << level
        if len(registers) != len(captures) or sum(1 << r for r in registers) != released:
            return []
    return boundaries[1:]


def _wrap_nested_closes(out: list[Statement], boundaries: list[tuple[int, int, int]]) -> None:
    """Wrap each proven suffix from the innermost scope out."""
    for first, _, close in reversed(boundaries):
        declaration = out[first]
        out[first:] = [
            Statement(
                "do",
                declaration.pc,
                body=out[first:],
                start=declaration.start,
                last=close,
                latch=Statement("boundary", close),
            )
        ]


def restore_scopes(items: list[Statement], lift: Lifter) -> None:
    """A CLOSE, UCLO or closing JMP can mark the end of a local do block."""
    if lift.compact or lift.p.stack_version or lift.folder.delayed_method:
        return
    if lift.v in ("5.4", "5.5") and any(op.name == "TBC" for op in lift.code):
        _resources(items, lift)
    _constants(items, lift)
    saved = lift.folder.published_values
    debug_ends = lift.p.locals and any(
        end < len(lift.code) - 1 for _, end in lift.names.scopes.values()
    )
    if not saved and not debug_ends and (not lift.folder.visible or not lift.reset_slots):
        return
    code = lift.code
    ends = {
        pc: level
        for pc in lift.reset_slots or ()
        if (level := close_level(code[pc])) >= 0
        and (code[pc].name == "CLOSE" or code[pc].target == pc + 1)
        and lift.folder.visible[pc] >> level
    }
    anchors: dict[int, int] = {}
    if lift.v in ("5.2", "5.3"):
        # A loop exit can close the binding on the edge, leaving the
        # compiler's final fall-through close unreachable.
        for pc, mask in (lift.reset_slots or {}).items():
            target = code[pc].target
            if (
                mask
                and target is not None
                and pc + 1 < target < len(code)
                and target - 1 not in ends
                and code[target - 1].target == target
                and close_level(code[target - 1]) == close_level(code[pc])
            ):
                ends[target - 1] = close_level(code[pc])
                anchors[target - 1] = pc
    if not ends and not lift.p.locals and not saved:
        return

    puc51 = lift.v == "5.1" and lift.folder.jit is None and lift.folder.paired_tests

    def visit(body: list[Statement], depth: int, tail: int = -1) -> None:
        if depth > 120:
            return
        if lift.folder.jit and ends:
            _split_jit_declarations(body, lift, ends)
        mentions: dict[str, list[int]] = defaultdict(list)
        for i, stmt in enumerate(body):
            for t in stmt.walk():
                for name in _refs((*t.lhs, *t.rhs)):
                    mentions[name].append(i)
            inner_tail = -1
            if puc51 and stmt.kind in ("for", "forin") and stmt.latch is not None:
                latch = code[stmt.latch.pc]
                floor = latch.a + 3 + (1 if stmt.kind == "for" else latch.c)
                inner_tail = latch.pc - 1
                # The latch can release captured iteration variables
                # separately from the loop body. Leave both implicit.
                if 0 <= ends.get(inner_tail, -1) < floor:
                    inner_tail -= 1
                if ends.get(inner_tail, -1) < floor:
                    inner_tail = -1
            elif (
                i == len(body) - 1
                and tail >= 0
                and stmt.kind == "if"
                and not stmt.other
                and 0 <= stmt.last < tail
                and code[stmt.last].name == "JMP"
                and code[stmt.last].target == tail + 1
            ):
                # The guard skips the whole suffix, including its closes.
                inner_tail = tail
            if stmt.body:
                visit(stmt.body, depth + 1, inner_tail)
            if stmt.other:
                visit(stmt.other, depth + 1)
        out: list[Statement] = []
        active: dict[int, int] = {}
        expires: dict[int, int] = {}
        for i, stmt in enumerate(body):
            if stmt.local and stmt.lhs and stmt.lhs[0].kind == "reg":
                slot = stmt.lhs[0]
                if slot.reg >= 0 and slot.reg not in lift.cells:
                    active[slot.reg] = len(out)
                    if lift.p.locals and (scope := lift.names.scopes.get(slot.text)):
                        expires[scope[1]] = min(expires.get(scope[1], slot.reg), slot.reg)
            out.append(stmt)
            if i + 1 < len(body):
                following = body[i + 1]
            elif (
                depth == 0
                and puc51
                and len(code) >= 2
                and len(code) - 2 in ends
                and stmt.last == len(code) - 3
                and code[-2].name == "CLOSE"
                and code[-1].name == "RETURN"
                and code[-1].b == 1
            ):
                # The implicit empty return is omitted from the AST.
                # A preceding CLOSE still marks the end of a do block.
                following = Statement("empty", len(code) - 1)
            else:
                continue  # the end of a branch already closes its locals
            resume = following.start
            # A generated reset of an escaping cell already owns the
            # CLOSE. Any private locals below it still end at that PC.
            reset = (
                resume in ends
                and following.kind == "assign"
                and following.lhs
                and following.lhs[0].text in lift.cells.values()
            )
            physical = resume - 1 in ends or reset
            end = resume - 1 if resume - 1 in ends else resume
            reg = ends[end] if physical else expires.get(end, -1)
            # A second standalone call starting in the saved value's
            # slot shows where an inner, capture-free block stopped
            # keeping it alive. A scratch callee cannot
            # overwrite a still active source local.
            reused = False
            if (
                reg < 0
                and saved
                and stmt.kind == following.kind == "call"
                and 0 <= resume <= following.pc < len(code)
                and code[following.pc].name == "CALL"
                and (base := code[following.pc].a) in active
                and out[active[base]].pc in saved
                and (base in lift.ssa.writes[resume] or base == lift.folder.method_base(resume))
                and base not in lift.ssa.reads[resume]
                and code[stmt.pc].a > base
            ):
                reg = base
                reused = True
            if (
                reg < 0
                and puc51
                and not lift.p.locals
                and following.local
                and len(following.lhs) == 1
                and (fresh := following.lhs[0]).kind == "reg"
                and fresh.reg in active
                and fresh.text in lift.volatile
                and (scope := lift.names.scopes.get(fresh.text)) is not None
                and 0 <= resume == following.pc == following.last == scope[0] - 1 < len(code)
                and (code[resume].name, code[resume].a, code[resume].c)
                == ("LOADBOOL", fresh.reg, 0)
                and out[active[fresh.reg]].lhs[0].text != fresh.text
                and (first := out[active[fresh.reg]].start) >= 0
                and not any(mask >> fresh.reg for mask in lift.folder.visible[first : resume + 1])
            ):
                # Before this proven capture starts, a different local
                # occupied its register without needing a physical CLOSE.
                reg = fresh.reg
                reused = True
            if reg not in active or not 0 <= end < len(code):
                continue
            start = active.pop(reg)
            region = out[start:]
            declaration = region[0]
            entry = declaration.pc
            if physical:
                name = declaration.lhs[0].text
                plan = lift.names.closed_captures.get(name)
                if plan is None and lift.p.locals and (scope := lift.names.scopes.get(name)):
                    first, last = scope
                    if first == declaration.last + 1 and last == end:
                        call = short_circuit_call(lift.ssa, lift.folder.visible, first, reg)
                        if call is not None:
                            plan = call, end
                planned_entry = _closed_capture_entry(declaration, plan, end)
                if planned_entry is not None:
                    entry = planned_entry
            if (
                declaration.start < 0
                or declaration.last >= end
                or (
                    physical
                    and not reset
                    and not any(
                        part.local and any(v.text in lift.volatile for v in part.lhs)
                        for part in region
                    )
                )
                or (
                    not physical
                    and not reused
                    and any(
                        lift.names.scopes.get(v.text, (-1, -1))[1] != end for v in declaration.lhs
                    )
                )
                or not lift.ssa.cfg.dominates(
                    lift.ssa.cfg.owner[entry], lift.ssa.cfg.owner[anchors.get(end, end)]
                )
                or any(
                    t.kind
                    not in (
                        "assign",
                        "call",
                        "definition",
                        "if",
                        "return",
                        "empty",
                        "do",
                        "while",
                        "repeat",
                        "for",
                        "forin",
                        "break",
                    )
                    or t.start < declaration.start
                    or t.last >= end
                    or (t.latch is not None and t.latch.pc >= end)
                    or (t.local and any(v.reg < reg for v in t.lhs))
                    for node in region
                    for t in node.walk()
                )
            ):
                continue
            # Stripped bytecode can reuse both a slot and its display
            # name. A later, independent write needs a new declaration.
            later = []
            for slot in (v for part in region if part.local for v in part.lhs):
                refs = mentions[slot.text]
                at = bisect_right(refs, i)
                if at == len(refs):
                    continue
                new = body[refs[at]]
                if (
                    not (physical or reused)
                    or new.kind != "assign"
                    or new.local
                    or len(new.lhs) != 1
                    or new.lhs[0].kind != "reg"
                    or new.lhs[0].text != slot.text
                    or new.lhs[0].reg != slot.reg
                    or slot.text in _refs(new.rhs)
                    or not 0 <= new.pc < len(code)
                    or slot.reg not in lift.ssa.writes[new.pc]
                    or slot.reg in lift.ssa.reads[new.start]
                ):
                    break
                later.append(new)
            else:
                for new in later:
                    new.local = True
                placed = [(declaration, end)]
                if (
                    lift.folder.jit
                    and physical
                    and not reset
                    and end - 1 in ends
                    and lift.p.native_pcs
                ):
                    boundaries = _nested_closes(
                        lift, body, out, active, ends, mentions, depth, (start, reg, end)
                    )
                    if boundaries:
                        placed.extend((out[first], close) for first, _, close in boundaries)
                        _wrap_nested_closes(out, boundaries)
                        region = out[start:]
                # Clear a pending proof when its exact declaration moves
                # to the matching native boundary.
                if physical:
                    for local_decl, boundary in placed:
                        if (
                            len(local_decl.lhs) != 1
                            or len(local_decl.rhs) != 1
                            or local_decl.rhs[0].kind != "function"
                        ):
                            continue
                        name = local_decl.lhs[0].text
                        if lift.names.recursive_siblings.get(name) == (local_decl.pc, boundary):
                            del lift.names.recursive_siblings[name]
                out[start:] = [
                    Statement(
                        "do",
                        declaration.pc,
                        body=region,
                        start=declaration.start,
                        last=resume - 1,
                        latch=Statement("boundary", end) if end < resume else None,
                    )
                ]
                active = {r: at for r, at in active.items() if at < start}
        if (
            tail - 1 in ends
            and (level := ends.get(tail, -1)) in active
            and (first := active[level]) < len(out)
            and lift.names.scopes.get(out[first].lhs[0].text, (-1, -1))[1] == tail
        ):
            # The body or its final guard already owns the outer close.
            # Only materialize the explicit scopes that end before it.
            boundaries = _nested_closes(
                lift, body, out, active, ends, mentions, depth, (first, level, tail)
            )
            if boundaries and boundaries[-1][2] - 1 not in ends:
                _wrap_nested_closes(out, boundaries)
        body[:] = out

    visit(items, 0)
