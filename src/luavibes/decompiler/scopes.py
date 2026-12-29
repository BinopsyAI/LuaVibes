"""Recover lexical declarations from closure descriptors and explicit closes."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING

from .ast import Expr, Statement
from .bindings import close_level, loop_depth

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


def restore_scopes(items: list[Statement], lift: Lifter) -> None:
    """A CLOSE, UCLO or closing JMP can mark the end of a local do block."""
    if lift.compact or lift.p.stack_version or lift.folder.delayed_method:
        return
    if lift.v in ("5.4", "5.5") and any(op.name == "TBC" for op in lift.code):
        _resources(items, lift)
    _constants(items, lift)
    saved = lift.folder.saved_tables
    if not saved and (not lift.folder.visible or not lift.reset_slots):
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

    def visit(body: list[Statement], depth: int) -> None:
        if depth > 120:
            return
        mentions: dict[str, list[int]] = defaultdict(list)
        for i, stmt in enumerate(body):
            for t in stmt.walk():
                for name in _refs((*t.lhs, *t.rhs)):
                    mentions[name].append(i)
            for arm in (stmt.body, stmt.other):
                if arm:
                    visit(arm, depth + 1)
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
            if i + 1 >= len(body):
                continue  # the end of a branch already closes its locals
            following = body[i + 1]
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
            # A second standalone call starting in the published
            # table's slot shows where an inner, capture-free block
            # stopped keeping the table alive. A scratch callee cannot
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
            if reg not in active or not 0 <= end < len(code):
                continue
            start = active.pop(reg)
            region = out[start:]
            declaration = region[0]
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
                    lift.ssa.cfg.owner[declaration.pc], lift.ssa.cfg.owner[anchors.get(end, end)]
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
                    not (physical or (reused and new.pc in saved))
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
        body[:] = out

    visit(items, 0)
