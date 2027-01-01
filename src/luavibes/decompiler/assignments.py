"""Reconstruct parallel assignments from a private run of saved operands."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise

from .ast import Expr, Statement
from .fold import Folder, _literal_table, _single_value


def _copy(folder: Folder, stmt: Statement, base: int, source: int) -> bool:
    if (
        stmt.kind != "assign"
        or stmt.local
        or len(stmt.lhs) != 1
        or len(stmt.rhs) != 1
        or stmt.start != stmt.pc
        or stmt.last != stmt.pc
        or stmt.pc < 0
        or stmt.pc in folder.targets
    ):
        return False
    left, right = stmt.lhs[0], stmt.rhs[0]
    op = folder.ssa.cfg.code[stmt.pc]
    return (
        op.name == "MOVE"
        and left.kind == right.kind == "reg"
        and 0 <= left.reg == op.a < base
        and op.b == right.reg == source
        and "[" not in left.text
        and "[" not in right.text
    )


def _private(folder: Folder, source: Statement, slot: Expr, read: Expr) -> bool:
    return (
        slot.reg == read.reg
        and slot.text == read.text
        and slot.text not in folder.local_names
        and slot.text not in folder.captured
        and (source.pc, read.pc) not in folder.guidance.retain
        and folder._single_use(source, slot.reg, read)
    )


def _parallel(
    folder: Folder, out: list[Statement], stmt: Statement, first_write: dict[int, int]
) -> None:
    """Rejoin saved values, the final expression and descending MOVE stores.

    For x,y,z = a,b,c the compiler can put c straight into z, then
    copy b and a down from two consecutive temporaries. The last MOVE
    identifies the first temporary and the first destination.
    """
    if not out or stmt.pc < 0 or stmt.kind != "assign":
        return
    code = folder.ssa.cfg.code
    base = code[stmt.pc].b
    if not _copy(folder, stmt, base, base):
        return
    if stmt.pc + 1 < len(code):
        following = code[stmt.pc + 1]
        if following.name == "MOVE" and following.a < following.b == base - 1:
            # Wait for the last copy so the prefix is never split.
            return
        if folder.starts_above(base, following.pc):
            # The next expression still reserves the saved slots. A
            # stripped local can have just one read and remain in scope.
            return
    copies = [stmt]
    at = len(out)
    while at and _copy(folder, out[at - 1], base, base + len(copies)):
        if out[at - 1].pc + 1 != copies[-1].pc:
            return
        at -= 1
        copies.append(out[at])
    if not at:
        return
    end = out[at - 1]
    if (
        end.pc < 0
        or end.kind != "assign"
        or end.local
        or not end.lhs
        or len(end.rhs) != 1
        or end.last + 1 != copies[-1].pc
    ):
        return
    n = len(copies)
    targets = [s.lhs[0] for s in copies]
    tail: tuple[Expr, ...] = ()
    op = code[end.pc]
    if op.name == "LOADNIL" and end.lhs[0].reg >= base:
        # Several missing results are initialized together above the
        # destinations. The last written expression stays single-valued.
        n -= len(end.lhs)
        if n < 1 or not all(
            _private(folder, end, v, copy.rhs[0])
            for v, copy in zip(end.lhs, copies[n:], strict=True)
        ):
            return
    else:
        targets.extend(end.lhs)
        if len(end.lhs) > 1:
            # The lifter already verified the reverse copies for this
            # final call. Its open result count must be preserved.
            if (
                op.name not in ("CALL", "VARARG")
                or op.a != base + n
                or end.last != op.pc + len(end.lhs)
                or not end.rhs[0].expand
            ):
                return
            tail = end.rhs
        elif (
            op.name == "MOVE"
            and op.b == base + n
            and end.start + 1 == end.pc
            and (
                code[end.start].name == "LOADNIL"
                or (folder.jit and code[end.start].name == "LOADK")
            )
            and code[end.start].a == op.b
            and end.rhs[0].kind == "literal"
            and end.rhs[0].text == "nil"
        ):
            # One omitted result has already folded into its destination.
            pass
        else:
            tail = (_single_value(end),)
    if at <= n or any(v.kind != "reg" or not 0 <= v.reg < base or "[" in v.text for v in targets):
        return
    first = at - n - 1
    if first_write.get(base) != first:
        # A previously bound name in this block occupies the slot
        # even if that older SSA value has no remaining readers.
        return
    prefix = out[first : at - 1]
    start = prefix[0].start
    if start < 0 or folder.ssa.cfg.owner[start] != folder.ssa.cfg.owner[stmt.pc]:
        return
    # Intermediate values must have no other readers and no outside
    # edges. Reject a recurrence through an earlier saved operand.
    cursor = start
    values = []
    for part, copy in zip(prefix, copies[:n], strict=True):
        if (
            part.start != cursor
            or part.kind != "assign"
            or part.local
            or len(part.lhs) != 1
            or len(part.rhs) != 1
            or part.lhs[0].kind != "reg"
            or not _private(folder, part, part.lhs[0], copy.rhs[0])
        ):
            return
        values.append(_single_value(part))
        cursor = part.last + 1
    if cursor != end.start or any(e.reg >= base for v in (*values, *tail) for e in v.walk()):
        return
    if any(
        v.text in folder.names.scopes and folder.names.scopes[v.text][0] > start for v in targets
    ):
        return
    stmt.lhs, stmt.rhs = tuple(targets), (*values, *tail)
    stmt.start = start
    for previous in out[first:]:
        for slot in previous.lhs:
            if first_write.get(slot.reg, -1) >= first:
                del first_write[slot.reg]
    del out[first:]


def _field_stores(
    folder: Folder, out: list[Statement], stmt: Statement, first_write: dict[int, int]
) -> None:
    """Recover two stores committed right to left after saving their addresses."""
    if (
        not folder.infer_order
        or len(out) < 3
        or stmt.pc < 0
        or len(stmt.lhs) != 1
        or len(stmt.rhs) != 1
        or stmt.lhs[0].kind != "field"
        or stmt.start != stmt.pc
        or stmt.rhs[0].kind != "reg"
    ):
        return
    left, ref = stmt.lhs[0], stmt.rhs[0]
    base = left.args[0]
    other = out[-1]
    cfg = folder.ssa.cfg
    if (
        base.kind != "reg"
        or not 0 <= base.reg < ref.reg
        or cfg.code[stmt.pc].name not in ("SETFIELD", "SETTABLE")
        or other.kind not in ("assign", "definition")
        or other.local
        or len(other.lhs) != 1
        or len(other.rhs) != 1
        or other.pc != stmt.pc - 1
        or other.last != other.pc
    ):
        return
    right = other.lhs[0]
    if (
        right.kind == "field"
        and right.args[0].kind == "reg"
        and right.args[0].text == base.text
        and right.args[0].reg == base.reg
        and base.text not in folder.captured
        and cfg.code[other.pc].name in ("SETTABLE", "SETFIELD")
        and ref.reg in folder.first_capture
        and not folder.observed(ref, stmt.pc)
        and stmt.pc + 1 < len(cfg.code)
        and ref.reg in folder.ssa.writes[stmt.pc + 1]
        and ref.reg not in folder.ssa.reads[stmt.pc + 1]
    ):
        # Both stores use a stable local. The saved first value must
        # be released before the next binding captures the same slot.
        source = out[-2]
        if (
            source.kind == "assign"
            and not source.local
            and source.start >= 0
            and len(source.lhs) == len(source.rhs) == 1
            and source.last + 1 == other.start
            and source.lhs[0].text not in folder.local_names
            and source.lhs[0].text == ref.text
            and source.lhs[0].reg == ref.reg
            and first_write.get(ref.reg) == len(out) - 2
            and cfg.owner[source.start] == cfg.owner[stmt.pc]
            and (source.pc, stmt.pc) not in folder.guidance.retain
            and folder._single_use(source, ref.reg, ref)
            and all(n.reg < ref.reg for e in (*source.rhs, *other.rhs) for n in e.walk())
        ):
            stmt.lhs = (left, right)
            stmt.rhs = (_single_value(source), _single_value(other))
            stmt.start = source.start
            del first_write[ref.reg]
            del out[-2:]
        return
    addresses = [base]
    if right.kind == "field" and cfg.code[other.pc].name in ("SETTABLE", "SETFIELD"):
        addresses.append(right.args[0])
    elif right.kind != "name" or cfg.code[other.pc].name not in ("SETGLOBAL", "SETTABUP"):
        return
    if base.reg + len(addresses) != ref.reg:
        return
    refs = [*addresses, ref]
    last = other.rhs[0]
    if last.kind == "reg":
        if last.reg != ref.reg + 1:
            return
        refs.append(last)
    first = len(out) - len(refs) - 1
    if first < 0 or first_write.get(base.reg) != first:
        return
    parts = out[first:-1]
    start = cursor = parts[0].start
    if start < 0 or cfg.owner[start] != cfg.owner[stmt.pc]:
        return
    for i, (part, use) in enumerate(zip(parts, refs, strict=True)):
        if (
            part.kind != "assign"
            or part.local
            or len(part.lhs) != 1
            or len(part.rhs) != 1
            or part.start != cursor
            or part.lhs[0].kind != "reg"
            or use.kind != "reg"
            or use.reg != base.reg + i
            or not _private(folder, part, part.lhs[0], use)
            or (
                i < len(addresses)
                and part.rhs[0].kind not in ("name", "field", "index", "call", "method")
            )
        ):
            return
        cursor = part.last + 1
    if cursor != other.start:
        return
    # The first key must have been interned before the next address
    # or one of the RHS constants, despite its store being the last.
    rhs = parts[len(addresses)]
    segment = replace(parts[1], last=other.pc)
    if (
        folder._field_order(segment, stmt) != "key"
        and folder._field_order(replace(segment, last=segment.start), stmt) != "key"
    ):
        return
    tail = _single_value(parts[-1]) if last.kind == "reg" else _single_value(other)
    if any(node.reg >= base.reg for x in [*(p.rhs[0] for p in parts), tail] for node in x.walk()):
        return
    left = replace(left, args=(_single_value(parts[0]),))
    if len(addresses) == 2:
        right = replace(right, args=(_single_value(parts[1]),))
    stmt.lhs = (left, right)
    stmt.rhs = (_single_value(rhs), tail)
    stmt.start = start
    for part in parts:
        reg = part.lhs[0].reg
        if first_write.get(reg, -1) >= first:
            del first_write[reg]
    del out[first:]


def _upvalue_source(folder: Folder, part: Statement, store: Statement, reg: int) -> bool:
    if (
        store.kind != "assign"
        or store.local
        or not 0 <= store.start == store.pc == store.last
        or len(store.lhs) != 1
        or len(store.rhs) != 1
        or store.lhs[0].kind != "name"
        or "[" in store.lhs[0].text
        or store.rhs[0].kind != "reg"
        or store.rhs[0].pc != store.pc
        or store.rhs[0].reg != reg
        or part.kind != "assign"
        or part.local
        or not 0 <= part.start <= part.pc <= part.last
        or len(part.lhs) != 1
        or len(part.rhs) != 1
        or part.lhs[0].kind != "reg"
        or (not folder.jit and folder.ssa.cfg.code[part.pc].name == "MOVE")
        or part.lhs[0].text in folder.names.scopes
        or reg in folder.first_capture
        or (part.pc, store.pc) in folder.retained_slots
        or not _private(folder, part, part.lhs[0], store.rhs[0])
    ):
        return False
    op = folder.ssa.cfg.code[store.pc]
    value = folder.ssa.writes[part.pc].get(reg)
    return (
        op.name == "SETUPVAL"
        and op.a == reg
        and value is not None
        and folder.ssa.uses.get(value) == [store.pc]
    )


def _puc_upvalue_field_tables(
    folder: Folder, out: list[Statement], stmt: Statement, first_write: dict[int, int]
) -> None:
    """Join consecutive constructors committed to one upvalue in reverse order."""
    cfg = folder.ssa.cfg
    if not folder.infer_order or not 0 < stmt.pc < len(cfg.code) or len(stmt.rhs) != 1:
        return
    write = cfg.code[stmt.pc]
    base = stmt.rhs[0].reg
    if (
        write.version not in ("5.4", "5.5")
        or write.name != "SETTABUP"
        or base < 0
        or not folder.released_table_store_slot(write, base)
    ):
        return
    stores = [stmt]
    end = len(out)
    while end:
        prev = out[end - 1]
        if prev.pc != stmt.pc - len(stores):
            break
        op = cfg.code[prev.pc]
        if (op.name, op.a, op.c) != ("SETTABUP", write.a, base + len(stores)):
            break
        stores.append(prev)
        end -= 1
    first = end - len(stores)
    if len(stores) < 2 or first < 0:
        return
    sources = out[first:end]
    start = cursor = sources[0].start
    if start < 0 or cfg.owner[start] != cfg.owner[stmt.pc]:
        return
    first_use = folder._first_puc_constant_uses()
    previous_key = -1
    window = replace(sources[0], last=sources[-1].last)
    for i, (source, store) in enumerate(zip(sources, stores, strict=True)):
        reg = base + i
        op = cfg.code[store.pc]
        if (
            store.kind != "assign"
            or store.local
            or not (store.start == store.pc == store.last)
            or store.pc in folder.targets
            or len(store.lhs) != 1
            or store.lhs[0].kind != "field"
            or store.lhs[0].args[0].kind != "name"
            or len(store.rhs) != 1
            or store.rhs[0].reg != op.c
            or store.rhs[0].pc != op.pc
            or op.k
            or op.b <= previous_key
            or first_use.get(op.b) != op.pc
            or source.kind != "assign"
            or source.local
            or source.start != cursor
            or len(source.lhs) != 1
            or len(source.rhs) != 1
            or source.lhs[0].kind != "reg"
            or not _literal_table(source.rhs[0])
            or cfg.code[source.pc].name != "NEWTABLE"
            or first_write.get(reg) != first + i
            or (source.pc, store.pc) in folder.retained_slots
            or not _private(folder, source, source.lhs[0], store.rhs[0])
        ):
            return
        cursor = source.last + 1
        previous_key = op.b
    if cursor != stores[-1].pc or folder._constant_order(window, stores[-1].pc) == "value":
        return
    # Fresh keys appear in source order, even though the VM commits the
    # stores in reverse. The next expression frees the whole RHS window.
    stmt.lhs = tuple(store.lhs[0] for store in stores)
    stmt.rhs = tuple(_single_value(source) for source in sources)
    stmt.start = start
    for reg in range(base, base + len(stores)):
        del first_write[reg]
    del out[first:]


def upvalue_field_tables(folder: Folder, items: list[Statement]) -> None:
    """Recover private table assignments when close handling disables other joins."""
    first_write: dict[int, int] = {}
    out: list[Statement] = []
    for stmt in items:
        if stmt.kind == "assign":
            _puc_upvalue_field_tables(folder, out, stmt, first_write)
            for slot in stmt.lhs:
                if slot.kind == "reg":
                    first_write.setdefault(slot.reg, len(out))
        out.append(stmt)
    items[:] = out


def _puc_rhs_window(folder: Folder, start: int, end: int, base: int) -> bool:
    """Allow only forward joins internal to the saved expression window."""
    cfg = folder.ssa.cfg
    entry = cfg.owner[start]
    for pc in range(start, end):
        block = cfg.blocks[cfg.owner[pc]]
        if (
            pc == block.start
            and pc != entry
            and any(pred < entry or pred >= pc for pred in block.predecessors)
        ):
            return False
        if pc == block.stop - 1 and (
            not block.successors or any(not pc < target <= end for target in block.successors)
        ):
            return False
        if any(reg < base for reg in folder.ssa.writes[pc]):
            return False
    return True


def _puc_upvalue_pair(
    folder: Folder, out: list[Statement], stmt: Statement, first_write: dict[int, int]
) -> None:
    """Recover two call results with a parser-order witness for the reverse stores."""
    if len(out) < 2 or not stmt.rhs or (base := stmt.rhs[0].reg) < 0 or stmt.pc <= 0:
        return
    cfg = folder.ssa.cfg
    other = out[-1]
    if (
        other.kind != "assign"
        or other.local
        or not 0 <= other.start <= other.pc == other.last == stmt.pc - 1
        or len(other.lhs) != 1
        or len(other.rhs) != 1
        or other.lhs[0].kind != "name"
        or "[" in other.lhs[0].text
        or other.pc in folder.targets
        or stmt.pc in folder.targets
    ):
        return
    store = cfg.code[other.pc]
    if (store.name, store.a) != ("SETUPVAL", base + 1):
        return
    if other.start == other.pc:
        if len(out) < 3:
            return
        first = len(out) - 3
        right = out[-2]
        if right.last + 1 != other.pc or not _upvalue_source(folder, right, other, base + 1):
            return
    else:
        # An earlier fold can inline the right call into SETUPVAL when
        # it first reads another upvalue, including inside a lazy argument.
        first = len(out) - 2
        right = other
        pc = store.pc - 1
        reg = base + 1
        value = folder.ssa.writes[pc].get(reg)
        if (
            other.rhs[0].pc != pc
            or reg in folder.first_capture
            or (pc, store.pc) in folder.retained_slots
            or (pc, store.pc) in folder.guidance.retain
            or value is None
            or folder.ssa.reads[store.pc].get(reg) != value
            or folder.ssa.uses.get(value) != [store.pc]
        ):
            return
    left = out[first]
    if (
        not _upvalue_source(folder, left, stmt, base)
        or first_write.get(base) != first
        or first_write.get(base + 1) != (first + 1 if right is not other else None)
        or left.last + 1 != right.start
    ):
        return
    for part, op in ((left, cfg.code[left.pc]), (right, cfg.code[store.pc - 1])):
        if (
            part.rhs[0].kind not in ("call", "method")
            or (op.name, op.c) != ("CALL", 2)
            or any(node.reg >= base or node.kind == "function" for node in part.rhs[0].walk())
        ):
            return
    if not _puc_rhs_window(folder, left.start, stmt.pc, base):
        return

    # The parser resolves both destinations before a fresh RHS capture.
    # Separate local initializers would resolve the callee first, then
    # introduce the upvalues in the order of their individual stores.
    dest = cfg.code[stmt.pc].b
    first_use = folder.first_upvalue_uses()
    sources = [uv for uv, pc in first_use.items() if left.start <= pc < other.pc]
    if (
        dest >= store.b
        or stmt.lhs == other.lhs
        or first_use[dest] != stmt.pc
        or first_use[store.b] != other.pc
        or not sources
        or min(sources) <= store.b
    ):
        return

    stmt.lhs += other.lhs
    stmt.rhs = (_single_value(left), _single_value(right))
    stmt.start = left.start
    del first_write[base]
    if right is not other:
        del first_write[base + 1]
    del out[first:]


def _released_pair(folder: Folder, following: Statement | None, after: int, base: int) -> bool:
    """Use a subsequent expression at the temporary base as scope evidence."""
    ssa = folder.ssa
    cfg = ssa.cfg
    if (
        after >= len(cfg.code)
        or after in folder.targets
        or following is None
        or following.start != after
        or following.pc < after
        or cfg.owner[following.pc] != cfg.owner[after]
        or base not in ssa.writes[after]
        or base in ssa.reads[after]
    ):
        return False
    if following.kind == "assign" and len(following.lhs) == 1:
        local = following.lhs[0]
        scope = folder.names.scopes.get(local.text)
        return (
            local.kind == "reg"
            and local.reg == base
            and scope is not None
            and scope[0] == following.last + 1
        )
    tail = cfg.code[following.pc]
    return (
        following.kind in ("call", "return")
        and tail.name in ("CALL", "TAILCALL", "RETURN")
        and tail.a == base
    )


@dataclass(frozen=True, slots=True)
class _UpvalueGroup:
    first: int
    base: int
    sources: int
    omitted: bool


def _jit_upvalue_operand(folder: Folder, store: Statement) -> int | None:
    """Identify a register store or a native immediate store (indicated by -1)."""
    if (
        not (jit := folder.jit)
        or store.kind != "assign"
        or store.local
        or not 0 <= store.start <= store.pc == store.last
        or len(store.lhs) != 1
        or store.lhs[0].kind != "name"
        or "[" in store.lhs[0].text
        or len(store.rhs) != 1
    ):
        return None
    code = folder.ssa.cfg.code
    op = code[store.pc]
    if op.name != "SETUPVAL":
        return None
    ref = store.rhs[0]
    if store.start == store.pc and ref.kind == "reg" and (ref.reg, ref.pc) == (op.a, op.pc):
        return ref.reg
    if (
        ref.kind == "literal"
        and store.start + 1 == store.pc
        and (code[store.start].name, code[store.start].a) == ("LOADK", op.a)
        and jit.native_pcs[store.start] == jit.native_pcs[store.pc]
    ):
        # USETP, USETN and USETS lower to a synthetic constant load.
        return -1
    return None


def _jit_upvalue_tail(folder: Folder, store: Statement, base: int) -> tuple[int, ...]:
    """Find store PCs in a folded open-result write or omitted nil result."""
    jit = folder.jit
    if (
        jit is None
        or store.kind != "assign"
        or store.local
        or not 0 <= store.start <= store.pc <= store.last
        or len(store.rhs) != 1
        or not store.lhs
        or any(e.kind != "name" or "[" in e.text for e in store.lhs)
    ):
        return ()
    ssa = folder.ssa
    code = ssa.cfg.code
    op = code[store.pc]
    width = len(store.lhs)
    if width == 1:
        if (
            store.rhs[0] == Expr("literal", "nil")
            and store.start + 1 == store.pc == store.last
            and (code[store.start].name, code[store.start].a) == ("LOADK", base)
            and (op.name, op.a) == ("SETUPVAL", base)
            and jit.native_pcs[store.start] + 1 == jit.native_pcs[store.pc]
            and (source := ssa.writes[store.start].get(base)) is not None
            and ssa.uses.get(source) == [store.pc]
        ):
            # A physical KPRI followed by USETV supplies a padded result.
            return (store.pc,)
        return ()

    if (
        op.name not in ("CALL", "VARARG")
        or op.a != base
        or (op.c if op.name == "CALL" else op.b) != width + 1
        or store.rhs[0].kind not in ("call", "method", "vararg")
        or not store.rhs[0].expand
        or any(node.kind == "function" for node in store.rhs[0].walk())
        or store.last != store.pc + width
    ):
        return ()
    pcs = tuple(range(store.last, store.pc, -1))
    for reg, pc in enumerate(pcs, base):
        source = ssa.writes[op.pc].get(reg)
        if (
            (code[pc].name, code[pc].a) != ("SETUPVAL", reg)
            or source is None
            or ssa.uses.get(source) != [pc]
        ):
            return ()
    return pcs


def _upvalue_groups(folder: Folder, items: list[Statement]) -> dict[int, _UpvalueGroup]:
    """Find private RHS values followed by LuaJIT's right-to-left upvalue stores."""
    if not folder.jit:
        return {}
    cfg = folder.ssa.cfg
    groups: dict[int, _UpvalueGroup] = {}
    starts: dict[int, int] = {}
    limit = len(items)
    for end in range(len(items) - 1, 1, -1):
        if end >= limit or (base := _jit_upvalue_operand(folder, items[end])) is None or base < 0:
            continue
        stores: list[Statement] = []
        store_pcs: list[int] = []
        omitted = False
        tail: tuple[int, ...] = ()
        for index in range(end, -1, -1):
            store = items[index]
            if stores and store.last + 1 != stores[-1].start:
                break
            reg = _jit_upvalue_operand(folder, store)
            next_reg = base + len(stores)
            if reg == next_reg:
                stores.append(store)
                store_pcs.append(store.pc)
                continue
            if reg is not None and reg < base:
                tail = (store.pc,)
            elif reg is None and stores:
                tail = _jit_upvalue_tail(folder, store, next_reg)
                omitted = len(tail) == 1
            else:
                tail = ()
            break
        sources = len(stores)
        if tail:
            stores.append(store)
            store_pcs.extend(tail)
        count = len(store_pcs)
        first = end + 1 - len(stores) - sources
        if count < 2 or first < 0 or sources == 0:
            continue
        producers = items[first : first + sources]
        start = producers[0].start
        if (
            start < 0
            or cfg.owner[start] != cfg.owner[items[end].pc]
            or producers[-1].last + 1 != stores[-1].start
            or any(a.last + 1 != b.start for a, b in pairwise(producers))
            or not all(
                _upvalue_source(folder, part, store, base + offset)
                and all(node.reg < base and node.kind != "function" for node in part.rhs[0].walk())
                for offset, (part, store) in enumerate(
                    zip(producers, stores[:sources], strict=True)
                )
            )
        ):
            continue
        destinations = [cfg.code[pc].b for pc in store_pcs]
        if (
            len(set(destinations)) != count
            or len({value.text for store in stores for value in store.lhs}) != count
        ):
            continue
        # LuaJIT resolves all destinations before evaluating any RHS.
        # Previously numbered captures preserve their original positions.
        first_use = folder.first_upvalue_uses()
        introduced = [uv for uv in destinations if first_use[uv] >= start]
        if introduced and (
            introduced != sorted(introduced)
            or any(
                uv < introduced[-1] and uv not in destinations and start <= pc <= store_pcs[-1]
                for uv, pc in first_use.items()
            )
        ):
            continue
        after = items[end].pc + 1
        following = items[end + 1] if end + 1 < len(items) else None
        released = (
            following is not None and following.start == after and starts.get(end + 1) == base
        ) or _released_pair(folder, following, after, base)
        if not released and not (
            after < len(cfg.code)
            and cfg.code[after].name == "RETURN"
            and all(reg < base for reg in cfg.effects[after].reads)
            and sum(first_use[uv] == pc for uv, pc in zip(destinations, store_pcs, strict=True))
            >= 2
        ):
            # A terminal return need not allocate a new slot. Two captures
            # numbered opposite their first stores show they were LHS names.
            continue
        groups[end] = _UpvalueGroup(first, base, sources, omitted)
        starts[first] = base
        limit = first
    return groups


def _puc_literal_field_stores(
    folder: Folder, out: list[Statement], stmt: Statement, first_write: dict[int, int]
) -> None:
    """Rejoin literal RHS values saved above one stable table receiver."""
    if (
        folder.jit
        or folder.stack_version
        or folder.delayed_method
        or not folder.infer_order
        or len(out) < 2
        or not 0 <= stmt.start == stmt.pc == stmt.last
        or len(stmt.lhs) != 1
        or stmt.lhs[0].kind != "field"
        or len(stmt.rhs) != 1
        or stmt.rhs[0].kind != "reg"
    ):
        return
    receiver = stmt.lhs[0].args[0]
    base = stmt.rhs[0].reg
    first = first_write.get(base)
    if (
        first is None
        or receiver.kind != "reg"
        or not 0 <= receiver.reg < base
        or "[" in receiver.text
        or receiver.text in folder.captured
        or receiver.reg in folder.first_capture
    ):
        # A setter can rebind a captured receiver between two native stores.
        return
    count, remainder = divmod(len(out) - first, 2)
    after = stmt.pc + 1
    if not count or remainder or folder.starts_above(base, after):
        return
    ssa = folder.ssa
    cfg = ssa.cfg
    if (
        after < len(cfg.code)
        and (following := cfg.code[after]).semantic == "SETTABLE"
        and following.a == receiver.reg
        and base - 1 in first_write
        and following.c == base - 1
        and (not following.modern or not following.k)
    ):
        # A lower saved operand still awaits its store.
        return
    sources = out[first : first + count]
    stores = [stmt, *reversed(out[first + count :])]
    start = cursor = sources[0].start
    if (
        start < 0
        or cfg.owner[start] != cfg.owner[stmt.pc]
        or (receiver_value := ssa.reads[stmt.pc].get(receiver.reg)) is None
    ):
        return

    values: list[Expr] = []
    first_key = last_key = None
    first_use = folder._first_puc_constant_uses()
    for i, store in enumerate(stores):
        if (
            store.kind != "assign"
            or store.local
            or not store.start == store.pc == store.last == stmt.pc - i
            or len(store.lhs) != 1
            or store.lhs[0].kind != "field"
            or len(store.rhs) != 1
            or store.pc in folder.targets
        ):
            return
        table = store.lhs[0].args[0]
        binding = ssa.reads[store.pc].get(receiver.reg)
        if (
            table.kind != "reg"
            or table.reg != receiver.reg
            or table.text != receiver.text
            or table.pc != store.pc
            or binding != receiver_value
        ):
            return
        op = cfg.code[store.pc]
        if op.modern and op.name == "SETFIELD":
            key, constant = op.b, op.k
        elif not op.modern and op.name == "SETTABLE" and op.b >= op.rk_base:
            key, constant = op.b - op.rk_base, op.c >= op.rk_base
        else:
            return
        if op.a != receiver.reg or first_use.get(key) != store.pc:
            return
        if last_key is None:
            first_key = key
        elif key != last_key + 1:
            return
        last_key = key
        ref = store.rhs[0]
        if i == count:
            if not constant or ref.kind != "literal" or cursor != store.pc:
                return
            values.append(ref)
            break

        source = sources[i]
        reg = base + i
        if (
            constant
            or ref.pc != store.pc
            or not op.c == ref.reg == reg
            or first_write.get(reg) != first + i
            or reg in folder.first_capture
            or source.kind != "assign"
            or source.local
            or not cursor == source.start <= source.pc <= source.last < stores[-1].pc
            or len(source.lhs) != 1
            or source.lhs[0].kind != "reg"
            or source.lhs[0].text in folder.names.scopes
            or len(source.rhs) != 1
            or (source.pc, store.pc) in folder.retained_slots
            or not _private(folder, source, source.lhs[0], ref)
            or (value := ssa.writes[source.pc].get(reg)) is None
            or value in folder.local_starts
        ):
            return
        rhs = source.rhs[0]
        load = cfg.code[source.pc]
        if rhs.kind == "literal":
            if load.semantic not in ("LOADK", "LOADBOOL", "LOADNIL"):
                return
        elif load.name != "NEWTABLE" or not _literal_table(rhs):
            return
        if any(
            pc != store.pc and not source.start <= pc <= source.last
            for pc in ssa.uses.get(value, ())
        ) or any(
            written < reg
            for pc in range(source.start, source.last + 1)
            for written in ssa.writes[pc]
        ):
            return
        values.append(_single_value(source))
        cursor = source.last + 1

    # The parser interns all destination keys before parsing RHS literals.
    # An earlier use of a key or an RHS constant before a key is ambiguous.
    rhs_constants = (slot for pc in range(start, cursor) for slot in cfg.effects[pc].constants)
    tail_constant = op.c if op.modern else op.c - op.rk_base
    assert first_key is not None
    if any(
        slot < first_key and first_use.get(slot, -1) >= start
        for slot in (*rhs_constants, tail_constant)
    ):
        return
    stmt.lhs = tuple(store.lhs[0] for store in stores)
    stmt.rhs = tuple(values)
    stmt.start = start
    for reg in range(base, base + count):
        del first_write[reg]
    del out[first:]


def _new_field_keys(folder: Folder, stores: list[Statement]) -> bool:
    """Check that the stores first reference keys interned in source order."""
    assert folder.jit is not None
    slots = folder.jit.jit_gc_slots
    pcs = [folder.jit.native_pcs[s.pc] for s in stores]
    first = slots.get(pcs[0])
    if first is None or any(slots.get(pc) != first + i for i, pc in enumerate(pcs)):
        return False
    if folder._constant_first_use is None:
        folder._constant_first_use = {idx: site for site, idx in reversed(slots.items())}
    return all(folder._constant_first_use.get(first + i) == pc for i, pc in enumerate(pcs))


def _guarded_last_field(folder: Folder, tail: Statement, floor: int, reg: int) -> bool:
    """Is the last RHS a private conditional value above the saved copies?"""
    jit = folder.jit
    if (
        not jit
        or tail.start < 0
        or not 3 <= tail.pc - tail.start <= 5
        or len(tail.rhs) != 1
        or tail.rhs[0].kind != "bin"
        or tail.rhs[0].text not in ("and", "or")
        or reg in folder.first_capture
        or (tail.start, tail.pc) in folder.guidance.retain
    ):
        return False
    ssa = folder.ssa
    test, jump, *arms, write = ssa.cfg.code[tail.start : tail.pc + 1]
    if test.name == "TESTSET" and test.a == reg and test.b < floor:
        if jump.target != tail.pc:
            return False
        if len(arms) == 1:
            if (arms[0].name, arms[0].a) != ("LOADK", reg):
                return False
        elif (
            len(arms) != 2
            or arms[0].name not in ("GETUPVAL", "GETGLOBAL")
            or arms[0].a != reg
            or (arms[1].name, arms[1].a, arms[1].b, arms[1].c) != ("CALL", reg, 1, 2)
        ):
            return False
    elif test.name == "TEST" and test.a < floor and len(arms) == 3:
        left, skip, right = arms
        if (
            jump.target != right.pc
            or (left.name, left.a) != ("LOADK", reg)
            or (skip.name, skip.target) != ("JMP", tail.pc)
            or (right.name, right.a) != ("LOADK", reg)
            or jit.jit_jump_bases.get(jit.native_pcs[skip.pc]) != reg + 1
        ):
            return False
    else:
        return False
    phi = ssa.phis.get(tail.pc, {}).get(reg)
    return (
        jump.name == "JMP"
        and jit.jit_jump_bases.get(jit.native_pcs[jump.pc]) == reg
        and write.c == reg
        and phi is not None
        and ssa.reads[tail.pc].get(reg) == phi.value
        and ssa.uses.get(phi.value) == [tail.pc]
        and ssa.private_join(phi, tail.start, tail.pc)
    )


def _saved_field_values(
    folder: Folder, out: list[Statement], stmt: Statement, first_write: dict[int, int]
) -> None:
    """Restore the LuaJIT stores that commit saved RHS values right to left."""
    jit = folder.jit
    if (
        not jit
        or not folder.infer_order
        or stmt.pc < 0
        or len(stmt.lhs) != 1
        or stmt.lhs[0].kind != "field"
        or len(stmt.rhs) != 1
        or stmt.rhs[0].kind != "reg"
    ):
        return
    base = stmt.lhs[0].args[0]
    floor = stmt.rhs[0].reg
    first = first_write.get(floor)
    if first is None or base.kind != "reg" or not 0 <= base.reg < floor:
        return
    # The first native store can read a local directly or already have
    # its literal folded in. The remaining n-1 stores read n-1 temporaries.
    pairs = len(out) - first
    if pairs < 2 or pairs % 2:
        return
    saved = pairs // 2
    tail = out[first + saved]
    if not 0 <= tail.start <= tail.pc == stmt.pc - saved:
        return
    guarded = _guarded_last_field(folder, tail, floor, floor + saved)
    copied = tail.start == tail.pc or guarded
    if not copied and tail.start != tail.pc - 1:
        return
    cfg = folder.ssa.cfg
    follow = stmt.pc + 1
    start = tail.start - saved
    if (
        saved >= jit.stack
        or start < 0
        or cfg.owner[start] != cfg.owner[tail.start if guarded else stmt.pc]
        or cfg.owner[tail.pc] != cfg.owner[stmt.pc]
    ):
        return
    if copied:
        if floor < jit.params or "[" in base.text or folder.starts_above(floor, follow):
            return
        if follow < len(cfg.code):
            following = cfg.code[follow]
            slots = jit.jit_gc_slots
            key = slots.get(jit.native_pcs[follow])
            if (
                following.name == "SETTABLE"
                and following.a < floor - 1
                and following.c == floor - 1
                and key is not None
                and slots.get(jit.native_pcs[stmt.pc]) == key + 1
            ):
                # A lower temporary still has to be committed.
                return
    elif (
        base.text in folder.captured
        or base.reg in folder.first_capture
        or floor + saved in first_write
        or follow >= len(cfg.code)
        or follow in folder.targets
        or floor not in folder.ssa.writes[follow]
        or floor in folder.ssa.reads[follow]
    ):
        return
    stores = [stmt, *reversed(out[first + saved :])]
    values: list[Expr] = []
    for i, store in enumerate(stores):
        high = i == saved
        reg = floor + i
        if (
            store.kind != "assign"
            or store.local
            or len(store.lhs) != 1
            or len(store.rhs) != 1
            or store.lhs[0].kind != "field"
            or store.pc != stmt.pc - i
            or store.last != store.pc
            or store.start != (start + i if high else store.pc)
            or (store.pc in folder.targets and not (high and guarded))
        ):
            return
        table = store.lhs[0].args[0]
        op = cfg.code[store.pc]
        ref = store.rhs[0]
        if table.kind != "reg" or (op.name, op.a) != ("SETTABLE", table.reg) or op.b < op.rk_base:
            return
        if copied:
            # Stores can invoke __newindex and rebind a mutable captured
            # receiver before the following store reads its slot.
            if not 0 <= table.reg < floor or "[" in table.text:
                return
            if table.reg not in folder.immutable_slots and (
                table.text in folder.captured or table.reg in folder.first_capture
            ):
                return
        elif (table.text, table.reg) != (base.text, base.reg):
            return
        if high and guarded:
            values.append(ref)
            continue
        if high and copied:
            if ref.kind != "reg" or not 0 <= ref.reg == op.c < floor or "[" in ref.text:
                return
            values.append(ref)
            continue
        load = cfg.code[start + i]
        if reg in folder.first_capture or op.c != reg or load.a != reg:
            return
        if copied:
            if load.name != "MOVE" or not 0 <= load.b < floor or load.pc in folder.targets:
                return
        elif load.name != "LOADK" or jit.native_pcs[load.pc] in jit.jit_gc_slots:
            return
        if high:
            value = folder.ssa.writes[load.pc].get(reg)
            if (
                ref.kind != "literal"
                or value is None
                or folder.ssa.uses.get(value) != [store.pc]
                or folder.names.at(load.pc, reg, write=True) in folder.local_names
            ):
                return
            values.append(ref)
            continue
        source = out[first + i]
        if (
            first_write.get(reg) != first + i
            or source.kind != "assign"
            or source.local
            or len(source.lhs) != 1
            or source.lhs[0].kind != "reg"
            or source.lhs[0].reg != reg
            or len(source.rhs) != 1
            or not source.start == source.pc == source.last == load.pc
            or not _private(folder, source, source.lhs[0], ref)
        ):
            return
        rhs = source.rhs[0]
        if copied and (rhs.kind != "reg" or rhs.reg != load.b or "[" in rhs.text):
            return
        if not copied and rhs.kind != "literal":
            return
        values.append(rhs)
    if not _new_field_keys(folder, stores):
        return
    stmt.lhs = tuple(s.lhs[0] for s in stores)
    stmt.rhs = tuple(values)
    stmt.start = start
    for reg in range(floor, floor + saved):
        del first_write[reg]
    del out[first:]


def _next_call_base(folder: Folder, pc: int, following: Statement | None) -> int | None:
    """Find the scratch window released for a call after the last store."""
    cfg = folder.ssa.cfg
    code = cfg.code
    after = pc + 1
    if (
        not following
        or following.start != after
        or after >= len(code)
        or cfg.owner[after] != cfg.owner[pc]
        or len(following.rhs) != 1
        or following.rhs[0].kind not in ("call", "method")
        or (call := following.rhs[0].pc) < after
        or cfg.owner[call] != cfg.owner[after]
        or code[call].name not in ("CALL", "TAILCALL")
    ):
        return None
    base = code[call].a
    lead = code[after]
    if lead.a == base and (
        lead.name in ("GETUPVAL", "GETGLOBAL") or (lead.name == "MOVE" and lead.b < base)
    ):
        return base
    return None


def _nil_field_stores(
    folder: Folder,
    out: list[Statement],
    stmt: Statement,
    following: Statement | None,
    first_write: dict[int, int],
) -> None:
    """Recover a private KNIL range consumed by right-to-left field stores."""
    jit = folder.jit
    if (
        not jit
        or not folder.infer_order
        or len(stmt.rhs) != 1
        or stmt.rhs[0].kind != "reg"
        or (floor := stmt.rhs[0].reg) < 0
        or (first := first_write.get(floor)) is None
    ):
        return
    init = out[first]
    if not init.lhs or init.rhs != (Expr("literal", "nil"),):
        return
    prefix = floor - init.lhs[0].reg
    width = len(init.lhs) - prefix
    cfg = folder.ssa.cfg
    code = cfg.code
    if (
        prefix < 0
        or width < 2
        or len(out) - first != width
        or init.local
        or not 0 <= init.start == init.pc == init.last == stmt.pc - width
        or (code[init.pc].name, code[init.pc].a, code[init.pc].b)
        != ("LOADNIL", floor - prefix, floor + width - 1)
        or cfg.owner[init.pc] != cfg.owner[stmt.pc]
    ):
        return
    call_base = _next_call_base(folder, stmt.pc, following)
    released = call_base in (floor, floor - 1)
    if prefix and not released:
        return
    base = floor - 1 if call_base == floor - 1 else floor
    # A computed destination may reserve one slot below the nil range.
    # The next call has to release both windows before combining them.
    start = init.start
    address = None
    if base < floor:
        if prefix or first == 0 or first_write.get(base) != first - 1:
            return
        address = out[first - 1]
        if (
            address.kind != "assign"
            or address.local
            or len(address.lhs) != 1
            or address.lhs[0].kind != "reg"
            or address.lhs[0].reg != base
            or len(address.rhs) != 1
            or any(e.reg >= base or e.kind == "function" for e in address.rhs[0].walk())
            or address.start < 0
            or address.last + 1 != init.start
            or cfg.owner[address.start] != cfg.owner[init.start]
        ):
            return
        start = address.start

    stores = [stmt, *reversed(out[first + 1 :])]
    targets = []
    sites = []
    restored_address = False
    for offset, (slot, store) in enumerate(zip(init.lhs[prefix:], stores, strict=True)):
        reg = floor + offset
        if (
            slot.kind != "reg"
            or slot.reg != reg
            or first_write.get(reg) != first
            or store.kind != "assign"
            or store.local
            or not store.start == store.pc == store.last == stmt.pc - offset
            or len(store.lhs) != 1
            or store.lhs[0].kind not in ("field", "index")
            or len(store.rhs) != 1
            or not _private(folder, init, slot, store.rhs[0])
        ):
            return
        left = store.lhs[0]
        table = left.args[0]
        op = code[store.pc]
        if (
            op.name != "SETTABLE"
            or op.c != reg
            or table.kind != "reg"
            or not 0 <= table.reg == op.a < floor
            or "[" in table.text
            or (
                left.kind == "index"
                and not (
                    (left.args[1].kind == "literal" and op.b >= op.rk_base)
                    or (
                        left.args[1].kind == "reg"
                        and 0 <= left.args[1].reg == op.b < floor
                        and "[" not in left.args[1].text
                    )
                )
            )
        ):
            return
        if address is not None:
            for ref in left.args:
                if ref.kind == "reg" and ref.reg == base:
                    if restored_address or not _private(folder, address, address.lhs[0], ref):
                        return
                    left = left.substitute(ref, _single_value(address))
                    sites.extend(jit.native_pcs[address.start : address.last + 1])
                    restored_address = True
        targets.append(left)
        sites.append(jit.native_pcs[store.pc])
    if address is not None and not restored_address:
        return

    # New keys are interned in source order, including those introduced
    # while evaluating a computed address. Reused keys carry no ordering.
    slots = jit.jit_gc_slots
    if folder._constant_first_use is None:
        folder._constant_first_use = {slot: pc for pc, slot in reversed(slots.items())}
    introduced = list(
        dict.fromkeys(
            key_slot
            for pc in sites
            if (key_slot := slots.get(pc)) is not None
            and folder._constant_first_use[key_slot] >= jit.native_pcs[start]
        )
    )
    if introduced and introduced != list(range(introduced[0], introduced[0] + len(introduced))):
        return
    # Two new field keys in the opposite order from their stores prove
    # they were parsed on a common left side. This also covers a final
    # assignment or an append that immediately reuses the nil slots.
    if not released and len(introduced) < 2:
        return
    stmt.lhs = tuple(targets)
    stmt.rhs = init.rhs
    stmt.start = start
    for reg in range(base, floor + width):
        del first_write[reg]
    # KNIL can merge preceding local declarations with the scratch range.
    if prefix:
        init.lhs = init.lhs[:prefix]
        first += 1
    elif address is not None:
        first -= 1
    del out[first:]


def _puc_receiver_order(
    folder: Folder, sources: list[Statement], stmt: Statement
) -> tuple[bool, bool]:
    """Check parser order and whether it distinguishes saved receivers from locals."""
    cfg = folder.ssa.cfg
    first_use = folder._first_puc_constant_uses()
    start = sources[0].start
    receivers: list[int] = []
    interleaved: list[int] = []
    stores = [cfg.code[pc].b - cfg.code[pc].rk_base for pc in range(stmt.last, stmt.pc, -1)]
    for source, key in zip(sources, stores, strict=True):
        path = [op.c - op.rk_base for op in cfg.code[source.start : source.pc + 1]]
        receivers.extend(path)
        interleaved.extend((*path, key))
    rhs = sorted(
        {slot for pc in range(stmt.start, stmt.pc + 1) for slot in cfg.effects[pc].constants}
    )

    def introduced(slots: list[int]) -> list[int]:
        return list(dict.fromkeys(slot for slot in slots if first_use[slot] >= start))

    # Lua interns the final key while parsing each destination, before
    # evaluating the next receiver and long before the reverse stores.
    ordered = introduced(interleaved + rhs)
    return ordered == sorted(ordered), ordered != introduced(receivers + stores + rhs)


def _puc_receiver_path(folder: Folder, source: Statement, reg: int, base: int) -> bool:
    """Each successive literal lookup overwrites the same address temporary."""
    code = folder.ssa.cfg.code
    table = source.rhs[0]
    for pc in range(source.pc, source.start - 1, -1):
        lookup = code[pc]
        if (
            table.kind not in ("field", "index")
            or (table.kind == "index" and table.args[1].kind != "literal")
            or (lookup.name, lookup.a) != ("GETTABLE", reg)
            or lookup.c < lookup.rk_base
            or (pc != source.start and lookup.b != reg)
        ):
            return False
        table = table.args[0]
    return table.kind == "reg" and 0 <= table.reg == code[source.start].b < base


def _puc_receiver_group(
    folder: Folder, items: list[Statement], index: int, released: dict[int, int]
) -> int | None:
    """Find the private GETTABLE receivers of an already joined multires assignment."""
    stmt = items[index]
    width = len(stmt.lhs)
    first = index - width
    ssa = folder.ssa
    cfg = ssa.cfg
    if (
        width < 2
        or first < 0
        or stmt.kind != "assign"
        or stmt.local
        or not 0 <= stmt.start <= stmt.pc
        or not stmt.last == stmt.pc + width < len(cfg.code)
        or len(stmt.rhs) != 1
        or not stmt.rhs[0].expand
        or stmt.rhs[0].kind not in ("call", "method", "vararg")
    ):
        return None
    producer = cfg.code[stmt.pc]
    base = producer.a - width
    sources = items[first:index]
    start = sources[0].start
    if (
        producer.name not in ("CALL", "VARARG")
        or producer.count != width + 1
        or base < 0
        or not 0 <= start < stmt.start
        or cfg.owner[start] != cfg.owner[stmt.start]
        or cfg.owner[stmt.pc] != cfg.owner[stmt.last]
        or not _puc_rhs_window(folder, stmt.start, stmt.pc, producer.a)
        or any(ref.reg >= base or ref.kind == "function" for ref in stmt.rhs[0].walk())
    ):
        return None

    cursor = start
    for offset, (source, target) in enumerate(zip(sources, stmt.lhs, strict=True)):
        reg = base + offset
        pc = source.pc
        if (
            source.kind != "assign"
            or source.local
            or not cursor == source.start <= pc == source.last < stmt.start
            or len(source.lhs) != 1
            or source.lhs[0].kind != "reg"
            or source.lhs[0].reg != reg
            or source.lhs[0].text in folder.names.scopes
            or reg in folder.first_capture
            or len(source.rhs) != 1
            or target.kind not in ("field", "index")
            or not _puc_receiver_path(folder, source, reg, base)
        ):
            return None
        cursor = source.last + 1
        store = cfg.code[stmt.last - offset]
        ref = target.args[0]
        if (
            (store.name, store.a, store.c) != ("SETTABLE", reg, producer.a + offset)
            or store.b < store.rk_base
            or ref.pc != store.pc
            or (pc, store.pc) in folder.retained_slots
            or not _private(folder, source, source.lhs[0], ref)
            or (value := ssa.writes[pc].get(reg)) is None
            or ssa.uses.get(value) != [store.pc]
        ):
            return None

    if cursor != stmt.start:
        return None
    compatible, witnessed = _puc_receiver_order(folder, sources, stmt)
    if not compatible:
        return None
    if witnessed:
        return base
    after = stmt.last + 1
    if index + 1 >= len(items) or (following := items[index + 1]).start != after:
        return None
    if released.get(index + 1) == base:
        return base

    # A scratch call at the old receiver base cannot coexist with
    # receiver locals in this block, even when none of the keys is new.
    if (
        after not in folder.targets
        and after <= following.pc
        and cfg.owner[following.pc] == cfg.owner[after]
        and (lead := cfg.code[after]).name in ("GETGLOBAL", "GETUPVAL", "MOVE")
        and lead.a == base
        and (call := cfg.code[following.pc]).name in ("CALL", "TAILCALL")
        and call.a == base
    ):
        return base
    return None


def _puc_receiver_groups(folder: Folder, items: list[Statement]) -> dict[int, int]:
    groups: dict[int, int] = {}
    released: dict[int, int] = {}
    index = len(items) - 1
    while index >= 0:
        base = _puc_receiver_group(folder, items, index, released)
        if base is not None:
            first = index - len(items[index].lhs)
            groups[index] = base
            released[first] = base
            index = first
        index -= 1
    return groups


def assignments(folder: Folder, items: list[Statement]) -> None:
    """Track bindings in this lexical block while consuming private copies."""
    first_write: dict[int, int] = {}
    out: list[Statement] = []
    groups = _upvalue_groups(folder, items)
    puc51 = folder.paired_tests and not folder.jit and folder.infer_order
    receivers = _puc_receiver_groups(folder, items) if puc51 else {}
    for index, stmt in enumerate(items):
        if stmt.kind == "assign":
            if puc51:
                _puc_upvalue_pair(folder, out, stmt, first_write)
            _puc_upvalue_field_tables(folder, out, stmt, first_write)
            if (base := receivers.get(index)) is not None:
                width = len(stmt.lhs)
                first = len(out) - width
                sources = items[index - width : index]
                if (
                    first >= 0
                    and all(a is b for a, b in zip(out[first:], sources, strict=True))
                    and all(first_write.get(base + i) == first + i for i in range(width))
                ):
                    stmt.lhs = tuple(
                        target.substitute(target.args[0], source.rhs[0])
                        for target, source in zip(stmt.lhs, sources, strict=True)
                    )
                    stmt.start = sources[0].start
                    for reg in range(base, base + width):
                        del first_write[reg]
                    del out[first:]
            if (group := groups.get(index)) is not None:
                original = items[group.first : index]
                first = len(out) - len(original)
                if (
                    first >= 0
                    and all(a is b for a, b in zip(out[first:], original, strict=True))
                    and all(
                        first_write.get(group.base + i) == first + i for i in range(group.sources)
                    )
                ):
                    producers = original[: group.sources]
                    stores = [stmt, *reversed(original[group.sources :])]
                    values = tuple(_single_value(part) for part in producers)
                    if len(values) < len(stores) and not group.omitted:
                        values += stores[-1].rhs
                    stmt.lhs = tuple(value for store in stores for value in store.lhs)
                    stmt.rhs = values
                    stmt.start = producers[0].start
                    for reg in range(group.base, group.base + group.sources):
                        del first_write[reg]
                    del out[first:]
            following = items[index + 1] if index + 1 < len(items) else None
            _nil_field_stores(folder, out, stmt, following, first_write)
            _saved_field_values(folder, out, stmt, first_write)
            _puc_literal_field_stores(folder, out, stmt, first_write)
            _field_stores(folder, out, stmt, first_write)
            _parallel(folder, out, stmt, first_write)
            for slot in stmt.lhs:
                if slot.kind == "reg":
                    first_write.setdefault(slot.reg, len(out))
        out.append(stmt)
    items[:] = out
