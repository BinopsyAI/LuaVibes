"""Track references to heap-backed local variables across lexical lifetimes."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict, deque

from ..analysis import SSA, Value
from ..chunk.prototype import Prototype
from ..opcodes import Instruction
from ..opcodes.tables import TESTS
from .names import Names


def close_level(i: Instruction) -> int:
    if i.version in ("5.2", "5.3") and i.name == "JMP":
        return i.a - 1
    return i.a if i.name == "CLOSE" else -1


def open_bindings(ssa: SSA) -> tuple[dict[int, int], list[int]]:
    """Find register slots with an open capture at each closing instruction.

    Join incoming sets with union, since one path with a live closure is
    enough to require a separate binding. A later capture cannot reach an
    earlier CLOSE unless a control-flow edge carries it back there.
    """
    cfg = ssa.cfg
    events: dict[int, list[tuple[int, int, int]]] = {}
    for i in cfg.code:
        level = close_level(i)
        if level >= 0:
            events.setdefault(cfg.owner[i.pc], []).append((i.pc, 0, (1 << level) - 1))
        elif i.name == "CLOSURE":
            mask = sum(1 << r for r in cfg.effects[i.pc].reads)
            events.setdefault(cfg.owner[i.pc], []).append((i.pc, mask, -1))
    incoming = dict.fromkeys(cfg.blocks, 0)
    todo = deque(cfg.blocks)
    pending = set(todo)
    closes: dict[int, int] = {}
    while todo:
        key = todo.popleft()
        pending.remove(key)
        active = incoming[key]
        for pc, opened, keep in events.get(key, ()):
            if keep != -1:
                closes[pc] = active & ~keep
            active = (active | opened) & keep
        for nxt in cfg.blocks[key].successors:
            if active & ~incoming[nxt]:
                incoming[nxt] |= active
                if nxt not in pending:
                    pending.add(nxt)
                    todo.append(nxt)
    visible = [0] * len(cfg.code)
    for key, block in cfg.blocks.items():
        active = incoming[key]
        start = key
        for pc, opened, keep in events.get(key, ()):
            # A recursive closure also captures its own destination.
            visible[start:pc] = [active] * (pc - start)
            visible[pc] = active | opened
            active = (active | opened) & keep
            start = pc + 1
        visible[start : block.stop] = [active] * (block.stop - start)
    # A terminal close cannot expose a reused slot. When the next
    # instruction returns, the source function's return closes the same
    # bindings. Do not move close handlers that could run user code.
    if not any(i.name == "TBC" or (i.modern and i.name == "TFORPREP") for i in cfg.code):
        for pc in closes:
            if (
                cfg.code[pc].name == "CLOSE"
                and pc + 1 < len(cfg.code)
                and cfg.code[pc + 1].name in ("RETURN", "RETURN0", "RETURN1")
            ):
                closes[pc] = 0
    return closes, visible


def _iteration(
    code: list[Instruction], pc: int, *, require_close: bool = True
) -> tuple[int, int, int, int] | None:
    """For a recognized latch, return the body, exit and visible slots."""
    if pc < 2 or pc + 1 >= len(code):
        return None
    op = code[pc]
    classic = op.version == "5.1"
    if op.name == "FORLOOP":
        # Through 5.3 the preheader jumps to the latch. In 5.4 and
        # later it initializes the first iteration or skips the loop.
        start, after = op.target, pc + 1
        first, count = op.a + (2 if op.version == "5.5" else 3), 1
        prep = "FORPREP"
    elif op.name == ("TFORLOOP" if classic else "TFORCALL"):
        back = code[pc + 1]
        if back.name != ("JMP" if classic else "TFORLOOP"):
            return None
        start, after = back.target, pc + 2
        first, count = op.a + (4 if op.version == "5.4" else 3), op.c
        prep = "TFORPREP" if op.modern else "JMP"
    else:
        return None
    close = code[pc - 1]
    if require_close and close.name != "CLOSE" and not (close.name == "JMP" and close.target == pc):
        return None
    if (
        start is None
        or not 0 < start < pc
        or code[start - 1].name != prep
        or (prep == "FORPREP" and code[start - 1].a != op.a)
        or code[start - 1].target != pc + int(prep == "FORPREP" and op.modern)
    ):
        return None
    return start, after, first, count


def _iteration_label(names: Names, start: int, first: int, owner: Value) -> str:
    """Keep a single loop result separate from other uses of the slot."""
    reg = owner[0]
    name = names.allocate(f"item{reg - first + 1}")
    names.starts[start, reg] = name
    names.values[owner] = name
    return name


def iterator_captures(
    ssa: SSA,
    names: Names,
    masks: dict[int, int],
    visible: list[int],
    slots: dict[int, set[str]],
    *,
    split_reused: bool,
    jit_reused: bool = False,
) -> set[int]:
    """Recognize a captured iteration variable closed immediately at its latch."""
    cfg = ssa.cfg
    captured: dict[int, list[int]] = {}
    for pc, ins in enumerate(cfg.code):
        if ins.name == "CLOSURE":
            for reg in cfg.effects[pc].reads:
                captured.setdefault(reg, []).append(pc)
    first_write: dict[int, int] = {}
    merged: set[Value] = set()
    if split_reused:
        for pc, writes in enumerate(ssa.writes):
            for reg in writes:
                first_write.setdefault(reg, pc)
    if split_reused or jit_reused:
        merged = {
            v
            for group in ssa.phis.values()
            for phi in group.values()
            for v in phi.incoming.values()
        }
    result = set()
    jit_loops: dict[int, list[tuple[int, int, int, Value]]] = defaultdict(list)
    for pc in range(len(cfg.code)):
        loop = _iteration(cfg.code, pc)
        if loop is None:
            continue
        start, after, first, count = loop
        for reg in range(first, first + count):
            sites = captured.get(reg)
            if not sites or visible[pc] & (1 << reg):
                continue
            if after < len(cfg.code) and reg in cfg.blocks[cfg.owner[after]].live_in:
                continue
            # In 5.2 and 5.3 two closing jumps can target the same latch.
            # The earlier one can be the only reachable close. In Lua 5.1
            # a break closes the same binding and jumps past the latch.
            ends = [at for at, mask in masks.items() if mask & (1 << reg)]
            if (
                jit_reused
                and cfg.code[pc].name == "TFORLOOP"
                and cfg.code[pc - 1].name == "CLOSE"
                and pc - 1 in ends
                and (owner := ssa.writes[pc].get(reg)) is not None
                and owner not in merged
                and all(start <= use < pc - 1 for use in ssa.uses.get(owner, ()))
                and not any(reg in row for row in ssa.writes[start:pc])
                and not any(reg in row and row[reg] != owner for row in ssa.reads[start:pc])
            ):
                jit_loops[reg].append((start, pc - 1, first, owner))
            if not ends or any(
                at != pc - 1
                and not (
                    start <= at < pc and cfg.code[at].name == "JMP" and cfg.code[at].target == pc
                )
                and not (
                    start <= at < pc - 2
                    and cfg.code[pc].version == "5.1"
                    and cfg.code[at].name == "CLOSE"
                    and cfg.code[at + 1].name == "JMP"
                    and cfg.code[at + 1].target == after
                )
                for at in ends
            ):
                continue
            # Every capture must see a value supplied by this loop.
            owner = ssa.writes[pc].get(reg)
            if cfg.code[pc].name == "FORLOOP" and cfg.code[pc].modern:
                phi = ssa.phis.get(start, {}).get(reg)
                initial = ssa.writes[start - 1].get(reg)
                if not phi or set(phi.incoming.values()) != {initial, owner}:
                    continue
                owner = phi.value
            if owner is not None and all(
                start <= k < pc - 1 and ssa.reads[k].get(reg) == owner for k in sites
            ):
                result.add(reg)
                if (
                    split_reused
                    and cfg.code[pc].name == "TFORLOOP"
                    and first_write[reg] < start
                    and owner not in merged
                    and all(start <= at < pc for at in ssa.uses.get(owner, ()))
                    and not any(reg in row for row in ssa.writes[start:pc])
                    and not any(reg in row and row[reg] != owner for row in ssa.reads[start:pc])
                    and not any(
                        mask & (1 << reg) and not start <= at < pc
                        for at, mask in enumerate(visible)
                    )
                ):
                    # The latch supplies the value captured and closed in each
                    # iteration. Do not mark earlier scratch uses of its slot
                    # as upvalue accesses.
                    slots[reg] = {_iteration_label(names, start, first, owner)}
    for reg, loops in jit_loops.items():
        if len(loops) < 2:
            continue
        # A LuaJIT slot can be reused by a sibling loop, or by one
        # following it. Require every capture and close to belong to a
        # distinct iteration binding before removing the shared cell.
        starts = [start for start, _, _, _ in loops]
        stops = [end + 1 for _, end, _, _ in loops]
        bit = 1 << reg
        if any(
            stop > start or any(mask & bit for mask in visible[stop:start])
            for stop, start in zip([0, *stops], [*starts, len(visible)], strict=True)
        ):
            continue
        releasing_closes = {at for at, mask in masks.items() if mask & bit}
        if releasing_closes != {end for _, end, _, _ in loops}:
            continue
        owners = {owner: (start, end) for start, end, _, owner in loops}
        if any(
            (owner := ssa.reads[pc].get(reg)) not in owners
            or not owners[owner][0] <= pc < owners[owner][1]
            for pc in captured[reg]
        ):
            continue
        slots[reg] = {
            _iteration_label(names, start, first, owner) for start, _, first, owner in loops
        }
        result.add(reg)
    return result


def isolated_captures(
    ssa: SSA,
    names: Names,
    masks: dict[int, int],
    visible: list[int],
    slots: dict[int, set[str]],
    *,
    infer_recursive_siblings: bool,
) -> set[int]:
    """Separate a nonrepeating capture lifetime from other uses of a stripped slot.

    A private local can replace the cell if there is one reaching definition,
    it never flows into a merge and no write can affect the open binding.
    A recursive declaration can share that definition with later closures
    in its block. The emitter must place it in a scope ending at the close.
    """
    cfg = ssa.cfg
    if any(dst <= block.start for block in cfg.blocks.values() for dst in block.successors):
        return set()
    sites: dict[int, list[int]] = {}
    updates: dict[int, set[int]] = {}
    for ins in cfg.code:
        if ins.name == "CLOSURE":
            for reg in cfg.effects[ins.pc].reads:
                sites.setdefault(reg, []).append(ins.pc)
        for reg in cfg.effects[ins.pc].writes:
            if visible[ins.pc] & (1 << reg):
                updates.setdefault(reg, set()).add(ins.pc)
    merged = {
        v for group in ssa.phis.values() for phi in group.values() for v in phi.incoming.values()
    }
    result = set()
    for reg, captures in sites.items():
        if len(names.scopes) + len(names.regs) > 145:
            continue
        pc = captures[0]
        recursive = cfg.code[pc].a == reg
        siblings = len(captures) > 1
        if siblings and (
            not infer_recursive_siblings or not recursive or cfg.owner[pc] not in cfg.idom
        ):
            continue
        ends = [at for at, mask in masks.items() if mask & (1 << reg)]
        if len(ends) != 1 or ends[0] <= pc or close_level(cfg.code[ends[0]]) < 0:
            continue
        # Self-recursion binds the destination, not the value it replaced.
        if updates.get(reg, set()) != ({pc} if recursive else set()):
            continue
        value = (ssa.writes if recursive else ssa.reads)[pc].get(reg)
        if value is None or value in merged or not value[1]:
            continue
        start = ssa.lifetimes[value][0]
        if siblings and any(
            not pc < site < ends[0]
            or cfg.owner[site] != cfg.owner[pc]
            or ssa.reads[site].get(reg) != value
            for site in captures[1:]
        ):
            continue
        if (
            ssa.writes[start] != {reg: value}
            or start > pc
            or (
                not recursive
                and cfg.code[start].name
                not in (
                    "GETTABLE",
                    "GETTABUP",
                    "GETFIELD",
                    "GETUPVAL",
                    "GETGLOBAL",
                    "MOVE",
                    "LOADK",
                    "CALL",
                )
            )
            or not all(start <= use < ends[0] for use in ssa.uses.get(value, ()))
        ):
            continue
        name = names.allocate(f"captured_{reg}")
        names.values[value] = name
        if cfg.code[start].name == "MOVE" and cfg.code[start].b > reg:
            # The compiler can reserve a local with nil, compute a call
            # above it, then move the result down before its first capture.
            old = (reg, value[1] - 1)
            prior = ssa.lifetimes.get(old)
            if (
                prior
                and old[1] > 0
                and not ssa.uses.get(old)
                and old not in names.values
                and cfg.owner[prior[0]] == cfg.owner[start]
                and prior[0] < start
                and cfg.code[prior[0]].name == "LOADNIL"
                and ssa.writes[prior[0]] == {reg: old}
                and not any(0 <= close_level(i) <= reg for i in cfg.code[prior[0] : start])
            ):
                names.values[old] = name
                start = prior[0]
        names.scopes[name] = start + 1, ends[0]
        if siblings:
            names.recursive_siblings[name] = start, ends[0]
        slots[reg] = {name}
        result.add(reg)
    return result


def separate_captures(
    ssa: SSA, names: Names, masks: dict[int, int], visible: list[int], slots: dict[int, set[str]]
) -> set[int]:
    """Give two disjoint captures of the same stripped slot separate bindings.

    An earlier definition born and closed in a single, nonrepeating block
    has a lexical identity of its own. A later closure can then capture the
    ordinary register without a shared cell or a wrapper factory.
    """
    cfg = ssa.cfg
    result: set[int] = set()
    last_capture = {
        r: op.pc for op in cfg.code if op.name == "CLOSURE" for r in cfg.effects[op.pc].reads
    }
    back = [(dst, b.stop) for b in cfg.blocks.values() for dst in b.successors if dst <= b.start]
    for reg in slots:
        bit = 1 << reg
        ends = [pc for pc, mask in masks.items() if mask & bit]
        if (
            len(ends) != 1
            or last_capture[reg] <= ends[0]
            or len(names.scopes) + len(names.regs) > 145
        ):
            continue
        end = ends[0]
        block = cfg.owner[end]
        if cfg.code[end].name != "CLOSE" or any(lo <= end and block < hi for lo, hi in back):
            continue
        start = next((at for at in range(end - 1, block - 1, -1) if reg in ssa.writes[at]), None)
        if start is None or visible[start] & bit or cfg.code[start].name == "CLOSURE":
            continue
        value = ssa.writes[start][reg]
        uses = ssa.uses.get(value, ())
        if (
            not all(start < pc < end for pc in uses)
            or not any(cfg.code[pc].name == "CLOSURE" for pc in uses)
            or len(ssa.writes[start]) != 1
        ):
            continue
        name = names.allocate(f"captured_{reg}")
        names.values[value] = name
        names.scopes[name] = start + 1, end
        slots[reg].add(name)
        result.add(reg)
    return result


def loop_depth(ssa: SSA) -> list[int]:
    """Count the backward edges spanning each instruction."""
    cfg = ssa.cfg
    delta = [0] * (len(cfg.code) + 1)
    for block in cfg.blocks.values():
        for dest in block.successors:
            if dest <= block.start:
                delta[dest] += 1
                delta[block.stop] -= 1
    for pc in range(1, len(delta)):
        delta[pc] += delta[pc - 1]
    return delta


def repeat_resources(
    ssa: SSA,
    names: Names,
    masks: dict[int, int],
    visible: list[int],
    slots: dict[int, set[str]],
) -> dict[int, str]:
    """Bind a fresh resource captured before both exits from a repeat condition."""
    cfg = ssa.cfg
    sites: dict[int, list[int]] = defaultdict(list)
    for op in cfg.code:
        if op.name == "CLOSURE":
            for reg in cfg.effects[op.pc].reads:
                sites[reg].append(op.pc)
    result = {}
    repeating = loop_depth(ssa)
    for reg, captures in sites.items():
        ends = sorted(pc for pc, mask in masks.items() if mask & (1 << reg))
        if len(ends) != 2 or ends[1] != ends[0] + 2:
            continue
        end = ends[0]
        back = end + (3 if cfg.code[end].version == "5.4" else 1)
        if (
            back >= len(cfg.code)
            or cfg.code[back].name != "JMP"
            or (head := cfg.code[back].target) is None
            or any(cfg.code[pc].name != "CLOSE" or cfg.code[pc].a != reg for pc in ends)
        ):
            continue
        value = ssa.reads[captures[0]].get(reg)
        if not value or not value[1]:
            continue
        start, last = ssa.lifetimes[value]
        marker = start + 1
        # The same register may initialize another local after the
        # repeat. That local must have an independent reaching value
        # and no further loop or close to cross.
        resume = ends[1] + (2 if cfg.code[end].version == "5.4" else 1)
        later = [pc for pc in captures if pc >= end]
        if any(
            pc < resume
            or repeating[pc]
            or (next_value := ssa.reads[pc].get(reg)) is None
            or ssa.lifetimes[next_value][0] < resume
            for pc in later
        ):
            continue
        if (
            not head <= start < marker < captures[0] <= last < end
            or cfg.code[marker].name != "TBC"
            or cfg.code[marker].a != reg
            or cfg.code[start].name != "CALL"
            or ssa.writes[start] != {reg: value}
            or visible[start] & (1 << reg)
            or any(ssa.reads[pc].get(reg) != value for pc in captures if pc < end)
            or any(reg in row for row in ssa.writes[marker:end])
            or any(
                value in group[reg].incoming.values() for group in ssa.phis.values() if reg in group
            )
        ):
            continue
        # Every closure binds this one immutable resource, and no
        # capture can remain open at the next initialization.
        name = names.values.get(value) or names.allocate(f"resource_{reg}")
        names.values[value] = name
        names.scopes[name] = marker, end
        result[marker] = name
        slots[reg] = {name, *(names.capture(pc, reg) for pc in later)}
    return result


def closed_jit_values(
    ssa: SSA,
    names: Names,
    masks: dict[int, int],
    visible: list[int],
    slots: dict[int, set[str]],
    excluded: set[int],
    limit: int,
) -> set[int]:
    """Separate closed LuaJIT locals when the same slot is reused.

    Several closures may share the same value, even when an unrelated
    loop runs between definition and capture. A single declaration is
    sufficient only if the definition and its captures cannot repeat,
    the parent never overwrites an open slot and no value crosses CLOSE.
    """
    cfg = ssa.cfg
    delta = loop_depth(ssa)
    sites: dict[int, list[int]] = {}
    modified: set[int] = set()
    recursive: set[int] = set()
    for ins in cfg.code:
        if ins.name == "CLOSURE":
            for reg in cfg.effects[ins.pc].reads:
                sites.setdefault(reg, []).append(ins.pc)
        for reg in cfg.effects[ins.pc].writes:
            if visible[ins.pc] & (1 << reg):
                if ins.name == "CLOSURE" and reg == ins.a and reg in cfg.effects[ins.pc].reads:
                    recursive.add(ins.pc)
                else:
                    modified.add(reg)
    merged = {
        v for phis in ssa.phis.values() for phi in phis.values() for v in phi.incoming.values()
    }
    result: set[int] = set()
    for reg, captures in sites.items():
        if reg in modified or reg in excluded:
            continue
        ends = sorted(pc for pc, mask in masks.items() if mask & (1 << reg))
        if not ends or any(delta[pc] for pc in ends):
            continue
        groups: dict[int, Value] = {}
        for pc in captures:
            own = pc in recursive and cfg.code[pc].a == reg
            value = (ssa.writes if own else ssa.reads)[pc].get(reg)
            if value is None or not value[1] or value in merged or delta[pc]:
                break
            at = bisect_left(ends, pc)
            # FNEW captures its own destination, not the previous value
            # of the slot. It may start a new lifetime only after a close
            # that every incoming path has executed.
            if own and (not at or not cfg.dominates(cfg.owner[ends[at - 1]], cfg.owner[pc])):
                break
            end = ends[at] if at < len(ends) else len(cfg.code)
            if end in groups:
                if value != groups[end]:
                    break
                continue
            start, last = ssa.lifetimes[value]
            if last >= end:
                # SSA also lists the later self-capture as a read of
                # the closed value. Reject every other reader or merge.
                stale = [use for use in ssa.uses[value] if use >= end]
                if (
                    len(stale) != 1
                    or stale[0] not in recursive
                    or cfg.code[stale[0]].a != reg
                    or ssa.reads[stale[0]].get(reg) != value
                    or not cfg.dominates(cfg.owner[end], cfg.owner[stale[0]])
                ):
                    break
            if (
                delta[start]
                or ssa.writes[start] != {reg: value}
                or cfg.code[start].name
                not in (
                    "NEWTABLE",
                    "CLOSURE",
                    "GETGLOBAL",
                    "GETTABLE",
                    "GETUPVAL",
                    "MOVE",
                    "LOADK",
                    "LOADNIL",
                    "CALL",
                    "CONCAT",
                )
                or any(
                    cfg.code[k].name in ("FORPREP", "FORLOOP", "TFORLOOP", "TFORCALL")
                    for k in ssa.uses[value]
                )
            ):
                break
            groups[end] = value
        else:
            if len(names.regs) + len(names.scopes) + len(ends) > limit or not all(
                k in groups for k in ends
            ):
                continue
            labels = set()
            for end in ends:
                value = groups[end]
                name = names.allocate(f"captured_{reg}")
                names.values[value] = name
                names.scopes[name] = ssa.lifetimes[value][0] + 1, end
                labels.add(name)
            if len(cfg.code) in groups:
                labels.add(names.regs[reg])
            slots[reg] = labels
            result.add(reg)
    return result


def jit_reused_tables(
    ssa: SSA,
    p: Prototype,
    names: Names,
    visible: list[int],
    slots: dict[int, set[str]],
    excluded: set[int],
    limit: int,
) -> set[int]:
    """Separate a closed, immutable table binding from a later mutable binding."""
    cfg = ssa.cfg
    sites: dict[int, list[int]] = defaultdict(list)
    boundaries: dict[int, list[int]] = defaultdict(list)
    closes: list[Instruction] = []
    for ins in cfg.code:
        if ins.name == "CLOSURE":
            for reg in cfg.effects[ins.pc].reads:
                if reg >= p.params and reg not in excluded:
                    sites[reg].append(ins.pc)
        elif ins.name == "CLOSE":
            closes.append(ins)
            if ins.pc + 1 == len(cfg.code):
                continue
            following = cfg.code[ins.pc + 1]
            if following.name == "NEWTABLE" and following.a == ins.a:
                boundaries[ins.a].append(ins.pc)

    if not boundaries:
        return set()
    repeating = loop_depth(ssa)
    result = set()
    for reg, captures in sites.items():
        ends = boundaries.get(reg, ())
        if len(ends) != 1 or len(names.regs) + len(names.scopes) + 2 > limit:
            continue
        end = ends[0]
        start_later = end + 1
        bit = 1 << reg
        split = bisect_left(captures, end)
        # The close can have no reaching capture when the entire arm returns.
        # In either case no earlier upvalue may still be live at the new table.
        if (
            split == 0
            or split == len(captures)
            or repeating[end]
            or repeating[start_later]
            or visible[start_later] & bit
            or any(ins.pc > end and ins.a <= reg for ins in closes)
        ):
            continue
        early = ssa.reads[captures[0]].get(reg)
        if early is None or not early[1]:
            continue
        start_early = ssa.lifetimes[early][0]
        if (
            not start_early < captures[0]
            or cfg.code[start_early].name != "NEWTABLE"
            or ssa.writes[start_early].get(reg) != early
            or repeating[start_early]
            or visible[start_early] & bit
            or any(start_early < ins.pc < end and ins.a <= reg for ins in closes)
            or any(reg in row for row in ssa.writes[start_early + 1 : end])
            or not all(start_early < use < end for use in ssa.uses.get(early, ()))
        ):
            continue
        if any(
            ssa.reads[pc].get(reg) != early
            or cfg.code[pc].a == reg
            or repeating[pc]
            or not cfg.dominates(cfg.owner[start_early], cfg.owner[pc])
            or not any(
                uv.instack and uv.index == reg and uv.kind == 1
                for uv in p.children[cfg.code[pc].bx].upvalues
            )
            for pc in captures[:split]
        ):
            continue

        # The second cell is initialized once and stays open until return.
        # Reassignments and their phi values must all belong to this cell.
        start_block = cfg.owner[start_later]
        later_writes = {
            pc: row[reg]
            for pc, row in enumerate(ssa.writes[start_later:], start_later)
            if reg in row
        }
        phis = {pc: group[reg] for pc, group in ssa.phis.items() if reg in group}
        later = set(later_writes.values()) | {
            phi.value for pc, phi in phis.items() if pc > start_later
        }
        if (
            len(later_writes) < 2
            or any(
                pc != start_later
                and (not visible[pc] & bit or not cfg.dominates(start_block, cfg.owner[pc]))
                for pc in later_writes
            )
            or any(
                early in phi.incoming.values()
                or (pc > start_later and not later.issuperset(phi.incoming.values()))
                for pc, phi in phis.items()
            )
            or any(
                repeating[pc] or cfg.code[pc].a == reg or ssa.reads[pc].get(reg) not in later
                for pc in captures[split:]
            )
            or any(
                use <= start_later or not cfg.dominates(start_block, cfg.owner[use])
                for value in later
                for use in ssa.uses.get(value, ())
            )
        ):
            continue

        first = names.allocate(f"captured_{reg}")
        second = names.allocate(f"captured_{reg}")
        names.values[early] = first
        for value in later:
            names.values[value] = second
        names.scopes[first] = start_early + 1, end
        names.scopes[second] = start_later + 1, len(cfg.code)
        names.closed_captures[first] = start_early, end
        slots[reg] = {first, second}
        result.add(reg)
    return result


def _interval_values(ssa: SSA, start: int, end: int, reg: int) -> set[Value]:
    """Collect writes and merges in a single-entry region ending at a close."""
    cfg = ssa.cfg
    first = cfg.owner[start]
    values = {row[reg] for row in ssa.writes[start:end] if reg in row}
    if first == cfg.owner[end]:
        return values
    # A conditional or loop carries the binding through its merges.
    # Every path enters at the declaration, then exits through a close
    # (possibly on a conditional edge) or by returning from the function.
    for pc in range(first, end + 1):
        block = cfg.blocks.get(pc)
        if not block:
            continue
        if pc != first and any(pred < first or pred >= end for pred in block.predecessors):
            return set()
        if block.stop <= end:
            for target in block.successors:
                if start <= target <= end:
                    continue
                if target != end + 1 or not 0 <= close_level(cfg.code[block.stop - 1]) <= reg:
                    return set()
        if pc > start and (phi := ssa.phis.get(pc, {}).get(reg)):
            values.add(phi.value)
    return values


def _close_boundaries(
    code: list[Instruction], closes: list[tuple[int, int]], reg: int
) -> list[int]:
    """Coalesce 5.2/5.3 closing jumps to a single lexical exit."""
    ends: list[int] = []
    for pc, level in closes:
        if level > reg:
            continue
        # Both the early exit and the final fall-through jump close
        # this binding. Never cross a close with another destination.
        if ends and code[pc].name == "JMP" and code[ends[-1]].target == code[pc].target:
            ends[-1] = pc
        else:
            ends.append(pc)
    return ends


def short_circuit_call(ssa: SSA, visible: list[int], join: int, reg: int) -> int | None:
    """Return the call that starts a private, single-register short circuit."""
    cfg = ssa.cfg
    phi = ssa.phis.get(join, {}).get(reg)
    if join < 4 or phi is None or not ssa.private_join(phi, join - 4, join):
        return None
    call, test, jump, default = cfg.code[join - 4 : join]
    if (
        (call.name, call.a, call.c) == ("CALL", reg, 2)
        and (test.name, test.a) == ("TEST", reg)
        and cfg.owner[test.pc] == cfg.owner[call.pc]
        and jump.name == "JMP"
        and close_level(jump) < 0
        and jump.target == join
        and default.name in ("LOADK", "LOADBOOL")
        and default.a == reg
        and (default.name != "LOADBOOL" or default.c == 0)
        and ssa.reads[test.pc].get(reg) == ssa.writes[call.pc].get(reg)
        and not any(visible[q] & (1 << reg) for q in range(call.pc, join))
        and phi.incoming
        == {
            cfg.owner[jump.pc]: ssa.writes[call.pc].get(reg),
            cfg.owner[default.pc]: ssa.writes[default.pc].get(reg),
        }
    ):
        return call.pc
    return None


def _boolean_capture_initializer(
    ssa: SSA,
    reg: int,
    override: int,
    end: int,
    sites: list[int],
    first: int,
    stop: int,
) -> Value | None:
    """Recover the Boolean that reaches a capture in the sibling arm."""
    cfg = ssa.cfg
    write = cfg.code[override]
    if (write.name, write.a, write.c) != ("LOADBOOL", reg, 0) or write.b not in (0, 1):
        return None
    arm = cfg.blocks[cfg.owner[override]]
    if (
        any(op.name != "LOADBOOL" or op.c or op.a == reg for op in cfg.code[arm.start : override])
        or len(arm.predecessors) != 1
        or arm.predecessors[0] < 0
        or cfg.dominates(arm.start, cfg.owner[end])
    ):
        return None
    branch = cfg.blocks[arm.predecessors[0]]
    if len(branch.successors) != 2 or cfg.code[branch.stop - 1].name not in TESTS:
        return None
    sibling = next(target for target in branch.successors if target != arm.start)
    if cfg.dominates(sibling, arm.start):
        return None
    overwritten = ssa.writes[override].get(reg)
    if overwritten is None:
        return None
    initial = None
    for index in range(first, stop):
        site = sites[index]
        value = ssa.reads[site].get(reg)
        if value is None or not value[1]:
            return None
        if value == overwritten:
            if not cfg.dominates(arm.start, cfg.owner[site]):
                return None
        elif (
            (initial is not None and value != initial)
            or not cfg.dominates(sibling, cfg.owner[site])
            or cfg.dominates(arm.start, cfg.owner[site])
        ):
            return None
        else:
            initial = value
    if initial is None:
        return None
    start = ssa.lifetimes[initial][0]
    if not 0 <= start < branch.stop - 1 or cfg.owner[start] != branch.start:
        return None
    init = cfg.code[start]
    if (
        (init.name, init.a, init.c) == ("LOADBOOL", reg, 0)
        and init.b == 1 - write.b
        and ssa.writes[start].get(reg) == initial
        and cfg.dominates(branch.start, cfg.owner[end])
    ):
        return initial
    return None


def _loop_capture_initializer(ssa: SSA, join: int, captured: Value) -> Value | None:
    """Find a tested local or a Boolean initialized before its guarded override."""
    cfg = ssa.cfg
    reg = captured[0]
    phi = ssa.phis.get(join, {}).get(reg)
    if not phi or phi.value != captured or len(phi.incoming) != 2:
        return None
    for pred, value in phi.incoming.items():
        if pred < 0 or not value[1]:
            continue
        jump = cfg.code[cfg.blocks[pred].stop - 1]
        if jump.pc <= 0 or (jump.name, jump.target) != ("JMP", join):
            continue
        test = cfg.code[jump.pc - 1]
        start = ssa.lifetimes[value][0]
        if (
            (test.name, test.a) == ("TEST", reg)
            and 0 <= start < test.pc
            and cfg.owner[start] == cfg.owner[test.pc]
            and ssa.reads[test.pc].get(reg) == value == ssa.writes[start].get(reg)
            and ssa.private_join(phi, start, join)
        ):
            return value
    values = set(phi.incoming.values())
    if len(values) != 2 or any(not value[1] for value in values):
        return None
    first, later = sorted(values, key=lambda value: ssa.lifetimes[value][0])
    start, update = (ssa.lifetimes[value][0] for value in (first, later))
    if (
        0 <= start < update < join
        and cfg.dominates(cfg.owner[start], cfg.owner[update])
        and cfg.owner[start] != cfg.owner[update]
        and ssa.private_join(phi, start, join)
        and all(
            (cfg.code[pc].name, cfg.code[pc].a, cfg.code[pc].c) == ("LOADBOOL", reg, 0)
            and ssa.writes[pc].get(reg) == value
            for pc, value in ((start, first), (update, later))
        )
    ):
        return first
    return None


def _final_nullable_capture(
    ssa: SSA, reg: int, site: int, previous: int, last: int, repeating: list[int]
) -> Value | None:
    """Find a fresh nil local and its conditional definitions after a close."""
    cfg = ssa.cfg
    joined = ssa.reads[site].get(reg)
    if joined is None or not joined[1]:
        return None
    join = ssa.lifetimes[joined][0]
    phi = ssa.phis.get(join, {}).get(reg)
    if (
        phi is None
        or phi.value != joined
        or not previous < last < join <= site
        or not cfg.dominates(cfg.owner[join], cfg.owner[site])
    ):
        return None
    values = set(phi.incoming.values())
    if not values or any(not v[1] for v in values):
        return None
    initial = min(values, key=lambda v: ssa.lifetimes[v][0])
    start = ssa.lifetimes[initial][0]
    if (
        not previous < start < last
        or cfg.code[start].name != "LOADNIL"
        or ssa.writes[start] != {reg: initial}
        or not cfg.dominates(cfg.owner[start], cfg.owner[join])
        or not ssa.private_join(phi, start, join)
        or any(repeating[start : join + 1])
        or {v[reg] for v in ssa.writes[start:join] if reg in v} != values
    ):
        return None
    return initial


def closed_intervals(
    ssa: SSA,
    names: Names,
    visible: list[int],
    slots: dict[int, set[str]],
    excluded: set[int],
    params: int,
    *,
    infer_loop_captures: bool,
    terminal_captures: bool,
    infer_closed_captures: bool = True,
    jit_closes: dict[int, int] | None = None,
) -> set[int]:
    """Separate consecutive lifetimes bounded by a capture and a complete close."""
    cfg = ssa.cfg
    # A loop may update the same cell on every iteration. It must not
    # repeat the declaration: that would require a fresh cell each time.
    repeating = loop_depth(ssa)
    has_loop = any(repeating)
    last_write = (
        {reg: pc for pc, row in enumerate(ssa.writes) for reg in row}
        if terminal_captures or jit_closes
        else {}
    )
    # A for loop gives its body a fresh lexical scope on every trip.
    # An initialization in the first block and a close immediately before
    # the latch can belong to that scope even in a stripped chunk.
    loop_locals: dict[int, tuple[int, int]] = {}
    # A 5.1 while loop closes its body locals immediately before jumping back.
    while_closes: dict[int, int] = {}
    for_bodies: list[tuple[int, int, int]] = []
    captures: dict[int, list[int]] = {}
    closes: list[tuple[int, int]] = []
    for op in cfg.code:
        if (
            (terminal_captures or jit_closes is not None)
            and infer_loop_captures
            and (op.name == "TFORLOOP" or (terminal_captures and op.name == "FORLOOP"))
            and (iteration := _iteration(cfg.code, op.pc, require_close=False))
        ):
            head, _, first, count = iteration
            for_bodies.append((head, op.pc, first + count))
        if op.name == "CLOSURE":
            for reg in cfg.effects[op.pc].reads:
                if reg >= params and reg not in excluded:
                    captures.setdefault(reg, []).append(op.pc)
        level = close_level(op)
        if level >= 0:
            closes.append((op.pc, level))
            if loop := _iteration(cfg.code, op.pc + 1):
                head, _, first, count = loop
                loop_locals[op.pc] = head, first + count
                # The compiler can close body locals and the iteration
                # variable with separate instructions before the latch.
                previous = cfg.code[op.pc - 1]
                if (
                    (
                        level <= first
                        or (
                            terminal_captures
                            and level >= first + count
                            and close_level(previous) > level
                        )
                    )
                    and close_level(previous) >= first + count
                    and (previous.name == "CLOSE" or previous.target == op.pc)
                ):
                    loop_locals[op.pc - 1] = head, first + count
            elif infer_loop_captures and op.name == "CLOSE" and op.pc + 1 < len(cfg.code):
                back = cfg.code[op.pc + 1]
                if back.name == "JMP" and back.target is not None and back.target < op.pc:
                    while_closes[op.pc] = back.target
    merged: dict[Value, set[Value]] = defaultdict(set)
    phi_inputs: dict[Value, set[Value]] = {}
    for group in ssa.phis.values():
        for phi in group.values():
            phi_inputs[phi.value] = set(phi.incoming.values())
            for operand in phi.incoming.values():
                merged[operand].add(phi.value)
    result = set()
    for reg, sites in captures.items():
        # CLOSE A, UCLO A and the closing form of JMP release the
        # entire suffix from A upward, including unmentioned slots.
        # Never extend a binding past the first such boundary.
        ends = _close_boundaries(cfg.code, closes, reg)
        if not ends:
            continue
        # Only a UCLO known to release this exact slot justifies
        # separating later assignments into a terminal JIT lifetime.
        jit = jit_closes is not None and any(jit_closes.get(at, 0) & (1 << reg) for at in ends)
        terminal_tail = (terminal_captures or jit) and sites[-1] > ends[-1]
        if len(names.scopes) + len(names.regs) + len(ends) > 145:
            continue
        groups: dict[int, tuple[int, set[Value]]] = {}
        checked_loops: set[int] = set()
        loop_slots: dict[int, tuple[int, int, Value]] = {}
        expanded = False
        for site_index, pc in enumerate(sites):
            at = bisect_left(ends, pc)
            terminal = at == len(ends)
            first_value = None
            if cfg.code[pc].a == reg:
                break
            if terminal:
                end = cfg.blocks[cfg.owner[pc]].stop
                if not terminal_tail:
                    break
                # A Lua 5.1 return closes live captures implicitly. If
                # control continues after this block, require a single
                # final definition outside any repeating region. An
                # unrelated loop elsewhere cannot reopen this binding.
                if has_loop or len(ends) == 1 or cfg.code[end - 1].name != "RETURN":
                    incoming = ssa.reads[pc].get(reg)
                    if not incoming or not incoming[1]:
                        break
                    init_pc = ssa.lifetimes[incoming][0]
                    if repeating[init_pc] or repeating[pc]:
                        break
                    if last_write.get(reg) != init_pc:
                        # A mutable terminal binding can be assigned after
                        # capture in the same nonrepeating basic block.
                        last = last_write.get(reg, -1)
                        if terminal_captures and infer_closed_captures:
                            first_value = _final_nullable_capture(
                                ssa, reg, pc, ends[-1], last, repeating
                            )
                        if first_value is None and not (
                            jit
                            and init_pc < pc < last
                            and cfg.owner[init_pc] == cfg.owner[pc] == cfg.owner[last]
                            and visible[last] & (1 << reg)
                        ):
                            break
                    end = len(cfg.code)
            else:
                end = ends[at]
            physical_close = terminal_captures and not terminal and cfg.code[end].name == "CLOSE"
            if end in loop_slots:
                continue
            if (
                physical_close
                and infer_closed_captures
                and end in loop_locals
                and sites[-1] > end
                and (loop := _iteration(cfg.code, end + 1))
            ):
                head, after, first, count = loop
                if (
                    cfg.code[end + 1].name == "TFORLOOP"
                    and first <= reg < first + count
                    and head <= pc < end
                    and not visible[end + 1] & (1 << reg)
                    and after < len(cfg.code)
                    and reg not in cfg.blocks[cfg.owner[after]].live_in
                    and (owner := ssa.writes[end + 1].get(reg)) is not None
                    and owner not in merged
                    and all(head <= at < end for at in ssa.uses.get(owner, ()))
                    and not any(reg in row for row in ssa.writes[head:end])
                    and not any(reg in row and row[reg] != owner for row in ssa.reads[head:end])
                    and all(
                        ssa.reads[k].get(reg) == owner
                        for k in sites[site_index : bisect_left(sites, end, site_index)]
                    )
                ):
                    # The loop declares and closes its iteration variable.
                    # Require a separate, proven lifetime for every later
                    # capture of the same physical slot.
                    loop_slots[end] = head, first, owner
                    expanded = True
                    continue
            if end in groups:
                if physical_close or terminal_tail or end in checked_loops:
                    start, values = groups[end]
                    if not start < pc < end or ssa.reads[pc].get(reg) not in values:
                        break
                continue
            value = ssa.reads[pc].get(reg)
            if not value or not value[1]:
                break
            start = ssa.lifetimes[value][0]
            # LuaJIT lowers a forward UCLO to CLOSE followed by JMP.
            # When the jump skips an else arm, the close can be earlier
            # than the instruction immediately before the loop latch.
            jit_arm_target = None
            if (
                not terminal
                and infer_closed_captures
                and (jit_closes or {}).get(end, 0) & (1 << reg)
                and end + 1 < len(cfg.code)
                and cfg.owner[end] == cfg.owner[end + 1]
            ):
                jump = cfg.code[end + 1]
                if (
                    jump.name == "JMP"
                    and jump.target is not None
                    and end + 2 < jump.target < len(cfg.code)
                    and not visible[jump.target] & (1 << reg)
                ):
                    jit_arm_target = jump.target
            for_head = (
                max(
                    (
                        head
                        for head, latch, floor in for_bodies
                        if head <= start < pc < end < latch
                        and cfg.code[end].a >= floor
                        and cfg.dominates(cfg.owner[head], cfg.owner[start])
                        and (
                            physical_close
                            or (jit_arm_target is not None and jit_arm_target <= latch)
                        )
                    ),
                    default=-1,
                )
                if (physical_close and infer_closed_captures) or jit_arm_target is not None
                else -1
            )
            through_test = False
            if first_value is not None:
                start, value = ssa.lifetimes[first_value][0], first_value
                through_test = True
                expanded = True
            if (
                physical_close
                and for_head >= 0
                and (initial := _loop_capture_initializer(ssa, start, value)) is not None
                and (init_pc := ssa.lifetimes[initial][0]) >= for_head
                and cfg.dominates(cfg.owner[init_pc], cfg.owner[end])
            ):
                start, value = init_pc, initial
                expanded = True
            if (
                physical_close
                and infer_closed_captures
                and cfg.code[start].name == "LOADBOOL"
                and cfg.code[end].a <= reg
                and (
                    initial := _boolean_capture_initializer(
                        ssa, reg, start, end, sites, site_index, bisect_left(sites, end, site_index)
                    )
                )
                is not None
            ):
                # Keep the earlier declaration in the shared region. The
                # ordinary interval checks below still validate its lifetime.
                start, value = ssa.lifetimes[initial][0], initial
                expanded = True
            if (
                not terminal
                and (physical_close or (jit_closes or {}).get(end, 0) & (1 << reg))
                and infer_closed_captures
                and (call := short_circuit_call(ssa, visible, start, reg)) is not None
                and ssa.phis[start][reg].value == value
                and cfg.dominates(cfg.owner[call], cfg.owner[pc])
                and cfg.dominates(cfg.owner[call], cfg.owner[end])
            ):
                value = ssa.writes[call][reg]
                start = call
                through_test = True
                expanded = True
            if repeating[start] or (not terminal and repeating[end]):
                loop_body = loop_locals.get(end)
                if loop_body:
                    if reg < loop_body[1]:
                        break
                    head_pc = loop_body[0]
                else:
                    head_pc = while_closes.get(end, -1)
                if (
                    not loop_body
                    and 0 <= for_head <= start
                    and cfg.dominates(cfg.owner[start], cfg.owner[pc])
                    and cfg.dominates(cfg.owner[start], cfg.owner[end])
                ):
                    # An interior arm can close its own local and then
                    # continue the loop. Validate that exact scope after lifting.
                    expanded = True
                    checked_loops.add(end)
                elif not loop_body or cfg.owner[start] != head_pc:
                    # A trailing guard can skip the declaration and its
                    # CLOSE together. The emitted declaration must stay
                    # in that arm, inside the matching loop.
                    if (
                        not infer_loop_captures
                        or head_pc < 0
                        or not cfg.dominates(head_pc, cfg.owner[start])
                        or not cfg.dominates(cfg.owner[start], cfg.owner[end])
                        or not cfg.dominates(cfg.owner[start], cfg.owner[pc])
                    ):
                        break
                    checked_loops.add(end)
            elif cfg.owner[start] != cfg.owner[pc] and not through_test:
                # A return closes its own bindings. The compiler can
                # still emit an unreachable CLOSE at the lexical end
                # of the arm. Require dominance of the live return.
                boundary = end
                if (
                    physical_close
                    and infer_closed_captures
                    and end > pc
                    and cfg.owner[end] not in cfg.idom
                    and cfg.code[end - 1].name == "RETURN"
                    and cfg.owner[end - 1] in cfg.idom
                ):
                    boundary = end - 1
                if not (
                    physical_close
                    and cfg.dominates(cfg.owner[start], cfg.owner[pc])
                    and cfg.dominates(cfg.owner[start], cfg.owner[boundary])
                ):
                    break
                expanded = True
            initializer = cfg.code[start]
            if (
                terminal
                and terminal_captures
                and initializer.name == "LOADNIL"
                and last_write.get(reg) == start
                and cfg.owner[start] == cfg.owner[pc]
                and not repeating[start]
            ):
                # The last nil binding closes on return. A synthetic
                # trailing RETURN does not end another lexical scope.
                end = len(cfg.code)
            new_nil = (
                physical_close or (terminal and terminal_captures)
            ) and initializer.name == "LOADNIL"
            private_closure = (
                physical_close
                and infer_closed_captures
                and initializer.name == "CLOSURE"
                and initializer.a == reg
                and reg not in cfg.effects[start].reads
                and all(
                    0 <= use < end and cfg.owner[use] == cfg.owner[start]
                    for use in ssa.uses.get(value, ())
                )
            )
            expanded |= private_closure
            new_call = (
                physical_close
                and initializer.name == "CALL"
                and initializer.a == reg
                and len(ssa.writes[start]) > 1
                and not any(visible[start] & (1 << r) for r in ssa.writes[start])
            )
            expanded |= new_nil or new_call
            if (
                not start < pc < end
                or visible[start] & (1 << reg)
                or (at and start <= ends[at - 1])
                or ssa.writes[start].get(reg) != value
                or (
                    len(ssa.writes[start]) != 1
                    and not (
                        jit
                        and cfg.code[start].name == "LOADNIL"
                        and not any(visible[start] & (1 << r) for r in ssa.writes[start])
                    )
                    and not (
                        initializer.name == "CALL"
                        and initializer.c == len(ssa.writes[start]) + 1
                        and (cfg.code[start + 1].name == "TBC" or new_call)
                    )
                )
                or (
                    not (jit and initializer.name in ("CLOSURE", "LOADNIL"))
                    and not private_closure
                    and not new_nil
                    and initializer.semantic
                    not in (
                        "GETTABLE",
                        "GETTABUP",
                        "GETUPVAL",
                        "GETGLOBAL",
                        "LOADK",
                        "LOADBOOL",
                        "MOVE",
                        "NEWTABLE",
                        "CALL",
                        "VARARG",
                        "CONCAT",
                    )
                )
            ):
                break
            values = (
                {row[reg] for row in ssa.writes[start:end] if reg in row}
                if terminal
                else _interval_values(ssa, start, end, reg)
            )
            if first_value is not None:
                values.add(ssa.reads[pc][reg])
            if not values:
                break
            # Neither a regular read nor a phi edge may carry this
            # lifetime past its end, even with a use at the same PC.
            if any(
                (v in merged and not merged[v] <= values)
                or (
                    (physical_close or (jit_arm_target is not None and end in checked_loops))
                    and v in phi_inputs
                    and not phi_inputs[v] <= values
                )
                or any(not start <= use < end for use in ssa.uses.get(v, ()))
                for v in values
            ):
                break
            groups[end] = start, values
        else:
            if expanded:
                if not infer_closed_captures:
                    continue
                # A path can skip a physical close. Even a write with no
                # SSA users can change the value seen by an open closure.
                covered = set().union(*(values for _, values in groups.values()))
                if any(
                    visible[pc] & (1 << reg) and reg in row and row[reg] not in covered
                    for pc, row in enumerate(ssa.writes)
                ):
                    continue
            if terminal_tail and len(names.scopes) + len(names.regs) + len(groups) > 145:
                continue
            labels = {_iteration_label(names, *group) for group in loop_slots.values()}
            for end, (start, values) in groups.items():
                prior = start - 1
                if (
                    jit
                    and prior >= 0
                    and cfg.code[start].name == "CLOSURE"
                    and cfg.code[prior].name == "LOADNIL"
                    and cfg.owner[prior] == cfg.owner[start]
                    and (before := ssa.writes[prior].get(reg)) is not None
                    and before not in names.values
                    and before not in merged
                    and not ssa.uses.get(before)
                    and not visible[prior] & (1 << reg)
                ):
                    # Preserve the nil reservation overwritten by the first
                    # FNEW so it can share its binding with the closure.
                    values.add(before)
                    start = prior
                label = names.allocate(f"captured_{reg}")
                for value in values:
                    names.values[value] = label
                names.scopes[label] = start + 1, end
                if expanded and end < len(cfg.code):
                    names.closed_captures[label] = start, end
                if end in checked_loops:
                    names.loop_captures[label] = start, end
                labels.add(label)
            slots[reg] = labels
            result.add(reg)
    return result


def reused_values(ssa: SSA, visible: list[int], cells: dict[int, str]) -> set[Value]:
    """Find independent slot definitions following the last open capture.

    A new SSA value can use an ordinary local if the old cell is no longer
    open on any path. Retain the cell for phi inputs, loop control storage,
    and values used by a backward edge before that boundary.
    """
    if not cells or not visible:
        return set()
    boundary = {r: -1 for r in cells}
    remaining = set(cells)
    for pc in reversed(range(len(visible))):
        for reg in tuple(remaining):
            if visible[pc] & (1 << reg):
                boundary[reg] = pc
                remaining.remove(reg)
        if not remaining:
            break
    merged = {
        v for group in ssa.phis.values() for phi in group.values() for v in phi.incoming.values()
    }
    detached = set()
    for pc, row in enumerate(ssa.writes):
        if ssa.cfg.code[pc].name in ("FORPREP", "FORLOOP", "TFORPREP", "TFORLOOP", "TFORCALL"):
            continue
        for reg, value in row.items():
            if reg not in boundary or pc <= boundary[reg] or value in merged:
                continue
            uses = ssa.uses.get(value, ())
            # Generic for displays the iterator inputs at its entry
            # jump, but the VM reads them in the separate latch block.
            # Keep such hidden uses and all cross-block values in the
            # same storage as the rest of the slot.
            if uses and all(
                at > pc
                and ssa.cfg.owner[at] == ssa.cfg.owner[pc]
                and ssa.cfg.code[at].name
                not in (
                    "FORPREP",
                    "FORLOOP",
                    "TFORPREP",
                    "TFORLOOP",
                    "TFORCALL",
                    "CLOSURE",
                    "CLOSE",
                    "JMP",
                )
                for at in uses
            ):
                detached.add(value)
    return detached
