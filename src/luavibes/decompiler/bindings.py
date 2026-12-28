"""Track references to heap-backed local variables across lexical lifetimes."""

from __future__ import annotations

from bisect import bisect_left
from collections import deque

from ..analysis import SSA, Value
from ..opcodes import Instruction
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


def iterator_captures(ssa: SSA, masks: dict[int, int], visible: list[int]) -> set[int]:
    """Recognize a captured iteration variable closed immediately at its latch."""
    cfg = ssa.cfg
    captured: dict[int, list[int]] = {}
    for pc, ins in enumerate(cfg.code):
        if ins.name == "CLOSURE":
            for reg in cfg.effects[pc].reads:
                captured.setdefault(reg, []).append(pc)
    result = set()
    for pc, op in enumerate(cfg.code):
        classic = op.version == "5.1"
        if op.name != ("TFORLOOP" if classic else "TFORCALL") or pc < 2 or pc + 1 >= len(cfg.code):
            continue
        back = cfg.code[pc + 1]
        close = cfg.code[pc - 1]
        if close.name != "CLOSE" and not (close.name == "JMP" and close.target == pc):
            continue
        if back.name != ("JMP" if classic else "TFORLOOP") or back.target is None:
            continue
        start = back.target
        if (
            not 0 < start < pc
            or cfg.code[start - 1].name != ("TFORPREP" if op.modern else "JMP")
            or cfg.code[start - 1].target != pc
        ):
            continue
        first = op.a + (4 if op.version == "5.4" else 3)
        for reg in range(first, first + op.c):
            sites = captured.get(reg)
            if not sites or not masks.get(pc - 1, 0) & (1 << reg) or visible[pc] & (1 << reg):
                continue
            if pc + 2 < len(cfg.code) and reg in cfg.blocks[cfg.owner[pc + 2]].live_in:
                continue
            # The iterator supplied this value to every capture. A second
            # binding, another close path, or a live-out slot needs a cell.
            owner = ssa.writes[pc].get(reg)
            if (
                owner is not None
                and all(start <= k < pc - 1 and ssa.reads[k].get(reg) == owner for k in sites)
                and not any(mask & (1 << reg) and k != pc - 1 for k, mask in masks.items())
            ):
                result.add(reg)
    return result


def isolated_captures(
    ssa: SSA, names: Names, masks: dict[int, int], visible: list[int], slots: dict[int, set[str]]
) -> set[int]:
    """Separate a single nonrepeating capture from other uses of a stripped slot.

    A definition and its closure can lie in different arms of a conditional.
    A private local can replace the cell if there is one reaching definition,
    it never flows into a merge and no write can affect the open binding.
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
        if len(captures) != 1 or len(names.scopes) + len(names.regs) > 145:
            continue
        pc = captures[0]
        ends = [at for at, mask in masks.items() if mask & (1 << reg)]
        if len(ends) != 1 or ends[0] <= pc or close_level(cfg.code[ends[0]]) < 0:
            continue
        # Self-recursion binds the destination, not the value it replaced.
        recursive = cfg.code[pc].a == reg
        if updates.get(reg, set()) != ({pc} if recursive else set()):
            continue
        value = (ssa.writes if recursive else ssa.reads)[pc].get(reg)
        if value is None or value in merged or not value[1]:
            continue
        start = ssa.lifetimes[value][0]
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
                )
            )
            or not all(start <= use < ends[0] for use in ssa.uses.get(value, ()))
        ):
            continue
        name = names.allocate(f"captured_{reg}")
        names.values[value] = name
        names.scopes[name] = start + 1, ends[0]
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
    delta = [0] * (len(cfg.code) + 1)
    for block in cfg.blocks.values():
        for dest in block.successors:
            if dest <= block.start:
                delta[dest] += 1
                delta[block.stop] -= 1
    for pc in range(1, len(delta)):
        delta[pc] += delta[pc - 1]
    sites: dict[int, list[int]] = {}
    modified: set[int] = set()
    for ins in cfg.code:
        if ins.name == "CLOSURE":
            for reg in cfg.effects[ins.pc].reads:
                sites.setdefault(reg, []).append(ins.pc)
        for reg in cfg.effects[ins.pc].writes:
            if visible[ins.pc] & (1 << reg):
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
            value = ssa.reads[pc].get(reg)
            if value is None or not value[1] or value in merged or delta[pc]:
                break
            at = bisect_left(ends, pc)
            end = ends[at] if at < len(ends) else len(cfg.code)
            if end in groups:
                if value != groups[end]:
                    break
                continue
            start, last = ssa.lifetimes[value]
            if (
                delta[start]
                or last >= end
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
