"""Translate historical stack operations to register data flow, retaining native PCs."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace

from ..chunk.prototype import Chunk, Prototype
from ..errors import ReconstructionError
from ..ir.lowering import RegisterBuilder
from ..opcodes import TABLES
from ..opcodes.tables import STACK_COMPARE
from .frames import CMP, Frame, Step, frames, operation
from .frames import step as stack_step
from .model import Row, StackPrototype

_BASE = TABLES["5.1"]
IR_TABLE = replace(
    _BASE,
    entries={
        **_BASE.entries,
        **{len(_BASE.entries) + j: (name, "ABC") for j, name in enumerate(STACK_COMPARE)},
    },
)
ORD = {name: k for k, (name, _) in IR_TABLE.entries.items()}


class Lowerer(RegisterBuilder[StackPrototype]):
    def __init__(self, p: StackPrototype, version: str):
        self.version = version
        self.steps = frames(p, version)
        self.redirect: dict[int, int] = {}
        self.loops = self._loops(p) if version == "4.0" else {}
        self.local_captures: dict[int, tuple[int, ...]] = {}
        self.omit: set[int] = set()
        self._capture_slots(p)
        depth = max((s.before.top + int(s.before.open) for s in self.steps if s), default=0)
        self.size = max(depth, p.params + int(bool(p.flags)), 1)
        if self.size > 255:
            raise ReconstructionError(f"Lua {version} stack exceeds the 255-slot analysis frame")
        output = Prototype(
            p.source,
            p.line_defined,
            p.last_line,
            p.params,
            7 if p.flags else 0,
            self.size,
            upvalues=p.upvalues,
            stack_version=version,
            loop_layout=(0, 1, 2, 0) if version == "4.0" else None,
        )
        if version >= "3.1":
            active = {s.op.a for s in self.steps if s and s.op.name == "CLOSURE"}
            output.unreachable_children = {
                row.child: pc
                for pc, row in enumerate(p.rows)
                if row.child is not None and row.child not in active
            }
        super().__init__(p, output, ORD, f"Lua {version}")

    def _capture_slots(self, p: StackPrototype) -> None:
        """Bind each immediate local copy directly to its source slot."""
        targets = {r.target for r in p.rows if r.target is not None}
        for pc, s in enumerate(self.steps):
            if not s or s.op.name != "CLOSURE" or not s.op.b:
                continue
            start = pc - s.op.b
            base = s.before.top - s.op.b
            if start < 0 or any(j in targets for j in range(start + 1, pc + 1)):
                continue
            copies = tuple(
                k.op.a for k in self.steps[start:pc] if k and k.op.name == "LOCAL" and k.op.a < base
            )
            if len(copies) == s.op.b:
                self.local_captures[pc] = copies
                self.omit.update(range(start, pc))

    def _loops(self, p: StackPrototype) -> dict[int, int]:
        """Pair physical loop words even if the exit was jump-threaded."""

        targets: dict[int, int | None] = {}

        def through(pc: int | None) -> int | None:
            seen = set()
            while pc is not None and 0 <= pc < len(p.rows) and p.rows[pc].name == "JMP":
                if pc in targets:
                    pc = targets[pc]
                    break
                if pc in seen:
                    pc = None
                    break
                seen.add(pc)
                pc = p.rows[pc].target
            for at in seen:
                targets[at] = pc
            return pc

        def restore(pc: int | None, frame: Frame | None) -> None:
            # Restoring only the latch loses a following jump over an
            # else arm or back to an outer loop. Follow plain jumps only.
            while (
                pc is not None
                and frame is not None
                and self.steps[pc] is None
                and p.rows[pc].name == "JMP"
            ):
                self.steps[pc] = stack_step(operation(self.version, p.rows[pc]), frame)
                pc = p.rows[pc].target

        pending: list[int] = []
        pairs: dict[int, int] = {}
        for pc, row in enumerate(p.rows):
            if row.name in ("FORPREP", "LFORPREP"):
                pending.append(pc)
            elif row.name in ("FORLOOP", "LFORLOOP") and pending:
                start = pending.pop()
                head = p.rows[start]
                frame = self.steps[start]
                if frame is None:
                    continue
                finish = through(pc + 1)
                body = through(start + 1)
                if (
                    head.name.replace("PREP", "LOOP") != row.name
                    or (
                        head.target != pc + 1 and (finish is None or through(head.target) != finish)
                    )
                    or (row.target != start + 1 and (body is None or through(row.target) != body))
                ):
                    continue
                pairs[start] = pc
                pairs[pc] = start + 1
                # An unconditional return or break leaves the physical
                # latch unreachable. Its layout still delimits the body,
                # so supply the preparation's successful entry state in
                # the analysis copy only.
                if self.steps[pc] is None and frame.after is not None:
                    self.steps[pc] = stack_step(operation(self.version, row), frame.after)
                if head.target != pc + 1:
                    restore(pc + 1, frame.taken)

        # An inner while's false edge may go straight to an outer
        # header. Prefer the identical local exit beyond the inner latch.
        # Index by destination to avoid rescanning unrelated instructions.
        by_end: dict[int, list[int]] = defaultdict(list)
        jumps: dict[int, list[int]] = defaultdict(list)
        for pc, r in enumerate(p.rows):
            if r.name.startswith("JMP"):
                end = through(r.target)
                if end is not None:
                    (jumps if r.name == "JMP" else by_end)[end].append(pc)
        budget = max(100000, 32 * len(p.rows))
        # Rebuild from innermost to outermost, so an initially dead
        # latch can become an enclosing loop's regular back edge.
        for latch in range(1, len(p.rows) - 1):
            jump = p.rows[latch]
            if (
                jump.name != "JMP"
                or jump.target is None
                or jump.target >= latch
                or p.rows[latch + 1].name != "JMP"
            ):
                continue
            end = through(latch + 1)
            if end is None:
                continue
            entry = through(latch)
            if self.steps[latch] is None and entry is not None and entry != end:
                others = jumps.get(entry, [])
                pos = bisect_left(others, latch)
                while pos and others[pos - 1] > jump.target:
                    pos -= 1
                    budget -= 1
                    if budget < 0:
                        raise ReconstructionError("stack loop analysis limit exceeded")
                    prev = others[pos]
                    previous = self.steps[prev]
                    if previous and previous.taken:
                        restore(latch, previous.taken)
                        self.redirect[prev] = latch
                        break
            guards = by_end.get(end, [])
            lo, hi = bisect_left(guards, jump.target), bisect_left(guards, latch)
            budget -= hi - lo
            if budget < 0:
                raise ReconstructionError("stack loop analysis limit exceeded")
            for test in guards[lo:hi]:
                original = p.rows[test].target
                if original is not None and test < original <= latch:
                    # An internal jump can be the entry to an else arm.
                    continue
                edge = self.steps[test]
                if edge and edge.taken:
                    restore(latch + 1, edge.taken)
                    self.redirect[test] = latch + 1
        return pairs

    def comparison(self, name: str, t: int, branch: bool, target: int | None) -> None:
        if not branch:
            # Preserve operand order. Lua 3 has separate gt, ge, lt, le
            # tag methods whose results are not necessarily numeric.
            self.emit("VALUE" + name, t - 2, t - 2, t - 1)
            return
        x, y = t - 2, t - 1
        if name in ("GT", "GE"):
            x, y = y, x
        op = "EQ" if name in ("NE", "EQ") else "LT" if name in ("LT", "GT") else "LE"
        self.emit(op, int(name != "NE"), x, y)
        self.jump("JMP", target)

    def lower(self, row: Row, s: Step) -> None:
        if self.pc in self.redirect:
            row = replace(row, target=self.redirect[self.pc])
        n, a, b = s.op.name, s.op.a, s.op.b
        t = s.before.top
        if n in ("NOP", "POP"):
            return
        if n == "ADJUST":
            if a > t:
                self.emit("LOADNIL", t, a - 1)
        elif n == "END":
            self.emit("RETURN", 0, 1)
        elif n == "RETURN":
            if (
                row.name == "RETCODE0"
                and self.original.line_defined == 0
                and self.pc + 1 == len(self.steps)
            ):
                # The early compiler terminates the main program with
                # RETCODE0 even if it left local values in the frame.
                self.emit("RETURN", 0, 1)
            else:
                self.emit("RETURN", a, 0 if s.before.open else t - a + 1)
        elif n in ("TAIL", "CALL"):
            # A tail call can also have fixed values below the call base.
            args = 0 if s.before.open else t - a
            self.emit("CALL", a, args, 0 if n == "TAIL" or b == 255 else b + 1)
            if n == "TAIL":
                self.emit("RETURN", b, 0)
        elif n == "NUMBER":
            self.emit("LOADK", t, bx=self.const(float(a)))
        elif n == "NIL":
            if a:
                self.emit("LOADNIL", t, t + a - 1)
        elif n == "CONSTANT":
            val = (
                row.args[0]
                if row.name == "PUSHFLOAT"
                else self.original.constants[row.constants[0]]
            )
            if row.name == "PUSHNEGNUM":
                if not isinstance(val, (int, float)):
                    self.fail("expected numeric constant")
                val = -val
            self.emit("LOADK", t, bx=self.const(val))
        elif n == "CLOSURE":
            dst = t - b
            self.emit("CLOSURE", dst, bx=a)
            for reg in self.local_captures.get(self.pc, tuple(range(dst, t))):
                self.emit("MOVE", 0, reg)
        elif n in ("GLOBAL", "SETGLOBAL"):
            key = self.const(self.original.constants[row.constants[0]])
            if n == "GLOBAL":
                self.emit("GETGLOBAL", t, bx=key)
            else:
                self.emit("SETGLOBAL", t - 1, bx=key)
        elif n == "UPVALUE":
            self.emit("GETUPVAL", t, a)
        elif n == "LOCAL":
            self.emit("MOVE", t, a)
        elif n == "SETLOCAL":
            self.emit("MOVE", a, t - 1)
        elif n == "GETTABLE":
            self.emit("GETTABLE", t - 2, t - 2, t - 1)
        elif n == "GETINDEXED":
            self.emit("GETTABLE", t - 1, t - 1, a)
        elif n in ("GETDOTTED", "PUSHSELF"):
            key = self.rk(self.original.constants[row.constants[0]])
            self.emit("SELF" if n == "PUSHSELF" else "GETTABLE", t - 1, t - 1, key)
        elif n == "TABLE":
            self.emit("NEWTABLE", t)
        elif n == "STORE":
            self.emit("SETTABLE", t - a, t - a + 1, t - 1)
        elif n == "LIST":
            self.p.list_offsets[len(self.p.code)] = a
            self.emit("SETLIST", t - 1 - b, b, 1)
        elif n in ("MAP", "RECORD"):
            size = a if n == "RECORD" else 2 * a
            keys = tuple(self.const(self.original.constants[k]) for k in reversed(row.constants))
            self.p.map_keys[len(self.p.code)] = keys
            self.emit("SETLIST", t - 1 - size, size, 1)
        elif n in ("ADD", "SUB", "MULT", "DIV", "POW"):
            self.emit("MUL" if n == "MULT" else n, t - 2, t - 2, t - 1)
        elif n == "ADDI":
            self.emit("ADD", t - 1, t - 1, self.rk(float(a)))
        elif n in ("MINUS", "NOT"):
            self.emit("UNM" if n == "MINUS" else n, t - 1, t - 1)
        elif n in ("CONC", "CONCAT"):
            start = t - 2 if n == "CONC" else t - a
            self.emit("CONCAT", start, start, t - 1)
        elif n in CMP:
            self.comparison(n, t, bool(a), row.target)
        elif n == "JMP":
            self.jump("JMP", row.target)
        elif n in ("TEST", "PEEK"):
            self.emit("TEST", t - 1, 0, a)
            self.jump("JMP", row.target)
        elif n == "PUSHNILJMP":
            self.emit("LOADNIL", t, t)
            self.jump("JMP", row.target)
        elif n in ("FORPREP", "LFORPREP"):
            latch = self.loops.get(self.pc)
            if latch is None:
                self.fail("missing stack loop latch")
            if n == "FORPREP":
                self.jump("FORPREP", latch, t - 3)
            else:
                self.jump("JMP", latch)
        elif n == "FORLOOP":
            self.jump("FORLOOP", self.loops.get(self.pc, row.target), t - 3)
        elif n == "LFORLOOP":
            self.emit("TFORLOOP", t - 3, 0, 2)
            self.jump("JMP", self.loops.get(self.pc, row.target))
        else:
            self.fail(f"unhandled {row.name}")

    def run(self) -> Prototype:
        for child in self.original.children:
            if not isinstance(child, StackPrototype):
                self.fail("invalid stack child")
            self.p.children.append(Lowerer(child, self.version).run())
        for pc, (row, step) in enumerate(zip(self.original.rows, self.steps, strict=True)):
            self.pc = pc
            self.temp = self.size
            self.pcmap.append(len(self.p.code))
            self.line = self.original.lines[pc] if self.original.lines else 0
            if step and pc not in self.omit:
                self.lower(row, step)
        if not self.p.code:
            self.fail("no executable instructions")
        return self.finish()


def lower(chunk: Chunk) -> Chunk:
    if not isinstance(chunk.main, StackPrototype):
        raise ReconstructionError("expected stack bytecode")
    output = Lowerer(chunk.main, chunk.version).run()
    header = replace(chunk.header, version="5.1", variant="historic-ir")
    return Chunk(header, output, chunk.offset, chunk.length)
