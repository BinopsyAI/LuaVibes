"""Translate historical stack operations to register data flow, retaining native PCs."""

from __future__ import annotations

from dataclasses import replace

from ..chunk.prototype import Chunk, Prototype
from ..errors import ReconstructionError
from ..ir.lowering import RegisterBuilder
from ..opcodes import TABLES
from .frames import CMP, Step, frames
from .model import Row, StackPrototype

IR_TABLE = TABLES["5.1"]
ORD = {name: k for k, (name, _) in IR_TABLE.entries.items()}


class Lowerer(RegisterBuilder[StackPrototype]):
    def __init__(self, p: StackPrototype, version: str):
        self.version = version
        self.steps = frames(p, version)
        self.targets = {r.target for r in p.rows if r.target is not None}
        self.folded: set[int] = set()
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
        super().__init__(p, output, ORD, f"Lua {version}")

    def comparison(self, name: str, t: int, branch: bool, target: int | None) -> None:
        # 2.x/3.x materialize 1 or nil. 4.0 branches on both operands
        # and uses a separate nil/one diamond when a value is required.
        x, y = t - 2, t - 1
        if name in ("GT", "GE"):
            x, y = y, x
        op = "EQ" if name in ("NE", "EQ") else "LT" if name in ("LT", "GT") else "LE"
        sense = int(name != "NE")
        # Value comparisons right before a consuming test can be expressed
        # as one branch. A short-circuiting peek must keep its actual value.
        if not branch:
            pos = self.pc + 1
            negate = 0
            while pos < len(self.steps) and pos not in self.targets:
                next_step = self.steps[pos]
                if not next_step:
                    break
                nxt = next_step.op
                if nxt.name == "NOT":
                    negate ^= 1
                elif nxt.name == "TEST" and not nxt.b:
                    self.folded.update(range(self.pc + 1, pos + 1))
                    self.emit(op, sense ^ negate ^ (1 - nxt.a), x, y)
                    self.jump("JMP", self.original.rows[pos].target)
                    self.p.native_copies[self.pc] = pos
                    return
                elif nxt.name != "NOP":
                    break
                pos += 1
        self.emit(op, sense, x, y)
        if branch:
            self.jump("JMP", target)
        else:
            self.emit("JMP", bx=131072)
            self.emit("LOADBOOL", t - 2, 0, 1)
            self.emit("LOADBOOL", t - 2, 1)

    def lower(self, row: Row, s: Step) -> None:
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
            self.emit("LOADK", t, bx=self.const(a if self.version == "4.0" else float(a)))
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
            for reg in range(dst, t):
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
            self.emit("ADD", t - 1, t - 1, self.rk(a))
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
            if row.target is None or row.target <= self.pc + 1:
                self.fail("invalid stack loop")
            latch = row.target - 1
            if self.original.rows[latch].name != n.replace("PREP", "LOOP"):
                self.fail("missing stack loop latch")
            if n == "FORPREP":
                self.jump("FORPREP", latch, t - 3)
            else:
                self.jump("JMP", latch)
        elif n == "FORLOOP":
            self.jump("FORLOOP", row.target, t - 3)
        elif n == "LFORLOOP":
            self.emit("TFORLOOP", t - 3, 0, 2)
            self.jump("JMP", row.target)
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
            if step and pc not in self.folded:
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
