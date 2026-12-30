"""Translate LuaJIT dumps to the 5.1 register semantics used by LuaVibes's IR.

The intermediate words are never written as a runnable chunk. Preserve the
native dump for disassembly and use a separate PC map for lifted statements.
"""

from __future__ import annotations

import math
import struct
from dataclasses import replace

from ..chunk.prototype import Chunk, Constant, IteratorInput, Prototype, TableHint
from ..errors import ReconstructionError
from ..ir.lowering import RegisterBuilder
from ..opcodes.tables import TABLES
from .opcodes import PRIMITIVES, Op, check, decode, tnew_sizes
from .reader import BITOPS, FR2, CData, Child, JitPrototype, Table

# These ordinals exist only in the internal lowered IR. Raw 5.1 retains
# its stock table and still reports unknown ordinals in this range.
_BITS = {
    "BNOT": "BNOT",
    "BAND": "BAND",
    "BOR": "BOR",
    "BXOR": "BXOR",
    "BSHL": "SHL",
    "BSHR": "SHR",
    "BSAR": "SAR",
}
_51 = TABLES["5.1"]
IR_TABLE = replace(
    _51,
    entries={
        **_51.entries,
        **{len(_51.entries) + i: (name, "ABC") for i, name in enumerate(_BITS.values())},
    },
)
ORD = {name: n for n, (name, _) in IR_TABLE.entries.items()}
CMP = {"ISLT": ("LT", 1), "ISGE": ("LT", 0), "ISLE": ("LE", 1), "ISGT": ("LE", 0)}


class Lowerer(RegisterBuilder[JitPrototype]):
    def __init__(self, chunk: Chunk, p: JitPrototype):
        self.chunk = chunk
        output = Prototype(
            p.source,
            p.line_defined,
            p.last_line,
            p.params,
            p.flags & 2,
            p.stack,
            upvalues=p.upvalues,
            call_gap=int(bool(chunk.header.dump_flags & FR2)),
        )
        super().__init__(p, output, ORD, "LuaJIT")

    def value(self, i: Op) -> Constant:
        k = i.modes[2]
        if k == "str":
            item = self.original.objects[i.arg]
            if isinstance(item, bytes):
                return item
        if k == "pri":
            return PRIMITIVES[i.arg]
        if k == "num":
            return self.original.constants[i.arg]
        if k == "lit":
            return i.arg
        raise ReconstructionError(f"{i.name} has no scalar operand")

    def cdata(self, c: CData) -> str:
        value = c.bits[0] | (c.bits[1] << 32)
        if c.kind == "uint64":
            return f"{value}ULL"
        if c.kind == "int64":
            return f"{value - (1 << 64) if value >> 63 else value}LL"
        imag = struct.unpack("<d", struct.pack("<II", *c.bits[2:]))[0]
        if value or math.isnan(imag):
            self.fail("non-literal complex FFI constant")
        if math.isinf(imag):
            return "-1e400i" if imag < 0 else "1e400i"
        return f"{imag!r}i"

    def _iterator_input(self, gate: Op) -> None:
        """Retain the native distinction between ISNEXT/ITERN and JMP/ITERC."""
        target = gate.target
        if target is None or not gate.pc < target < len(self.code):
            return
        step = self.code[target]
        specialized = gate.name == "ISNEXT"
        if (
            step.name != ("ITERN" if specialized else "ITERC")
            or step.a != gate.a
            or step.a < 3
            or step.b not in (2, 3)
            or not gate.pc
        ):
            return
        # The parser examines the first instruction of the generator
        # expression. It may load a function before its arguments, or
        # supply a generator followed by the state and initial key.
        base = step.a - 3
        stop = gate.pc
        tail = self.code[stop - 1]
        called = tail.name in ("CALL", "CALLM") and tail.a == base and tail.b == 4
        if called:
            stop -= 1
        for at in range(stop - 1, max(-1, stop - 65), -1):
            op = self.code[at]
            if op.a == base and op.name in ("MOV", "UGET"):
                local = op.name == "MOV"
                if not local or op.d < base:
                    self.p.jit_iterator_inputs.append(
                        IteratorInput(self.pcmap[at], local, op.d, specialized, called)
                    )
                return
            if (
                (op.a <= base and op.modes[0] in ("dst", "base", "rbase"))
                or (op.target is not None and not at < op.target <= gate.pc)
                or op.name in ("CLOSE", "UCLO", "FNEW", "TSETV", "GSET")
            ):
                return

    def lower(self, i: Op) -> None:
        n, a, b, c, d = i.name, i.a, i.b, i.c, i.d
        if n in _BITS and self.chunk.header.dump_flags & BITOPS:
            if n == "BNOT":
                self.emit("BNOT", a, d)
            else:
                self.emit(_BITS[n], a, b, c)
        elif n in ("MOV", "NOT", "UNM", "LEN"):
            self.emit("MOVE" if n == "MOV" else n, a, d)
        elif n == "KNIL":
            self.emit("LOADNIL", a, d)
        elif n == "KSHORT":
            self.emit("LOADK", a, bx=self.const(d - 65536 if d >= 32768 else d))
        elif n in ("KPRI", "KSTR", "KNUM"):
            self.emit("LOADK", a, bx=self.const(self.value(i)))
        elif n == "KCDATA":
            item = self.original.objects[d]
            if not isinstance(item, CData):
                raise ReconstructionError("bad FFI operand")
            idx = len(self.p.constants)
            self.p.extended_literals[idx] = self.cdata(item)
            self.p.constants.append(None)
            self.emit("LOADK", a, bx=idx)
        elif n in ("TNEW", "TDUP"):
            if n == "TDUP":
                obj = self.original.objects[d]
                if not isinstance(obj, Table):
                    raise ReconstructionError("bad template operand")
                self.p.templates[len(self.p.code)] = list(obj.entries())
                # The template's pool slot is allocated while parsing the
                # first constant field. Its predecessor can be introduced
                # later in the native instruction stream, e.g. by f in
                # {f(), tag=2, ...}. Preserve that ordering clue.
                self.p.jit_tables[len(self.p.code)] = TableHint(
                    len(obj.array),
                    self.first_object.get(d - 1, -1),
                    self.first_object.get(d + 1, -1),
                    dump_nil_keys=self.chunk.version == "LuaJIT 2.0",
                )
            else:
                # A mixed allocation may reserve the array just for
                # key zero. Preserve both fields of the allocation.
                capacity, bits = tnew_sizes(d)
                self.p.jit_tables[len(self.p.code)] = TableHint(capacity, hash_bits=bits)
            self.emit("NEWTABLE", a)
        elif n == "TSETM":
            val = self.value(i)
            if not isinstance(val, (float, int)) or not 2**52 < val < 2**53:
                self.fail("invalid TSETM base")
                return
            self.p.list_offsets[len(self.p.code)] = int(val) - 2**52 - 1
            self.emit("SETLIST", a - 1, 0, 1)
        elif n.startswith(("TGET", "TSET")) and n[-1] != "R":
            key = c if n[-1] == "V" else self.rk(self.value(i))
            if n.startswith("TGET"):
                self.emit("GETTABLE", a, b, key)
            else:
                self.emit("SETTABLE", b, key, a)
        elif n in ("GGET", "GSET"):
            self.emit("GETGLOBAL" if n == "GGET" else "SETGLOBAL", a, bx=self.const(self.value(i)))
        elif n == "UGET":
            self.emit("GETUPVAL", a, d)
        elif n.startswith("USET"):
            if n != "USETV":
                d = self.slot()
                self.emit("LOADK", d, bx=self.const(self.value(i)))
            self.emit("SETUPVAL", d, a)
        elif n == "FNEW":
            child = self.original.objects[d]
            if not isinstance(child, Child):
                raise ReconstructionError("bad closure operand")
            self.emit("CLOSURE", a, bx=child.index)
            for uv in self.p.children[child.index].upvalues:
                self.emit("MOVE" if uv.instack else "GETUPVAL", 0, uv.index or 0)
        elif n == "UCLO":
            # A return or tail call closes the frame itself. Keeping a
            # separate CLOSE here can split an open result list from RETM.
            terminal = i.target is not None and self.code[i.target].name in (
                "RET",
                "RET0",
                "RET1",
                "RETM",
                "CALLT",
                "CALLMT",
            )
            if not terminal:
                self.emit("CLOSE", a)
            elif i.target == i.pc + 1:
                self.p.terminal_closes.add(i.target)
            if i.target != i.pc + 1:
                self.jump("JMP", i.target)
        elif n in ("CALL", "CALLM", "CALLMT", "CALLT"):
            self.emit(
                "TAILCALL" if n.endswith("T") else "CALL",
                a,
                0 if "M" in n else i.arg,
                0 if n.endswith("T") else b,
            )
        elif n == "VARG":
            self.emit("VARARG", a, b)
        elif n in ("RET", "RET0", "RET1", "RETM"):
            self.emit("RETURN", a, {"RET0": 1, "RET1": 2, "RETM": 0}.get(n, d))
        elif n in ("LOOP", "ILOOP"):
            # Preserve the region for source navigation without adding a CFG edge.
            if i.target is not None:
                self.p.loop_hints.setdefault(len(self.p.code), []).append((i.pc, i.target))
            return
        elif n in ("JMP", "ISNEXT", "ITERL", "IITERL"):
            if n == "JMP":
                self.p.jit_jump_bases[i.pc] = a
            if n in ("ISNEXT", "JMP"):
                self._iterator_input(i)
            self.jump("JMP", i.target)
        elif n in ("ITERC", "ITERN"):
            self.emit("TFORLOOP", a - 3, 0, b - 1)
        elif n in ("FORI", "JFORI"):
            self.jump("FORPREP", i.target - 1 if i.target is not None else None, a)
        elif n in ("FORL", "IFORL"):
            self.jump("FORLOOP", i.target, a)
        elif n in ("IST", "ISF"):
            self.emit("TEST", d, 0, int(n == "IST"))
        elif n in ("ISTC", "ISFC"):
            self.emit("TESTSET", a, d, int(n == "ISTC"))
        elif n in CMP:
            op, positive = CMP[n]
            self.emit(op, positive, a, d)
        elif n.startswith(("ISEQ", "ISNE")):
            right = d if n[-1] == "V" else self.rk(self.value(i))
            self.emit("EQ", int(n.startswith("ISEQ")), a, right)
        elif n in ("CAT", "POW"):
            self.emit("CONCAT" if n == "CAT" else n, a, b, c)
        elif n.endswith(("VN", "NV", "VV")):
            val = c if n.endswith("VV") else self.rk(self.value(i))
            left, right = (val, b) if n.endswith("NV") else (b, val)
            self.emit(n[:3], a, left, right)
        else:
            self.fail(f"unsupported instruction {n}")

    def run(self) -> Prototype:
        p = self.p
        for child in self.original.children:
            if not isinstance(child, JitPrototype):
                raise ReconstructionError("invalid child prototype")
            p.children.append(Lowerer(self.chunk, child).run())
        self.code = list(decode(self.original, self.chunk.version))
        p.jit_gc_slots = {
            op.pc: op.arg for op in self.code if op.modes[2] in ("str", "tab", "func", "cdata")
        }
        self.first_object = {slot: pc for pc, slot in reversed(p.jit_gc_slots.items())}
        # LuaJIT can discover captures after compiling an early return.
        # Its writer replaces that return with UCLO and appends a copy at
        # the end. Reconnect this copy to its producer, including open calls.
        terminal = {"RET", "RET0", "RET1", "RETM", "CALLT", "CALLMT"}
        first_child = next((i.pc for i in self.code if i.name == "FNEW"), len(self.code))
        branches = {i.target for i in self.code if i.name != "UCLO"}
        fixups = {}
        for ins in self.code[:first_child]:
            target = ins.target
            if (
                ins.name == "UCLO"
                and ins.a == 0
                and target is not None
                and first_child < target < len(self.code)
                and target not in branches
                and self.code[target].name in terminal
                and self.code[target - 1].name in terminal
            ):
                fixups[ins.pc] = target
        p.native_copies = fixups.copy()
        copies = set(fixups.values())
        for i in self.code:
            self.pc = i.pc
            check(self.original, i)
            self.temp = self.original.stack
            self.pcmap.append(len(p.code))
            self.line = self.original.lines[i.pc] if self.original.lines else 0
            if i.pc in fixups:
                self.lower(replace(self.code[fixups[i.pc]], pc=i.pc))
            elif i.pc not in copies:
                self.lower(i)
        return self.finish()


def lower(chunk: Chunk) -> Chunk:
    if not isinstance(chunk.main, JitPrototype):
        raise ReconstructionError("expected a LuaJIT chunk")
    proto = Lowerer(chunk, chunk.main).run()
    return Chunk(
        replace(chunk.header, version="5.1", variant="normalized"),
        proto,
        chunk.offset,
        chunk.length,
    )
