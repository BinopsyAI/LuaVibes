"""Read the three distinct families of PUC stack bytecode, without a VM."""

from __future__ import annotations

import struct

from ..binary.reader import Reader
from ..chunk.prototype import Chunk, Constant, Local, Parser
from . import opcodes as op
from .model import StackPrototype
from .numbers import decimal_value


class StackReader(Parser):
    def _reserve(self, n: int, width: int = 1) -> int:
        if n > self.items:
            self.r.fail("historical chunk item limit exceeded")
        self.r.require(n * width)
        self.items -= n
        return n

    def _enter(self, depth: int) -> None:
        if depth > self.limits.depth or self.prototypes <= 0:
            self.r.fail("historical function count or recursion limit exceeded")
        self.prototypes -= 1

    def _code(self, size: int) -> Reader:
        r = self.r
        self._reserve(size)
        if not size:
            r.fail("empty code vector")
        sub = Reader(r.data, r.pos, r.pos + size)
        sub.order = r.order
        r.pos += size
        return sub

    def _early_string(self) -> bytes:
        length = self.r.uint(2)
        if not length:
            self.r.fail("empty serialized string")
        return self.string_bytes(length - 1, terminated=True)

    def _early_function(self, parent: StackPrototype | None) -> tuple[StackPrototype, int]:
        r = self.r
        self._enter(int(parent is not None))
        r.expect(b"F", "function record")
        length = r.uint(2) << 16 | r.uint(2)
        line = r.uint(2)
        if bool(line) != (parent is not None):
            r.fail("inconsistent historical function record")
        source = self._early_string() if parent is None else parent.source
        bind = r.uint(2) if parent is not None else 0
        p = StackPrototype(source, line, 0, 0, 0, 0, code_offset=r.pos)
        code = self._code(length)
        in_prologue = parent is not None
        current = 0
        refs: dict[int, tuple[bytes, int, int]] = {}
        while code.pos < code.end:
            start = code.pos
            number = code.byte()
            if number >= len(op.EARLY) or (self.h.version == "2.4" and number >= len(op.EARLY) - 2):
                code.fail(f"invalid early opcode {number}")
            name = op.EARLY[number]
            args: list[int | float] = []
            if name in op.EARLY_BYTE:
                args = [code.byte()]
                if name == "ADJUST" and in_prologue:
                    p.params = int(args[0])
                if name == "VARARGS":
                    p.flags = 1
                    p.params = int(args[0])
            elif name in op.EARLY_WORD:
                args = [code.uint(2)]
            elif name in ("STORELIST", "CALLFUNC"):
                args = [code.byte(), code.byte()]
            elif name == "PUSHFUNCTION":
                # The pointer-sized field is a placeholder replaced at load time.
                code.take(self.h.size_t or 4)
            elif name == "PUSHFLOAT":
                args = [code.number(4)]
            elif name in op.EARLY_REFS:
                at = code.pos - code.start
                refs[at] = (op.EARLY_REFS[name], len(p.rows), code.uint(2))
            elif name == "STORERECORD":
                args = [code.byte()]
                for _ in range(int(args[0])):
                    at = code.pos - code.start
                    refs[at] = (b"S", len(p.rows), code.uint(2))
            if name.startswith(("PUSHLOCAL", "STORELOCAL")) and name[-1].isdigit():
                args = [int(name[-1])]
            row = p.append(code, start, name, number, *args)
            if name in op.RELATIVE:
                row.target = code.pos + (-1 if "UP" in name else 1) * int(args[0])
            if name == "SETLINE":
                current = int(args[0])
            else:
                # A multiline argument list can emit several leading
                # line records before ADJUST (or ADJUST0).
                in_prologue = False
            p.lines.append(current)
        if p.rows[-1].name not in ("RETCODE", "RETCODE0"):
            r.fail("missing return in early function")
        # Each name has one record. Its word points to the last use and each
        # use stores a link to the preceding one. File padding is not a record.
        uses: dict[int, list[tuple[int, int]]] = {}
        while refs:
            kind = r.take(1)
            at = r.uint(2)
            if at not in refs or kind not in (b"V", b"S"):
                r.fail("missing relocation record")
            k = len(p.constants)
            p.constants.append(self._early_string())
            p.pools.append("global" if kind == b"V" else "string")
            while at:
                if at not in refs:
                    r.fail("invalid relocation chain")
                expected, pc, link = refs.pop(at)
                if expected != kind or link >= at:
                    r.fail("invalid relocation link")
                uses.setdefault(pc, []).append((at, k))
                at = link
        for pc, sites in uses.items():
            row = p.rows[pc]
            row.constants = tuple(k for _, k in sorted(sites))
            row.operands = " ".join([row.operands, *(f"K{k}" for k in row.constants)]).strip()
        return p, bind

    def _early(self) -> StackPrototype:
        p, _ = self._early_function(None)
        pending = {
            row.offset - p.code_offset + 1: row for row in p.rows if row.name == "PUSHFUNCTION"
        }
        while pending:
            child, at = self._early_function(p)
            if at not in pending or any(row.name == "PUSHFUNCTION" for row in child.rows):
                self.r.fail("invalid function relocation")
            row = pending.pop(at)
            row.child = len(p.children)
            row.operands = f"P{row.child}"
            child.finish(self.r, variable=True)
            p.children.append(child)
        p.finish(self.r, variable=True)
        return p

    @staticmethod
    def _code3(p: StackPrototype, code: Reader, v31: bool) -> None:
        table = op.V31 if v31 else op.V32
        flag = 64 if v31 else 128
        p.stack = code.byte()
        p.append(code, code.start, "STACK", None, p.stack)
        params = code.byte()
        p.flags = int(params >= flag)
        p.params = params - flag if p.flags else params
        p.append(code, code.start + 1, "VARARGS" if p.flags else "ARGS", None, p.params)
        p.lines = [0, 0]
        current = extension = 0
        while code.pos < code.end:
            start = code.pos
            number = code.byte()
            if number == 255:
                name = "NOP"
            elif number < len(table):
                name = table[number]
            else:
                code.fail(f"unknown Lua 3 opcode {number}")
            args: list[int] = []
            implicit = None
            base = name.removesuffix("W")
            if name not in op.NO_ARGS:
                if name[-1].isdigit() and name not in ("SETLIST0", "CALLFUNC0", "CALLFUNC1"):
                    implicit = int(name[-1])
                    base = name[:-1]
                else:
                    args.append(extension + code.uint(2 if name.endswith("W") else 1))
                    if base in op.TWO_ARGS:
                        args.append(code.byte())
            if extension and not args:
                code.fail("orphan LONGARG")
            extension = 0
            row = p.append(code, start, name, number, *args)
            row.semantic = base
            row.implicit = implicit
            arg = implicit if implicit is not None else args[0] if args else 0
            if base == "CLOSURE":
                row.captures = args[1]
            if base == "PUSHUPVALUE":
                row.upvalue = arg
            if base in op.POOL3:
                row.constants = (arg,)
            elif base in op.RELATIVE:
                row.target = code.pos + (-arg if "UP" in base else arg)
            elif base == "SETLINE":
                current = arg
            elif base == "LONGARG":
                extension = arg << 16
                if extension >= 1 << 32:
                    code.fail("oversized LONGARG")
            p.lines.append(current)
            if name == "ENDCODE" and code.pos != code.end:
                code.fail("unexpected data after ENDCODE")
        if p.rows[-1].name != "ENDCODE":
            code.fail("missing ENDCODE")

    def _number3(self) -> int | float:
        r = self.r
        n = self.h.number_size
        if not n:
            raw = r.take(r.byte())
            try:
                return decimal_value(raw.decode("ascii"), "3.2")
            except ValueError:
                r.fail("invalid decimal constant")
        raw = r.take(n)
        little = self.h.variant.endswith("little")
        if self.h.integral:
            return int.from_bytes(raw, "little" if little else "big", signed=True)
        fmt = ("<" if little else ">") + ("f" if n == 4 else "d")
        return struct.unpack(fmt, raw)[0]

    def _function3(self, depth: int = 0) -> StackPrototype:
        self._enter(depth)
        r = self.r
        width = self.h.int_size or 4

        def string() -> bytes | None:
            size = r.uint(width)
            return self.string_bytes(size - 1, terminated=True) if size else None

        line = r.uint(width)
        src = string()
        code = self._code(r.uint(4))
        p = StackPrototype(src, line, 0, 0, 0, 0, code_offset=code.start)
        self._code3(p, code, width == 2)
        for _ in range(self._reserve(r.uint(width), 2 * width)):
            p.local_events.append((r.uint(width), string()))
        for j in range(self._reserve(r.uint(width))):
            tag = r.byte()
            value: Constant = None
            if tag == 1:
                value = self._number3()
            elif tag == 2:
                value = string()
                if value is None:
                    r.fail("missing string constant")
            elif tag == 4:
                p.constant_children[j] = len(p.children)
                p.children.append(self._function3(depth + 1))
            elif tag != 6:
                r.fail(f"unknown Lua 3 constant {tag}")
            p.constants.append(value)
        p.finish(r, variable=True)
        return p

    def _lines4(self, n: int, entries: list[int]) -> list[int]:
        if not entries:
            return []
        # Nonnegative entries mark PCs. Negative entries add skipped source lines.
        line = skipped = 0
        result: list[int] = []
        for pc in entries:
            if pc < 0:
                skipped -= pc
            elif pc >= n:
                break
            else:
                if pc < len(result):
                    self.r.fail("out of order 4.0 source positions")
                result.extend([line] * (pc - len(result)))
                line += 1 + skipped
                skipped = 0
        result.extend([line] * (n - len(result)))
        return result

    def _function4(self, depth: int = 0) -> StackPrototype:
        self._enter(depth)
        r = self.r
        source = self.string()
        line = self.integer()
        p = StackPrototype(source, line, 0, self.integer(), int(r.flag()), self.integer())
        for _ in range(self.count("local", 3)):
            p.locals.append(Local(self.required_string(), self.integer(), self.integer()))
        positions = [r.uint(self.h.int_size or 4, signed=True) for _ in range(self.count("line"))]
        p.constants = [self.required_string() for _ in range(self.count("string"))]
        nstrings = len(p.constants)
        width = self.h.number_size
        for _ in range(self.count("number", width)):
            p.constants.append(r.uint(width, signed=True) if self.h.integral else r.number(width))
        p.pools = ["string"] * nstrings + ["number"] * (len(p.constants) - nstrings)
        p.children = [self._function4(depth + 1) for _ in range(self.count("function", 8))]
        n = self.count("code", self.h.instruction_size)
        if not n or any(not 0 <= x.start <= x.end <= n for x in p.locals):
            r.fail("invalid Lua 4.0 code or local table")
        p.lines = self._lines4(n, positions)
        p.code_offset = r.pos
        for pc in range(n):
            start = r.pos
            word = r.uint(self.h.instruction_size)
            opcode = word & 63
            if opcode >= len(op.V40) or word >> 32:
                r.fail("unknown Lua 4.0 instruction")
            name = op.V40[opcode]
            u = word >> 6
            a, b = u >> 9, u & 511
            signed = u - 0x1FFFFFF
            branch = name.startswith("JMP") or name.endswith(("FORLOOP", "FORPREP"))
            args: tuple[int, ...]
            if name in op.NONE4:
                args = ()
            elif name in op.AB4:
                args = (a, b)
            elif branch or name in ("ADDI", "PUSHINT"):
                args = (signed,)
            else:
                args = (u,)
            row = p.append(r, start, name, opcode, *args)
            if name in op.STR4:
                if u >= nstrings:
                    r.fail("invalid 4.0 string reference")
                row.constants = (u,)
            elif name in op.NUM4:
                row.constants = (nstrings + u,)
            elif name == "PUSHUPVALUE":
                row.upvalue = u
            elif name == "CLOSURE":
                row.child = a
                row.captures = b
            elif branch:
                row.target = pc + 1 + signed
            elif name == "PUSHNILJMP":
                row.target = pc + 2
        if p.rows[-1].name != "END":
            r.fail("missing Lua 4.0 END")
        p.finish(r, variable=False)
        return p

    def read(self) -> Chunk:
        if self.h.version == "4.0":
            main = self._function4()
        elif self.h.version in ("3.1", "3.2"):
            main = self._function3()
        else:
            main = self._early()
        return Chunk(self.h, main, self.r.start, self.r.pos - self.r.start)
