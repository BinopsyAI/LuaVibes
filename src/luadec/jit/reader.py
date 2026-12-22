"""LuaJIT's length-delimited, bottom-up prototype format."""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass, field

from ..binary.reader import Reader
from ..chunk.header import Header
from ..chunk.prototype import Chunk, Constant, Limits, Local, Prototype, Upvalue
from . import MAGIC

BE, STRIP, FFI, FR2, BITOPS = 1, 2, 4, 8, 16
_INTERNAL = (
    b"",
    b"(for index)",
    b"(for limit)",
    b"(for step)",
    b"(for generator)",
    b"(for state)",
    b"(for control)",
)


@dataclass(frozen=True, slots=True)
class Table:
    array: tuple[Constant, ...]
    pairs: tuple[tuple[Constant, Constant], ...]

    def entries(self) -> Iterator[tuple[Constant, Constant]]:
        """Omit array padding but retain explicit nil-valued hash keys."""
        for index, item in enumerate(self.array):
            if item is not None:
                yield index, item
        yield from self.pairs


@dataclass(frozen=True, slots=True)
class CData:
    kind: str
    bits: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Child:
    index: int


@dataclass(slots=True)
class JitPrototype(Prototype):
    objects: list[bytes | Table | CData | Child] = field(default_factory=list)
    # A prototype is stored after its children. Track nesting during iterative parsing.
    depth: int = 0


def _signed32(n: int) -> int:
    return n if n < 1 << 31 else n - (1 << 32)


def _double(lo: int, hi: int) -> float:
    return struct.unpack("<d", struct.pack("<II", lo, hi))[0]


class DumpReader:
    def __init__(self, r: Reader, limits: Limits) -> None:
        self.r = r
        self.limits = limits
        self.items = limits.items
        self.strings = limits.strings
        self.stack: list[JitPrototype] = []
        self.source: bytes | None = None

    def uleb(self, bits: int = 32) -> int:
        n = 0
        for shift in range(0, bits, 7):
            byte = self.r.byte()
            n |= (byte & 127) << shift
            if byte < 128 and n < (1 << bits):
                return n
        self.r.fail("oversized LuaJIT ULEB128")

    def count(self, n: int) -> int:
        self.items -= n
        if self.items < 0:
            self.r.fail("LuaJIT object count exceeds limit")
        self.r.require(n)
        return n

    def string(self, n: int) -> bytes:
        self.strings -= n
        if self.strings < 0:
            self.r.fail("LuaJIT string limit exceeded")
        return self.r.take(n)

    def terminated(self) -> bytes:
        end = self.r.data.find(b"\0", self.r.pos, self.r.end)
        if end < 0:
            self.r.fail("unterminated LuaJIT debug name")
        value = self.string(end - self.r.pos)
        self.r.byte()
        return value

    def table_constant(self) -> Constant:
        tag = self.uleb()
        if tag < 3:
            return (None, False, True)[tag]
        if tag == 3:
            return _signed32(self.uleb())
        if tag == 4:
            return _double(self.uleb(), self.uleb())
        return self.string(tag - 5)

    def table(self) -> Table:
        arrays, hashes = self.uleb(), self.uleb()
        self.count(arrays + hashes * 2)
        values = tuple(self.table_constant() for _ in range(arrays))
        pairs = []
        for _ in range(hashes):
            key = self.table_constant()
            if key is None:
                self.r.fail("nil table key")
            pairs.append((key, self.table_constant()))
        return Table(values, tuple(pairs))

    def objects(self, p: JitPrototype, count: int) -> None:
        # GC constants are dumped in reverse index order. Translate a child
        # marker immediately, before reversing, to preserve the stack order.
        for _ in range(count):
            kind = self.uleb()
            if kind == 0:
                if not self.stack:
                    self.r.fail("LuaJIT child stack underflow")
                child = self.stack.pop()
                p.depth = max(p.depth, child.depth + 1)
                if p.depth > self.limits.depth:
                    self.r.fail("LuaJIT recursion limit exceeded")
                for u in child.upvalues:
                    if u.index is not None and u.index >= (
                        p.stack if u.instack else len(p.upvalues)
                    ):
                        self.r.fail("invalid child upvalue reference")
                p.objects.append(Child(len(p.children)))
                p.children.append(child)
            elif kind == 1:
                p.objects.append(self.table())
            elif kind in (2, 3, 4):
                words = tuple(self.uleb() for _ in range(4 if kind == 4 else 2))
                p.objects.append(CData(("int64", "uint64", "complex")[kind - 2], words))
            else:
                p.objects.append(self.string(kind - 5))
        p.objects.reverse()
        p.children.reverse()
        for index, item in enumerate(p.objects):
            if isinstance(item, Child):
                p.objects[index] = Child(len(p.children) - 1 - item.index)

    def debug(self, p: JitPrototype, span: int) -> None:
        width = 1 if span < 256 else 2 if span < 65536 else 4
        self.count(len(p.code))
        p.lines = [p.line_defined + self.r.uint(width) for _ in p.code]
        for uv in p.upvalues:
            uv.name = self.terminated()
        pc = 0
        while True:
            tag = self.r.byte()
            if tag == 0:
                return
            if tag < len(_INTERNAL):
                name = _INTERNAL[tag]
            else:
                self.r.pos -= 1
                name = self.terminated()
            self.count(1)
            pc += self.uleb()
            stop = pc + self.uleb()
            # The VM inserts an unrecorded function header at pc zero.
            if stop > len(p.code) + 1:
                self.r.fail("invalid LuaJIT local lifetime")
            p.locals.append(Local(name, max(pc - 1, 0), max(stop - 1, 0)))

    def prototype(self, flags: int) -> JitPrototype:
        r = self.r
        pf, params, slots, nup = r.take(4)
        ngc = self.count(self.uleb())
        nums = self.count(self.uleb())
        count = self.count(self.uleb())
        if not count or not slots or params > slots:
            r.fail("invalid LuaJIT frame")
        ndebug = 0 if flags & STRIP else self.uleb()
        first, span = (self.uleb(), self.uleb()) if ndebug else (0, 0)
        p = JitPrototype(self.source, first, first + span, params, pf, slots)
        p.code_offset = r.pos
        r.require(count * 4 + nup * 2 + ndebug)
        p.code = [r.uint(4) for _ in range(count)]
        for _ in range(self.count(nup)):
            desc = r.uint(2)
            p.upvalues.append(Upvalue(bool(desc & 0x8000), desc & 0x3FFF, (desc >> 14) & 1))
        self.objects(p, ngc)
        for _ in range(nums):
            n = self.uleb(33)
            value = _double(n >> 1, self.uleb()) if n & 1 else _signed32(n >> 1)
            p.constants.append(value)
        if r.end - r.pos != ndebug:
            r.fail("LuaJIT debug length mismatch")
        if ndebug:
            self.debug(p, span)
        if r.end != r.pos:
            r.fail("unused LuaJIT prototype data")
        return p

    def read(self) -> Chunk:
        r = self.r
        r.expect(MAGIC, "LuaJIT signature")
        revision = r.byte()
        if revision not in (1, 2):
            r.fail(f"unsupported LuaJIT dump version {revision}")
        flags = self.uleb()
        if flags & ~(7 if revision == 1 else 31):
            r.fail("unknown LuaJIT dump flags")
        r.order = "big" if flags & BE else "little"
        if not flags & STRIP:
            self.source = self.string(self.uleb())
        header = Header(
            f"LuaJIT 2.{revision - 1}",
            r.order,
            None,
            None,
            4,
            4,
            8,
            False,
            None,
            r.pos - r.start,
            f"luajit-v{revision}",
            flags,
        )
        total = 0
        while size := self.uleb():
            total += 1
            if total > self.limits.prototypes:
                r.fail("too many LuaJIT prototypes")
            r.require(size)
            outer = r.end
            r.end = r.pos + size
            self.stack.append(self.prototype(flags))
            r.end = outer
        if len(self.stack) != 1:
            r.fail("LuaJIT dump must contain one root prototype")
        return Chunk(header, self.stack.pop(), r.start, r.pos - r.start)
