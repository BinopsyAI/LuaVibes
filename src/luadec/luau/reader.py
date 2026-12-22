"""Read standalone Luau bytecode without guessing from unsigned raw inputs."""

from __future__ import annotations

import math

from ..binary.reader import Reader
from ..chunk.header import Header
from ..chunk.prototype import Constant, Limits, Local, Upvalue
from ..errors import ChunkError
from ..literals import literal
from . import LuauChunk, LuauPrototype


def import_indices(word: int) -> list[int]:
    return [(word >> (20 - 10 * i)) & 1023 for i in range(word >> 30)]


class LuauReader:
    def __init__(self, reader: Reader, limits: Limits):
        self.r = reader
        self.limits = limits
        self.items = limits.items
        self.bytes = limits.strings
        self.revision = 0
        self.types = 0
        self.strings: list[bytes] = []
        self.protos: list[LuauPrototype] = []
        self.depths: list[int] = []

    def _var(self, bits: int = 32) -> int:
        value = 0
        for shift in range(0, bits, 7):
            byte = self.r.byte()
            value |= (byte & 127) << shift
            if byte < 128 and value < 1 << bits:
                return value
        self.r.fail("invalid Luau variable-length integer")

    def _count(self, kind: str, width: int = 1, maximum: int | None = None) -> int:
        n = self._var()
        if n > self.items or (maximum is not None and n > maximum):
            self.r.fail(f"excessive {kind} count {n}")
        self.items -= n
        self.r.require(n * width)
        return n

    def _blob(self) -> bytes:
        n = self._var()
        if n > self.bytes:
            self.r.fail("Luau string or type data exceeds byte limit")
        self.bytes -= n
        return self.r.take(n)

    def _string(self) -> bytes | None:
        i = self._var()
        if i > len(self.strings):
            self.r.fail(f"invalid Luau string {i}")
        return self.strings[i - 1] if i else None

    def _required(self) -> bytes:
        s = self._string()
        if s is None:
            self.r.fail("missing Luau string")
        return s

    def _ref(self, limit: int, kind: str) -> int:
        i = self._var()
        if i >= limit:
            self.r.fail(f"invalid Luau {kind} reference {i}")
        return i

    def _constant(self, p: LuauPrototype, k: int) -> Constant:
        r = self.r
        tag = r.byte()
        minimum = (1, 1, 1, 1, 1, 1, 1, 5, 7, 8, 10, 13)
        if tag >= len(minimum) or self.revision < minimum[tag]:
            r.fail(f"unexpected constant tag {tag} for Luau {self.revision}")
        if tag == 0:
            return None
        if tag == 1:
            return r.flag()
        if tag == 2:
            return r.number(8)
        if tag == 3:
            return self._required()
        if tag == 4:
            word = r.uint(4)
            keys = import_indices(word)
            if not keys or any(i >= k or not isinstance(p.constants[i], bytes) for i in keys):
                r.fail("invalid Luau import path")
            p.special[k] = dict(type="import", value=word, keys=keys)
        if tag in (5, 8):
            pairs = []
            for _ in range(self._count("table key")):
                key = self._ref(k, "table key")
                value = r.uint(4, signed=True) if tag == 8 else -1
                if value >= k or value < -1:
                    r.fail("invalid Luau table value index")
                pairs.append([key, None if value < 0 else value])
            p.special[k] = dict(type="table", value=pairs, initialized=tag == 8)
        if tag == 6:
            p.special[k] = dict(type="closure", value=self._ref(len(self.protos), "closure"))
        if tag in (7, 11):
            n = 4 if tag == 7 else 8

            values = [r.number(n) for _ in range(4)]
            p.special[k] = dict(
                type="vector" if n == 4 else "vector64",
                value=[x if math.isfinite(x) else literal(x, "5.1") for x in values],
            )
        if tag == 9:
            negative = r.flag()
            magnitude = self._var(64)
            if magnitude > (1 << 63) - int(not negative):
                r.fail("integer constant outside signed range")
            return -magnitude if negative else magnitude
        if tag == 10:
            name = self._ref(k, "class name")
            private_fields, private_methods = (
                (r.byte(), r.byte()) if self.revision == 100 else (0, 0)
            )
            props, methods = self._count("property"), self._count("method")
            if private_fields > props or private_methods > methods:
                r.fail("invalid Luau class member counts")
            props -= private_fields
            methods -= private_methods
            ids = [self._ref(k, "member") for _ in range(props + methods)]
            p.special[k] = dict(
                type="class-shape",
                value=name,
                properties=ids[:props],
                methods=ids[props:],
                private_fields=private_fields,
                private_methods=private_methods,
            )
        return None

    def _lines(self, p: LuauPrototype) -> None:
        r = self.r
        gap = r.byte()
        if gap > 31:
            r.fail("invalid Luau line span")
        size = len(p.code)
        delta = 0
        for x in r.take(size):
            delta = (delta + x) & 255
            p.lines.append(delta)
        line = 0
        for i in range(0, size, 1 << gap):
            line += r.uint(4, signed=True)
            for j in range(i, min(i + (1 << gap), size)):
                p.lines[j] += line
                if not 0 <= p.lines[j] < 1 << 31:
                    r.fail("invalid Luau line number")

    def _proto(self) -> LuauPrototype:
        r = self.r
        stack, params, nups, flags = r.byte(), r.byte(), r.byte(), int(r.flag())
        if params > stack:
            r.fail("invalid Luau parameter count")
        p = LuauPrototype(None, 0, 0, params, flags, stack, index=len(self.protos))
        if self.revision >= 4:
            p.proto_flags = r.byte()
            p.type_info = self._blob()
        n = self._count("instruction", 4)
        if not n:
            r.fail("empty Luau prototype")
        p.code_offset = r.pos
        p.code = [r.uint(4) for _ in range(n)]
        p.upvalues = [Upvalue() for _ in range(nups)]
        for k in range(self._count("constant")):
            p.constants.append(self._constant(p, k))
        depth = 0
        for _ in range(self._count("child")):
            i = self._ref(p.index, "child")
            depth = max(depth, 1 + self.depths[i])
            p.children.append(self.protos[i])
        if depth > self.limits.depth:
            r.fail("Luau recursion limit exceeded")
        self.depths.append(depth)
        if self.revision >= 2:
            p.line_defined = self._var()
        p.debug_name = self._string()
        if r.flag():
            self._lines(p)
        if r.flag():
            for _ in range(self._count("local", 4)):
                label = self._required()
                start, stop, reg = self._var(), self._var(), r.byte()
                if not start <= stop <= n or reg >= stack:
                    r.fail("invalid Luau local range")
                p.locals.append(Local(label, start, stop))
                p.registers.append(reg)
            count = self._count("upvalue name", maximum=nups)
            if count != nups:
                r.fail("wrong Luau upvalue name count")
            for u in p.upvalues:
                u.name = self._string()
        # 0.730 can emit revision 12 without the empty feedback count
        # when the sized record has neither slots nor an inlining cost.
        omitted = self.revision == 12 and r.pos == r.end and not p.proto_flags & 8
        if self.revision >= 11 and not omitted:
            for _ in range(self._count("feedback", 2)):
                tag = r.byte()
                if tag == 0:
                    p.feedback.append((tag, self._ref(n, "feedback PC")))
                elif tag == 1 and self.revision == 100:
                    p.feedback.append((tag, self._ref(len(p.constants), "feedback shape")))
                else:
                    r.fail(f"unsupported Luau feedback tag {tag}")
        if self.revision >= 12 and p.proto_flags & 8:
            p.cost = self._var(64)
        return p

    def read(self) -> LuauChunk:
        r = self.r
        revision = self.revision = r.byte()
        if not revision:
            raise ChunkError("Luau compiler error record, no bytecode")
        if not 1 <= revision <= 14 and revision != 100:
            r.fail(f"unsupported Luau bytecode revision {revision}")
        if revision >= 4:
            self.types = r.byte()
            if self.types not in (1, 2, 3):
                r.fail(f"unsupported Luau type version {self.types}")
        h = Header(
            f"Luau {revision}",
            "little",
            None,
            None,
            4,
            None,
            8,
            False,
            None,
            r.pos - r.start,
            "luau",
        )
        self.strings = [self._blob() for _ in range(self._count("string"))]
        userdata = {}
        if self.types == 3:
            while idx := r.byte():
                if idx in userdata:
                    r.fail("duplicate Luau userdata type")
                userdata[idx] = self._required()
        for _ in range(self._count("prototype", 5, self.limits.prototypes)):
            if revision >= 12:
                size = self._var()
                r.require(size)
                self.r = Reader(r.data, r.pos, r.pos + size)
                p = self._proto()
                if self.r.pos != self.r.end:
                    self.r.fail("Luau prototype size mismatch")
                r.pos = self.r.pos
                self.r = r
            else:
                p = self._proto()
            self.protos.append(p)
        main = self.protos[self._ref(len(self.protos), "entry")]
        # Visit shared children exactly once and retain detached prototypes.
        main.extras = [p for p in self.protos if p is not main]
        return LuauChunk(
            h,
            main,
            r.start,
            r.pos - r.start,
            revision=revision,
            type_version=self.types,
            strings=self.strings,
            userdata=userdata,
            prototypes=self.protos,
        )
