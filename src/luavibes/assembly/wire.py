"""Typed, lossless wire directives interleaved with symbolic instruction sections."""

from __future__ import annotations

import re
from collections.abc import Iterator

from ..binary.reader import Buffer, Reader
from ..chunk import Chunk, Limits, _read
from ..chunk.prototype import Prototype
from ..errors import LuaError
from ..literals import literal
from ..stack.model import StackPrototype


def number(text: str) -> int:
    if not re.fullmatch(r"-?(?:[0-9]{1,21}|0[xX][0-9a-fA-F]{1,16})", text):
        raise LuaError(f"expected an integer, got {text[:48]!r}")
    return int(text, 16 if "x" in text.lower() else 10)


def variable(kind: str, value: int) -> bytes:
    if not 0 <= value < 1 << 64:
        raise LuaError("variable integer is outside the unsigned 64-bit range")
    digits = [value & 127]
    while value >= 128:
        value >>= 7
        digits.append(value & 127)
    if kind != "uleb":
        digits.reverse()
    for i in range(len(digits)):
        if (i == len(digits) - 1) == (kind == "v54"):
            digits[i] |= 128
    return bytes(digits)


def field(kind: str, payload: str) -> bytes:
    if kind in ("header", "bytes"):
        if not re.fullmatch(r"(?:[0-9a-fA-F]{2})+", payload):
            raise LuaError("expected hexadecimal bytes")
        return bytes.fromhex(payload)
    n = number(payload)
    if kind in ("v54", "v55", "uleb"):
        return variable(kind, n)
    if kind == "u8":
        return n.to_bytes(1, "little")
    m = re.fullmatch(r"([uif])(16|32|64)(le|be)", kind)
    if not m or (m[1] == "f" and m[2] == "16"):
        raise LuaError(f"unknown wire directive .{kind}")
    return n.to_bytes(int(m[2]) // 8, "little" if m[3] == "le" else "big", signed=m[1] == "i")


def sections(chunk: Chunk) -> list[tuple[int, int, str, Prototype]]:
    """Order by serialization, which need not match the function tree."""
    result = []
    for path, p in chunk.main.walk():
        start = p.code_offset
        if isinstance(p, StackPrototype):
            last = p.rows[-1]
            end = last.offset + len(last.raw)
        else:
            end = start + chunk.header.instruction_size * len(p.code)
        result.append((start, end, path, p))
    return sorted(result, key=lambda x: x[0])


class _WireReader(Reader):
    """Observe metadata during a second parse. Instructions are always separate."""

    def __init__(self, data: Buffer, c: Chunk):
        super().__init__(data, c.offset, c.offset + c.length)
        self.fields: list[tuple[int, int, str, str]] = []
        self.header_end = c.offset + c.header.length
        self.hidden = iter((s, e) for s, e, _, _ in sections(c))
        self.begin, self.stop = next(self.hidden, (self.end, self.end))
        self.nested = False

    def add(self, pos: int, kind: str, text: str) -> None:
        if pos < self.header_end:
            return
        while pos >= self.stop and self.stop < self.end:
            self.begin, self.stop = next(self.hidden, (self.end, self.end))
        if pos < self.begin:
            self.fields.append((pos, self.pos, kind, text))

    def byte(self) -> int:
        value = super().byte()
        if not self.nested:
            self.add(self.pos - 1, "u8", str(value))
        return value

    def uint(self, width: int, *, signed: bool = False) -> int:
        value = super().uint(width, signed=signed)
        key = ("i" if signed else "u") + str(width * 8) + ("le" if self.order == "little" else "be")
        self.add(self.pos - width, key if width != 1 else "u8", str(value))
        return value

    def number(self, width: int) -> float:
        start = self.pos
        value = super().number(width)
        n = int.from_bytes(self.data[start : self.pos], self.order)
        self.add(
            start,
            f"f{width * 8}" + ("le" if self.order == "little" else "be"),
            f"0x{n:0{width * 2}x} ; {value!r}",
        )
        return value

    def _var(self, kind: str, bits: int, label: str = "ULEB128") -> int:
        start = self.pos
        self.nested = True
        try:
            value = (
                super().uleb(bits, kind=label)
                if kind == "uleb"
                else super().varint(stop_bit=kind == "v54", bits=bits)
            )
        finally:
            self.nested = False
        # A producer may serialize a valid value with extra leading groups.
        if variable(kind, value) == self.data[start : self.pos]:
            self.add(start, kind, str(value))
        return value

    def varint(self, *, stop_bit: bool, bits: int = 31) -> int:
        return self._var("v54" if stop_bit else "v55", bits)

    def uleb(self, bits: int = 32, *, kind: str = "ULEB128") -> int:
        return self._var("uleb", bits, kind)


def metadata(data: Buffer, chunk: Chunk, limits: Limits) -> Iterator[tuple[int, int, str]]:
    reader = _WireReader(data, chunk)
    version = "luau" if chunk.is_luau else None if chunk.is_jit else chunk.version
    _read(reader, version, limits)
    if reader.pos != chunk.offset + chunk.length:
        raise LuaError("inconsistent chunk boundary")
    for pos, end, kind, text in reader.fields:
        yield pos, end, f".{kind} {text}"


def gaps(data: Buffer, lo: int, hi: int) -> Iterator[str]:
    """Raw byte spans are for strings, line deltas, alignment and opaque type data."""
    for i in range(lo, hi, 48):
        raw = bytes(data[i : min(hi, i + 48)])
        note = " ; " + literal(raw, "5.1") if any(32 <= x <= 126 for x in raw) else ""
        yield ".bytes " + raw.hex() + note
