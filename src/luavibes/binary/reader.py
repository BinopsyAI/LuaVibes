"""Bounded binary reads. All offsets are absolute except for alignment."""

from __future__ import annotations

import mmap
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from os import PathLike
from typing import Literal, NoReturn, TypeAlias

from ..errors import ChunkError

ByteOrder: TypeAlias = Literal["big", "little"]
Buffer: TypeAlias = bytes | bytearray | mmap.mmap
Source: TypeAlias = str | PathLike[str] | Buffer


@contextmanager
def mapped(source: Source) -> Iterator[Buffer]:
    if isinstance(source, (bytes, bytearray, mmap.mmap)):
        yield source
        return
    with open(source, "rb") as f:
        if not f.seek(0, 2):
            yield b""
        else:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                yield data


class Reader:
    def __init__(self, data: Buffer, offset: int = 0, end: int | None = None):
        self.data = data
        self.start = self.pos = offset
        self.end = len(data) if end is None else end
        self.order: ByteOrder = "little"
        if not 0 <= self.start <= self.end <= len(data):
            self.fail("region outside input")

    def fail(self, message: str) -> NoReturn:
        raise ChunkError(f"offset {self.pos:#x}: {message}")

    def require(self, n: int) -> None:
        if n < 0 or n > self.end - self.pos:
            self.fail(f"truncated input (need {n} bytes, have {self.end - self.pos})")

    def take(self, n: int) -> bytes:
        self.require(n)
        start = self.pos
        self.pos += n
        return bytes(self.data[start : self.pos])

    def expect(self, value: bytes, name: str) -> None:
        if self.take(len(value)) != value:
            self.fail(f"invalid {name}")

    def byte(self) -> int:
        self.require(1)
        self.pos += 1
        return self.data[self.pos - 1]

    def flag(self) -> bool:
        value = self.byte()
        if value > 1:
            self.fail("expected a boolean flag")
        return bool(value)

    def uint(self, width: int, *, signed: bool = False) -> int:
        return int.from_bytes(self.take(width), self.order, signed=signed)

    def number(self, width: int) -> float:
        fmt = ("<" if self.order == "little" else ">") + {4: "f", 8: "d"}[width]
        return struct.unpack(fmt, self.take(width))[0]

    def align(self, size: int) -> None:
        self.take((self.start - self.pos) % size)

    def uleb(self, bits: int = 32, *, kind: str = "ULEB128") -> int:
        value = 0
        for shift in range(0, bits, 7):
            b = self.byte()
            value |= (b & 127) << shift
            if b < 128 and value < 1 << bits:
                return value
        self.fail(f"oversized {kind}")

    def varint(self, *, stop_bit: bool, bits: int = 31) -> int:
        """5.4 sets the high bit on the last byte, 5.5 on preceding bytes."""
        value = 0
        for _ in range((bits + 6) // 7):
            b = self.byte()
            value = (value << 7) | (b & 127)
            if value >= 1 << bits:
                break
            if bool(b & 128) == stop_bit:
                return value
        self.fail(f"invalid or overflowing {bits}-bit varint")
