"""Shared register builder for normalized, non-serializable analysis instructions."""

from __future__ import annotations

import struct
from typing import Generic, NoReturn, TypeVar

from ..chunk.prototype import Constant, Local, Prototype
from ..errors import ReconstructionError

P = TypeVar("P", bound=Prototype)


class RegisterBuilder(Generic[P]):
    def __init__(self, source: P, output: Prototype, ordinals: dict[str, int], dialect: str):
        self.original = source
        self.p = output
        self.ordinals = ordinals
        self.dialect = dialect
        self.indices: dict[tuple[type, object], int] = {}
        self.relocs: list[tuple[int, int]] = []
        self.pcmap: list[int] = []
        self.line = 0
        self.pc = 0
        self.temp = source.stack

    def fail(self, msg: str) -> NoReturn:
        raise ReconstructionError(f"{self.dialect} pc {self.pc + 1}: {msg}")

    def emit(self, name: str, a: int = 0, b: int = 0, c: int = 0, *, bx: int | None = None) -> None:
        if not (0 <= a <= 255 and 0 <= b < 512 and 0 <= c < 512):
            self.fail(f"{name} operand exceeds normalized frame")
        if bx is None:
            bx = (b << 9) | c
        if not 0 <= bx < 1 << 18:
            self.fail("constant pool exceeds normalized index range")
        self.p.native_pcs.append(self.pc)
        self.p.code.append(self.ordinals[name] | (a << 6) | (bx << 14))
        if self.original.lines:
            self.p.lines.append(self.line)

    def jump(self, name: str, dest: int | None, a: int = 0) -> None:
        if dest is None or not 0 <= dest < len(self.original.code):
            self.fail("jump target outside prototype")
        self.relocs.append((len(self.p.code), dest))
        self.emit(name, a)

    def slot(self) -> int:
        slot = self.temp
        self.temp += 1
        if self.temp > 255:
            self.fail("no temporary slot left")
        self.p.stack = max(self.p.stack, self.temp)
        return slot

    def const(self, c: Constant) -> int:
        key = (type(c), struct.pack("<d", c) if isinstance(c, float) else c)
        if key not in self.indices:
            self.indices[key] = len(self.p.constants)
            self.p.constants.append(c)
        return self.indices[key]

    def rk(self, c: Constant) -> int:
        idx = self.const(c)
        if idx < 256:
            return 256 + idx
        tmp = self.slot()
        self.emit("LOADK", tmp, bx=idx)
        return tmp

    def finish(self) -> Prototype:
        p = self.p
        self.pcmap.append(len(p.code))
        for pc, target in self.relocs:
            bx = self.pcmap[target] - pc - 1 + 131071
            if not 0 <= bx < 1 << 18:
                self.fail("branch exceeds normalized range")
            p.code[pc] |= bx << 14
        for v in self.original.locals:
            p.locals.append(Local(v.name, self.pcmap[v.start], self.pcmap[v.end]))
        return p
