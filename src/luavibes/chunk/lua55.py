from .lua54 import Lua54
from .prototype import Prototype


class Lua55(Lua54):
    def integer(self) -> int:
        return self.r.varint(stop_bit=False)

    def lua_integer(self) -> int:
        value = self.r.varint(stop_bit=False, bits=8 * (self.h.integer_size or 8))
        return (value >> 1) ^ -(value & 1)

    def string(self) -> bytes | None:
        n = self.r.varint(stop_bit=False, bits=64)
        if n:
            value = self.string_bytes(n - 1, terminated=True)
            self.strings.append(value)
            return value
        index = self.r.varint(stop_bit=False, bits=64)
        if index > len(self.strings):
            self.r.fail(f"invalid string reference {index}")
        if not index:
            return None
        value = self.strings[index - 1]
        self.string_budget -= len(value)
        if self.string_budget < 0:
            self.r.fail("expanded string byte limit exceeded")
        return value

    def anchors(self, n: int) -> list[tuple[int, int]]:
        width = self.h.int_size or 4
        if n:
            self.r.align(width)
        return [(self.r.uint(width), self.r.uint(width)) for _ in range(n)]

    def body(self, p: Prototype, depth: int) -> None:
        super().body(p, depth)
        p.source = self.string()
