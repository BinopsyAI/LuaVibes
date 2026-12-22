from .prototype import Parser


class Lua53(Parser):
    def string(self) -> bytes | None:
        n = self.r.byte()
        if n == 255:
            n = self.r.uint(self.h.size_t or 4)
        return self.string_bytes(n - 1, terminated=False) if n else None
