"""Lua 5.0 records debug metadata before constants, children and the code vector."""

from __future__ import annotations

from .prototype import Local, Parser, Prototype, Upvalue


class Lua50(Parser):
    def function(self, parent: bytes | None, depth: int = 0) -> Prototype:
        r = self.r
        self.prototypes -= 1
        if self.prototypes < 0 or depth > self.limits.depth:
            r.fail("function count or recursion limit exceeded")
        source = self.string()
        first, nups = self.integer(), r.byte()
        p = Prototype(
            parent if source is None else source, first, 0, r.byte(), int(r.flag()), r.byte()
        )
        if not p.stack or p.params + p.flags > p.stack:
            r.fail("invalid Lua 5.0 stack size")
        p.upvalues = [Upvalue() for _ in range(nups)]
        p.lines = [self.integer() for _ in range(self.count("line", self.h.int_size or 4))]
        for _ in range(self.count("local", 3)):
            p.locals.append(Local(self.required_string(), self.integer(), self.integer()))
        for k in range(self.count("upvalue name", limit=nups)):
            p.upvalues[k].name = self.string()
        p.constants = [self.constant() for _ in range(self.count("constant"))]
        p.children = self.children(p, depth)
        n = self.count("instruction", self.h.instruction_size)
        if not n or (p.lines and n != len(p.lines)):
            r.fail("invalid Lua 5.0 instruction or line count")
        if any(not 0 <= v.start <= v.end <= n for v in p.locals):
            r.fail("invalid local lifetime")
        p.code_offset = r.pos
        p.code = [r.uint(self.h.instruction_size) for _ in range(n)]
        if any(word >> 32 for word in p.code):
            r.fail("nonzero high bits in Lua 5.0 instruction")
        return p
