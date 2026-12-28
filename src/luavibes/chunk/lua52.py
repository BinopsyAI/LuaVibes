from .prototype import Parser, Prototype


class Lua52(Parser):
    def body(self, p: Prototype, depth: int) -> None:
        p.children = self.children(p, depth)
        p.upvalues = self.upvalues()
        p.source = self.string()
