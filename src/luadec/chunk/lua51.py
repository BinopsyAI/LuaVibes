from .prototype import Parser, Prototype


class Lua51(Parser):
    def body(self, p: Prototype, depth: int) -> None:
        # Capture bindings follow each CLOSURE in the parent's instruction stream.
        p.children = self.children(p, depth)
