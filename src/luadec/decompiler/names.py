"""Map SSA values back to independent lexical bindings using debug lifetimes."""

from __future__ import annotations

from ..analysis import SSA
from ..analysis.ssa import Value, local_slots
from ..chunk.prototype import Prototype
from ..literals import RESERVED, identifier


class ChunkNames:
    """Names shared across nested functions in one chunk."""

    def __init__(self, reserved: set[str], version: str):
        self.reserved = reserved
        self.bare_globals: set[str] = set()
        self.builtins: dict[str, str] = {}
        self.aliases = {"select": self.reserve("select_values")}
        if version == "5.1":
            self.aliases["getfenv"] = self.reserve("current_environment")
        if version == "5.5":
            self.aliases["error"] = self.reserve("raise_global_error")

    def reserve(self, name: str) -> str:
        while name in self.reserved:
            name += "_"
        self.reserved.add(name)
        return name

    def builtin(self, name: str) -> str:
        # Preserve the standard function before the program can replace
        # it. Unused aliases require no declaration or upvalue.
        alias = self.aliases[name]
        self.builtins[alias] = name
        return alias


class Names:
    def __init__(self, p: Prototype, ssa: SSA, chunk: ChunkNames, bound: set[str], depth: int):
        self.chunk = chunk
        self.used = chunk.reserved | bound | RESERVED | {"global", "_ENV", "error", "select"}
        self.spill = self.allocate(f"slots_{depth}")
        self.scopes: dict[str, tuple[int, int]] = {}
        self.starts: dict[tuple[int, int], str] = {}
        self.ssa = ssa

        # All incoming operands of a phi and the resulting value share storage.
        parent: dict[Value, Value] = {}

        def root(value: Value) -> Value:
            while value in parent:
                node = parent[value]
                if node in parent:
                    parent[value] = parent[node]
                value = node
            return value

        for block in ssa.phis.values():
            for phi in block.values():
                for v in phi.incoming.values():
                    x, y = root(v), root(phi.value)
                    if x != y:
                        parent[x] = y

        by_root: dict[Value, str] = {}
        # The original debug scopes may have thousands of *successive* names.
        # Only a subset can coexist after hoisting to a function with labels.
        # Keep parameter names and reserve space for temporary slots and loops.
        limit = max(p.params, 145 - min(155, p.stack))
        for reg, var in local_slots(p):
            if len(self.scopes) >= limit:
                break
            original = identifier(var.name)
            if not original or len(original) > 100 or var.start == var.end:
                continue
            name = self.allocate(original)
            self.starts[var.start, reg] = name
            self.scopes[name] = var.start, var.end
            # The reaching value is usually defined *before* a variable's first
            # visible PC. Its initializer can also end at a phi or a multi-result call.
            entry = ssa.entries.get((var.start, reg))
            if entry is not None:
                by_root.setdefault(root(entry), name)
            for pc in range(var.start, var.end):
                definition = ssa.writes[pc].get(reg)
                if definition is not None:
                    by_root.setdefault(root(definition), name)
        self.values = {
            v: by_root[root(v)] for v in (*ssa.lifetimes, *parent, *by_root) if root(v) in by_root
        }
        self.regs = [
            self.allocate(f"arg{reg + 1}" if reg < p.params else f"r{reg}")
            for reg in range(p.stack)
        ]
        self.params = [self.values.get((r, 0), self.regs[r]) for r in range(p.stack)]

    def at(self, pc: int, reg: int, write: bool = False) -> str:
        values = self.ssa.writes[pc] if write else self.ssa.reads[pc]
        return self.values.get(values.get(reg, (reg, -1)), self.regs[reg])

    def capture(self, pc: int, reg: int) -> str:
        # A recursive closure captures its own destination before the write.
        if self.ssa.cfg.code[pc].a == reg:
            return self.at(pc, reg, True)
        return self.at(pc, reg)

    def allocate(self, preferred: str) -> str:
        name = preferred
        suffix = 1
        # A helper can be allocated after a bare global reference was
        # already emitted, including in a nested closure.
        while name in self.used or name in self.chunk.bare_globals:
            suffix += 1
            name = f"{preferred}_{suffix}"
        self.used.add(name)
        return name
