"""Map SSA values back to independent lexical bindings using debug lifetimes."""

from __future__ import annotations

from bisect import bisect_right

from ..analysis import SSA
from ..analysis.ssa import Value, local_slots
from ..chunk.prototype import Prototype
from ..ir import list_width_55
from ..literals import RESERVED, identifier


class ChunkNames:
    """Names shared across nested functions in one chunk."""

    def __init__(self, reserved: set[str], version: str):
        self.reserved = reserved
        self.bare_globals: set[str] = set()
        self.builtins: dict[str, str] = {}
        self.closure_cache: dict[tuple[int | None, int], str] = {}
        self.aliases = {"select": self.reserve("select_values")}
        if version <= "5.1":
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
        self.recursive_siblings: dict[str, tuple[int, int]] = {}
        self.closed_captures: dict[str, tuple[int, int]] = {}
        self.loop_captures: dict[str, tuple[int, int]] = {}
        self.field_slots: dict[str, int] = {}
        self.placeholders: set[str] = set()
        self.starts: dict[tuple[int, int], str] = {}
        self.ssa = ssa
        # Preserve the original declaration ordering when a register gets
        # a display hint. Alphabetizing hints would change assigned slots.
        self.declaration_order: dict[str, str] = {}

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
        # Large module initializers often bind almost their entire frame
        # to named functions. Without loops, closing scopes, or wide calls
        # they need no hidden loop locals and only a few helper slots. Count
        # the live names plus scratch aliases against Lua's 200-local limit.
        # LuaJIT can initialize a large set of captured module bindings
        # in a single block, even without debug info. In that case a
        # spill table would move the registers of many later captures.
        jit_module = (
            bool(p.jit_gc_slots)
            and 100 <= p.stack <= 197
            and len(p.children) >= p.stack // 2
            and all(i.name not in ("JMP", "SETLIST") for i in ssa.cfg.code)
        )
        # A spill table can move a mixed constructor across a SETLIST
        # boundary in either direction. R94 becomes a ten-slot batch at
        # R95, and R174 becomes a one-slot batch at R175. Preserve locals
        # unless the parameters already force the smallest possible batch.
        self.wide_constructor = (
            p.stack > 155
            and list_width_55(p.params) > 1
            and any(
                i.version == "5.5" and i.name == "NEWTABLE" and i.a >= 94 and i.b and (i.c or i.k)
                for i in ssa.cfg.code
            )
        )
        self.module_frame = self.wide_constructor or (
            not p.params
            and not p.stack_version
            and (
                jit_module
                or (not p.native_pcs and 100 <= p.stack <= 180 and len(p.locals) >= p.stack // 2)
            )
            and all(
                i.name not in ("FORPREP", "FORLOOP", "TFORLOOP", "TFORPREP", "CLOSE", "TBC")
                and not (
                    i.name == "JMP"
                    and (
                        (i.version in ("5.2", "5.3") and i.a)
                        or (i.target is not None and i.target <= i.pc)
                    )
                )
                and not (
                    i.name in ("RETURN", "CALL", "TAILCALL", "VARARG") and (i.b > 24 or i.c > 24)
                )
                and not (i.name == "SETLIST" and i.b > 24)
                for i in ssa.cfg.code
            )
        )
        # A reused register can introduce several simultaneous locals once
        # debug bindings are hoisted. Leave room for them at wide call sites.
        self.extra_slots = 0
        spare = max(0, (196 if self.module_frame else 145) - p.stack)
        end = len(p.code)
        # Lua 5.1 often ends every local before the implicit empty return.
        if end and ssa.cfg.code[-1].name == "RETURN" and ssa.cfg.code[-1].b == 1:
            end -= 1
        for reg, var in local_slots(p):
            original = identifier(var.name)
            if not original or len(original) > 100 or var.start == var.end:
                continue
            entry = ssa.entries.get((var.start, reg))
            # A suffix covering the slot's first definition through the
            # end of the function replaces a scratch name. Charging for
            # both loses later names in large tables of local functions.
            covered = (
                (p.stack <= 145 or self.module_frame)
                and var.end >= end
                and entry == (reg, 1)
                and not ssa.uses.get((reg, 0))
            )
            if not covered and not (reg < p.params and var.start == 0):
                if not spare:
                    continue
                spare -= 1
                self.extra_slots += 1
            name = self.allocate(original)
            if original == "_":
                self.placeholders.add(name)
            self.starts[var.start, reg] = name
            self.scopes[name] = var.start, var.end
            # The reaching value is usually defined *before* a variable's first
            # visible PC. Its initializer can also end at a phi or a multi-result call.
            if entry is not None:
                by_root.setdefault(root(entry), name)
            for pc in range(var.start, var.end):
                definition = ssa.writes[pc].get(reg)
                if definition is not None:
                    by_root.setdefault(root(definition), name)
                if (
                    ssa.cfg.owner[pc] not in ssa.cfg.idom
                    and (ref := ssa.reads[pc].get(reg)) is not None
                ):
                    by_root.setdefault(root(ref), name)
        self.values = {
            v: by_root[root(v)] for v in (*ssa.lifetimes, *parent, *by_root) if root(v) in by_root
        }
        self.regs = [
            self.allocate(f"arg{reg + 1}" if reg < p.params else f"r{reg}")
            for reg in range(p.stack)
        ]
        self.params = [self.values.get((r, 0), self.regs[r]) for r in range(p.stack)]

        # An empty function can have parameter names with no active PCs.
        # Their order is still the parameter order. Do not infer a live
        # local or extend its recorded range.
        if (
            p.params
            and not p.local_registers
            and len(ssa.cfg.code) == 1
            and ssa.cfg.code[0].name in ("RETURN", "RETURN0")
            and len(p.locals) >= p.params
            and all(v.start == v.end == 0 for v in p.locals[: p.params])
        ):
            for reg, param in enumerate(p.locals[: p.params]):
                if (label := identifier(param.name)) and len(label) <= 100:
                    self.params[reg] = self.allocate(label)

        # Lua 5.0 reuses the loop variable itself as control storage, including
        # the final nil written by TFORLOOP. Its closures share that binding.
        # A loop variable has a known scope even in a stripped dump.
        self.loop_slots: dict[int, list[tuple[int, int, str]]] = {}
        if ssa.cfg.code and ssa.cfg.code[0].version == "5.0":
            for ins in ssa.cfg.code:
                if ins.name == "FORLOOP":
                    start, first, count = ins.target, ins.a, 1
                elif ins.name == "TFORLOOP" and ins.pc + 1 < len(ssa.cfg.code):
                    start, first, count = ssa.cfg.code[ins.pc + 1].target, ins.a + 2, ins.c + 1
                else:
                    continue
                if start is None or start > ins.pc:
                    continue
                for r in range(first, first + count):
                    label = self.starts.get((start, r))
                    if not label:
                        label = self.allocate(
                            "i" if ins.name == "FORLOOP" else f"item{r - first + 1}"
                        )
                        self.starts[start, r] = label
                    self.scopes[label] = start, ins.pc + 1
                    self.loop_slots.setdefault(r, []).append((start, ins.pc, label))
            for regions in self.loop_slots.values():
                regions.sort()

    def loop_binding(self, pc: int, reg: int) -> str | None:
        regions = self.loop_slots.get(reg)
        if regions:
            k = bisect_right(regions, pc, key=lambda e: e[0]) - 1
            if k >= 0 and pc <= regions[k][1]:
                return regions[k][2]
        return None

    def at(self, pc: int, reg: int, write: bool = False) -> str:
        if self.loop_slots and (loop := self.loop_binding(pc, reg)):
            return loop
        values = self.ssa.writes[pc] if write else self.ssa.reads[pc]
        return self.values.get(values.get(reg, (reg, -1)), self.regs[reg])

    def capture(self, pc: int, reg: int) -> str:
        # A recursive closure captures its own destination before the write.
        if self.ssa.cfg.code[pc].a == reg:
            return self.at(pc, reg, True)
        return self.at(pc, reg)

    def save_fields(self, count: int, start: int, stop: int) -> list[str] | None:
        """Reuse scratch locals only after the previous constructor consumed them."""
        slots = [name for name, end in self.field_slots.items() if end < start][:count]
        needed = count - len(slots)
        if needed and len(self.regs) + self.extra_slots + len(self.field_slots) + needed > 145:
            return None
        slots.extend(self.allocate("field_value") for _ in range(needed))
        self.field_slots.update(dict.fromkeys(slots, stop))
        return slots

    def allocate(self, preferred: str, *, avoid: set[str] | None = None) -> str:
        name = preferred
        suffix = 1
        # A helper can be allocated after a bare global reference was
        # already emitted, including in a nested closure.
        while name in self.used or name in self.chunk.bare_globals or (avoid and name in avoid):
            suffix += 1
            name = f"{preferred}_{suffix}"
        self.used.add(name)
        return name
