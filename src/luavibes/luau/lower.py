"""Translate the language-level subset of Luau into LuaVibes's internal register form."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace

from ..chunk.header import Header
from ..chunk.prototype import DEFAULT_LIMITS, Chunk, Constant, Prototype
from ..errors import LuaError, ReconstructionError
from ..inspection.selection import selected
from ..ir.lowering import RegisterBuilder
from ..literals import literal
from ..opcodes import TABLES
from . import LuauChunk, LuauPrototype
from .opcodes import Op, decode
from .reader import import_indices

_TABLE = TABLES["5.1"]
IR_TABLE = replace(
    _TABLE,
    entries={
        **_TABLE.entries,
        **{len(_TABLE.entries) + n: (op, "ABC") for n, op in enumerate(("IDIV", "AND", "OR"))},
    },
)
ORD = {name: n for n, (name, _) in IR_TABLE.entries.items()}
ARITH = {"ADD", "SUB", "MUL", "DIV", "MOD", "POW", "IDIV", "AND", "OR"}
CMP = {
    "JUMPIFEQ": ("EQ", 1),
    "JUMPIFNOTEQ": ("EQ", 0),
    "JUMPIFLT": ("LT", 1),
    "JUMPIFNOTLT": ("LT", 0),
    "JUMPIFLE": ("LE", 1),
    "JUMPIFNOTLE": ("LE", 0),
}


@dataclass
class LimitsBudget:
    functions: int = DEFAULT_LIMITS.prototypes
    words: int = DEFAULT_LIMITS.items


class Lowerer(RegisterBuilder[LuauPrototype]):
    def __init__(self, chunk: LuauChunk, p: LuauPrototype):
        output = Prototype(
            p.source,
            p.line_defined,
            p.last_line,
            p.params,
            2 * p.flags,
            max(1, p.stack),
            upvalues=p.upvalues,
            local_registers=p.registers.copy(),
            loop_layout=(2, 0, 1, 2),
            native_id=p.index,
        )
        super().__init__(p, output, ORD, "Luau")
        self.chunk = chunk
        self.ops = list(decode(p, chunk.revision))
        self.pending = 0
        self.child_budget: LimitsBudget | None = None
        self.loop_edges = self._loops()
        self.by_id = {x.index: k for k, x in enumerate(p.children) if isinstance(x, LuauPrototype)}
        self.extended: dict[int, int] = {}
        self.shared: dict[int, int] = {}

    def _through(self, pc: int | None) -> int | None:
        """Collapse only chains of unconditional jumps with no observable action."""
        seen = set()
        while pc is not None and 0 <= pc < len(self.ops) and self.ops[pc].name == "JUMP":
            if pc in seen:
                return None
            seen.add(pc)
            pc = self.ops[pc].target
        return pc

    def _same_loop_target(self, left: int | None, right: int | None) -> bool:
        # A terminal break can become a copy of the final RETURN at the
        # body entry, the loop exit, or both. Its base and arity must agree.
        a, b = self._through(left), self._through(right)
        if a is None or b is None or not (0 <= a < len(self.ops) and 0 <= b < len(self.ops)):
            return False
        return a == b or (
            self.ops[a].name == self.ops[b].name == "RETURN"
            and self.ops[a].word == self.ops[b].word
        )

    def _loops(self) -> dict[int, int]:
        # The optimizer can thread a loop's empty exit or its body edge
        # past one or more jumps. Check the physical latch *and* the two
        # destinations before substituting a structured-loop edge.
        starts: dict[tuple[int, bool], list[Op]] = {}
        legacy_preps: dict[int, Op] = {}
        redirects = {}
        for op in self.ops:
            numeric = op.name.startswith("FORN")
            key = op.a, numeric
            if self.chunk.revision <= 2 and op.name == "JUMP":
                # Before FORGPREP, ordinary iterators used a forward JUMP
                # to the latch. Later jumps there can be continue statements.
                target = op.target
                if (
                    target is not None
                    and op.pc < target < len(self.ops)
                    and self.ops[target].name == "FORGLOOP"
                ):
                    legacy_preps.setdefault(target, op)
            elif op.name.startswith(("FORNPREP", "FORGPREP")):
                starts.setdefault(key, []).append(op)
            elif op.name.startswith(("FORNLOOP", "FORGLOOP")):
                if starts.get(key):
                    prep = starts[key].pop()
                elif op.pc in legacy_preps:
                    prep = legacy_preps[op.pc]
                else:
                    continue
                first = prep.pc + 1
                if not self._same_loop_target(first, op.target):
                    continue
                if numeric:
                    if not self._same_loop_target(op.pc + 1, prep.target):
                        continue
                    redirects[prep.pc] = op.pc
                elif prep.target != op.pc:
                    continue
                redirects[op.pc] = first
        return redirects

    def scalar(self, index: int) -> Constant:
        if not 0 <= index < len(self.original.constants):
            self.fail(f"invalid constant K{index}")
        if index in self.original.special:
            self.fail(f"expected scalar constant K{index}")
        return self.original.constants[index]

    def constant(self, k: int) -> int:
        if k in self.extended:
            return self.extended[k]
        info = self.original.special.get(k)
        text = None
        if info:
            if (
                info["type"] == "vector"
                and info["value"][3] == 0
                and all(isinstance(v, float) and math.isfinite(v) for v in info["value"])
            ):
                args = ", ".join(literal(v, "5.1") for v in info["value"][:3])
                text = f"vector.create({args})"
            else:
                self.fail(f"unsupported {info['type']} literal at K{k}")
        else:
            value = self.scalar(k)
            if type(value) is int:
                # Revision 8's experimental 64-bit integer type uses an i suffix.
                text = f"{value}i"
            else:
                return self.const(value)
        key = len(self.p.constants)
        self.p.constants.append(None)
        self.p.extended_literals[key] = text
        self.extended[k] = key
        return key

    def key(self, k: int) -> int:
        index = self.constant(k)
        if index < 256:
            return 256 + index
        slot = self.slot()
        self.emit("LOADK", slot, bx=index)
        return slot

    def _append_child(self, child: LuauPrototype) -> None:
        if self.child_budget is not None:
            self.p.children.append(Lowerer(self.chunk, child).run(self.child_budget))
        else:
            self.p.children.append(child)

    def _shared_constants(self) -> None:
        # DUPCLOSURE refers to a pre-existing closure constant. Inlining
        # can put multiple references to the *same* constant in a parent.
        # Give each such constant a single lexical function in the prelude.
        # The capture values themselves are read at each creation site.
        sites: dict[int, list[Op]] = defaultdict(list)
        for op in self.ops:
            if op.name == "DUPCLOSURE":
                sites[op.d].append(op)
        for key, uses in sites.items():
            obj = self.original.special.get(key, {})
            if len(uses) < 2 or obj.get("type") != "closure":
                continue
            index = self.by_id.get(obj["value"])
            if index is None:
                continue
            child = self.original.children[index]
            if not isinstance(child, LuauPrototype):
                continue
            # A self-capture denotes the result itself. Never try to
            # snapshot it as a value passed to a generated factory.
            if any(
                owner.pc + 1 + n >= len(self.ops)
                or (capture := self.ops[owner.pc + 1 + n]).name != "CAPTURE"
                or capture.a not in (0, 2)
                for owner in uses
                for n in range(len(child.upvalues))
            ):
                continue
            self_slots = {
                tuple(
                    n
                    for n in range(len(child.upvalues))
                    if (cap := self.ops[owner.pc + 1 + n]).a == 0 and cap.b == owner.a
                )
                for owner in uses
            }
            if len(self_slots) != 1:
                continue
            self.shared[key] = len(self.p.children)
            self._append_child(child)

    def closure(self, i: Op) -> None:
        index = i.d
        if i.name == "DUPCLOSURE":
            self.p.duplicate_sites.add(len(self.p.code))
            obj = self.original.special.get(index, {})
            if obj.get("type") != "closure" or obj["value"] not in self.by_id:
                self.fail("closure is not a lexical child")
            index = self.by_id[obj["value"]]
        if not 0 <= index < len(self.original.children):
            self.fail("invalid closure index")
        child = self.original.children[index]
        if not isinstance(child, LuauPrototype):
            self.fail("expected a Luau child")
        # Inlining can reference one child at multiple creation sites, even
        # in the same parent. Give each emitted body its own lexical index,
        # independent of the shared native id. Local SSA needs descriptors only.
        site = len(self.p.code)
        if i.name == "DUPCLOSURE" and i.d in self.shared:
            shared = self.shared[i.d]
            self.p.shared_closures.setdefault(shared, site)
            self.emit("CLOSURE", i.a, bx=shared)
        else:
            self.emit("CLOSURE", i.a, bx=len(self.p.children))
            self._append_child(child)
        count = len(child.upvalues)
        for slot in range(count):
            pc = i.pc + slot + 1
            if pc >= len(self.ops) or self.ops[pc].name != "CAPTURE":
                self.fail("missing CAPTURE")
            capture = self.ops[pc]
            if capture.a == 0:
                self.p.value_captures.setdefault(site, set()).add(slot)
            elif capture.a > 2:
                self.fail("unknown capture kind")
        self.pending = count

    def template(self, a: int, k: int) -> None:
        obj = self.original.special.get(k, {})
        if obj.get("type") != "table":
            self.fail("expected table template")
        pairs = [(key, val) for key, val in obj["value"] if val is not None]
        if any(
            n in self.original.special or type(self.scalar(n)) is int
            for pair in pairs
            for n in pair
        ):
            # Vector and integer literals need the ordinary constant path.
            # Preserve the order and leave uninitialized slots to later stores.
            self.emit("NEWTABLE", a)
            for key, val in pairs:
                self.temp = self.original.stack
                self.emit("SETTABLE", a, self.key(key), self.key(val))
            return
        self.p.templates[len(self.p.code)] = [(self.scalar(k), self.scalar(v)) for k, v in pairs]
        self.emit("NEWTABLE", a)

    def branch(self, i: Op) -> None:
        n, a, aux = i.name, i.a, i.aux or 0
        if n in ("JUMPIF", "JUMPIFNOT"):
            self.emit("TEST", a, 0, int(n == "JUMPIF"))
        elif n in CMP:
            op, sense = CMP[n]
            self.emit(op, sense, a, aux & 255)
        elif n in ("JUMPIFEQK", "JUMPIFNOTEQK"):
            self.emit("EQ", int(n == "JUMPIFEQK"), a, self.key(aux))
        elif n.startswith("JUMPXEQK"):
            if n == "JUMPXEQKNIL":
                rhs = self.rk(None)
            elif n == "JUMPXEQKB":
                rhs = self.rk(bool(aux & 1))
            else:
                rhs = self.key(aux & 0xFFFFFF)
            self.emit("EQ", int(aux >> 31 == 0), a, rhs)
        else:
            self.fail(f"unsupported jump {n}")
        self.jump("JMP", i.target)

    def lower(self, i: Op) -> None:
        n, a, b, c, d, aux = i.name, i.a, i.b, i.c, i.d, i.aux or 0
        if n in ("PREPVARARGS", "COVERAGE", "NOP", "AUX"):
            return
        if n.startswith(("FASTCALL", "FASTPCALL")):
            # The following ordinary lookup and CALL form the fallback path.
            dest = i.target
            if dest is None or dest >= len(self.ops) or self.ops[dest - 1].name != "CALL":
                self.fail("fastcall has no fallback call")
            return
        if n == "LOADNIL":
            self.emit("LOADNIL", a, a)
        elif n == "LOADB":
            if b > 1:
                self.fail("invalid boolean literal")
            if c == 1 and i.pc + 1 < len(self.ops) and self.ops[i.pc + 1].name == "LOADB":
                self.emit("LOADBOOL", a, b, 1)
            else:
                self.emit("LOADBOOL", a, b)
                if c:
                    self.jump("JMP", i.target)
        elif n == "LOADN":
            self.emit("LOADK", a, bx=self.const(float(d)))
        elif n in ("LOADK", "LOADKX"):
            self.emit("LOADK", a, bx=self.constant(d if n == "LOADK" else aux))
        elif n in ("MOVE", "NOT", "MINUS", "LENGTH", "GETUPVAL", "SETUPVAL"):
            self.emit({"MINUS": "UNM", "LENGTH": "LEN"}.get(n, n), a, b)
        elif n == "CLOSEUPVALS":
            # A final close belongs to the return itself. In particular it
            # cannot split a call from its open return list.
            if i.pc + 1 < len(self.ops) and self.ops[i.pc + 1].name != "RETURN":
                self.emit("CLOSE", a)
        elif n in ("GETGLOBAL", "SETGLOBAL"):
            self.emit(n, a, bx=self.constant(aux))
        elif n == "GETIMPORT":
            self.p.import_pcs.add(i.pc)
            parts = import_indices(aux)
            if not parts or self.original.special.get(d, {}).get("value") != aux:
                self.fail("unresolved import path")
            self.emit("GETGLOBAL", a, bx=self.constant(parts[0]))
            for field in parts[1:]:
                self.emit("GETTABLE", a, a, self.key(field))
        elif n in ("NEWCLOSURE", "DUPCLOSURE"):
            self.closure(i)
        elif n == "CAPTURE":
            if not self.pending:
                self.fail("unexpected capture")
            self.pending -= 1
            self.emit("GETUPVAL" if a == 2 else "MOVE", 0, b)
        elif n in (
            "GETTABLE",
            "GETTABLEKS",
            "GETTABLEN",
            "GETUDATAKS",
            "SETTABLE",
            "SETTABLEKS",
            "SETTABLEN",
            "SETUDATAKS",
            "NAMECALL",
            "NAMECALLUDATA",
        ):
            key = c
            if n.endswith("N"):
                key = self.rk(float(c + 1))
            elif n.endswith("KS") or n.startswith("NAMECALL"):
                key = self.key(aux & 65535 if "UDATA" in n else aux)
            if n.startswith("SET"):
                self.emit("SETTABLE", b, key, a)
            else:
                self.emit("SELF" if n.startswith("NAMECALL") else "GETTABLE", a, b, key)
        elif n in ("CALL", "CALLFB"):
            self.emit("CALL", a, b, c)
        elif n == "RETURN":
            self.emit("RETURN", a, b)
        elif n == "GETVARARGS":
            self.emit("VARARG", a, b)
        elif n in ("JUMP", "JUMPBACK", "JUMPX") or n.startswith("FORGPREP"):
            self.jump("JMP", i.target)
        elif n.startswith("JUMP"):
            self.branch(i)
        elif n in ARITH:
            self.emit(n, a, b, c)
        elif n.endswith("K") and n[:-1] in ARITH:
            self.emit(n[:-1], a, b, self.key(c))
        elif n in ("DIVRK", "SUBRK"):
            self.emit(n[:3], a, self.key(b), c)
        elif n == "CONCAT":
            self.emit("CONCAT", a, b, c)
        elif n == "NEWTABLE":
            self.emit("NEWTABLE", a)
        elif n == "DUPTABLE":
            self.template(a, d)
        elif n == "SETLIST":
            if aux < 1:
                self.fail("invalid list offset")
            self.p.list_offsets[len(self.p.code)] = aux - 1
            self.p.list_starts[len(self.p.code)] = b
            self.emit("SETLIST", a, c - 1 if c else 0, 1)
        elif n == "FORNPREP":
            dest = self.loop_edges.get(i.pc)
            if dest is None:
                self.fail("unmatched numeric loop edges")
            self.jump("FORPREP", dest, a)
        elif n == "FORNLOOP":
            self.jump("FORLOOP", self.loop_edges.get(i.pc, i.target), a)
        elif n.startswith("FORGLOOP"):
            count = aux & 255 if n == "FORGLOOP" else 2
            if not count:
                self.fail("missing iterator variable")
            self.emit("TFORLOOP", a, 0, count)
            self.jump("JMP", self.loop_edges.get(i.pc, i.target))
        else:
            self.fail(f"unsupported instruction {n}")

    def run(self, budget: LimitsBudget, *, descend: bool = True) -> Prototype:
        # Optimized Luau may share a prototype between an inlined closure
        # and its original parent. Each lexical site must bind independently.
        budget.functions -= 1
        budget.words -= len(self.ops)
        if budget.functions < 0 or budget.words < 0:
            self.fail("expanded function tree exceeds the analysis limit")
        self.child_budget = budget if descend else None
        self._shared_constants()
        for i in self.ops:
            self.pc = i.pc
            self.temp = max(1, self.original.stack)
            self.pcmap.append(len(self.p.code))
            self.line = self.original.lines[i.pc] if self.original.lines else 0
            if i.aux is not None:
                self.p.native_copies[i.pc] = i.pc + 1
            if i.target is not None and not 0 <= i.target < len(self.ops):
                self.fail("invalid branch target")
            self.lower(i)
        if not self.p.code:
            self.fail("no executable instructions")
        p = self.finish()
        # Optimized debug records can give the same live slot several
        # aliases, including an inlined argument inside a loop. Prefer
        # the outer binding (emitted last for identical ranges). Keep
        # disjoint reuses separate and all original aliases in the reader.
        slots = sorted(
            enumerate(zip(p.local_registers, p.locals, strict=True)),
            key=lambda x: (x[1][1].start, -x[1][1].end, -x[0]),
        )
        end: dict[int, int] = {}
        p.locals.clear()
        p.local_registers.clear()
        for _, (reg, scope) in slots:
            if scope.start < end.get(reg, 0) or scope.start == scope.end:
                continue
            p.local_registers.append(reg)
            p.locals.append(scope)
            end[reg] = scope.end
        return p


def for_analysis(
    chunk: Chunk, function: str | None, children: bool, *, optional: bool = False
) -> tuple[Header, dict[str, Prototype]]:
    """Lower each selected native id once, including detached prototypes."""
    if not isinstance(chunk, LuauChunk):
        raise ReconstructionError("expected a Luau program")
    budget = LimitsBudget()
    result = {}
    for name, p in selected(chunk, function, children):
        if not isinstance(p, LuauPrototype):
            raise ReconstructionError("expected a Luau prototype")
        try:
            result[name] = Lowerer(chunk, p).run(budget, descend=False)
        except LuaError:
            if not optional:
                raise
    return replace(chunk.header, version="5.1", variant="luau-ir"), result


def lower(chunk: Chunk) -> Chunk:
    if not isinstance(chunk, LuauChunk) or not isinstance(chunk.main, LuauPrototype):
        raise ReconstructionError("expected a Luau program")
    p = Lowerer(chunk, chunk.main).run(LimitsBudget())
    return Chunk(
        replace(chunk.header, version="5.1", variant="luau-ir"), p, chunk.offset, chunk.length
    )
