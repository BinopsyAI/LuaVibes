"""Lift register instructions to ordered Lua expressions and control transfers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from math import copysign
from typing import NoReturn

from ..analysis import SSA
from ..chunk.prototype import Prototype
from ..errors import ReconstructionError
from ..ir import captures, delayed_lookup, list_offset
from ..literals import global_identifier, identifier, literal
from ..opcodes import Instruction
from ..opcodes.tables import BINARY, COMPARE, MM, RETURNS, STACK_COMPARE, TESTS, UNARY
from ..patterns.policy import Guidance, matches
from . import bindings
from .ast import Expr, Statement, invert
from .fold import Folder
from .names import Names

ChildEmitter = Callable[[Prototype, list[str], set[str]], str]


class Lifter:
    def __init__(
        self,
        p: Prototype,
        ssa: SSA,
        version: str,
        variant: str,
        names: Names,
        ups: list[str],
        child: ChildEmitter,
        compiler_profile: str | None,
        *,
        infer_loop_captures: bool,
        infer_recursive_siblings: bool,
        infer_closed_captures: bool,
    ):
        self.p = p
        self.ssa = ssa
        self.v = version
        self.variant = variant
        self.names = names
        # LNUM interning can reuse the first spelling of a numeric constant.
        # Synthetic indices must not change a later 1.0 into integer 1.
        # The 5.1 compiler interns both signs of zero in one slot. A
        # generated SETLIST offset must not claim the opposite sign first.
        self.negative_zero = (
            version == "5.1"
            and (variant == "standard" or variant.startswith("lnum"))
            and any(type(v) is float and v == 0 and copysign(1, v) < 0 for v in p.constants)
        )
        self.float_indices = (
            {int(x) for x in p.constants if type(x) is float and x.is_integer() and 0 <= x <= 2**31}
            if variant.startswith("lnum")
            else set()
        )
        self.ups = (
            [self._binding(name) for name in ups]
            if variant.startswith("lnum") or (version == "5.1" and variant == "standard")
            else ups
        )
        self.outer_names: set[str] = set()
        self.child = child
        self.code = ssa.cfg.code
        self.captured: set[int] = set()
        self.constant_captures: set[str] = set()
        self.mutable_captures: set[str] = set()
        self.reference_bindings: set[str] = set()
        self.cells: dict[int, str] = {}
        capture_names: dict[int, set[str]] = {}
        self.targets = set()
        self.skip: set[int] = set(ssa.cfg.bindings)
        self.open_values: tuple[int, Expr] | None = None
        self.open_start = -1
        self.delayed_vararg = -1
        self.pending_results: str | None = None
        self.helper: str | None = None
        self.padding_helper: str | None = None
        self.shared: dict[int, Expr] = {}
        self.shared_definitions: list[Statement] = []
        self.snapshot_locals = 0
        self.wrapped_children: set[int] = set()
        self.recursive_sites: set[int] = set()
        self.excess_iterators: dict[int, int] = {}
        self.pc = 0
        self.vararg_name = version == "5.5" and (
            bool(p.flags & 2) or any(i.name == "GETVARG" for i in self.code)
        )
        if self.vararg_name and p.params >= p.stack:
            self.fail("missing named vararg slot")
        # Above the normal spill threshold every temporary already lives
        # in a private table. Put helpers there too, leaving local slots
        # for the parameters. At the 200-local limit reuse an unused
        # formal, or save the last argument in the table before replacing it.
        self.compact = p.params >= 155 and not p.stack_version and not names.wide_constructor
        self.auxiliary_table = False
        self.spill_parameter: int | None = None
        implicit = (
            (version == "5.5" and bool(p.flags & 3))
            or (version == "5.1" and bool(p.flags & 1))
            or (version == "5.0" and bool(p.flags))
        )
        # A numeric or generic loop reserves hidden control slots in
        # addition to its visible variables. Account for their frame too.
        if (
            self.compact
            and (p.stack >= 200 or p.params + int(implicit) >= 200)
            and not (
                variant == "luau-ir"
                and p.params == p.stack
                and not any(
                    i.name in ("SETLIST", "CLOSURE", "CLOSE", "FORPREP", "TFORLOOP")
                    for i in self.code
                )
            )
        ):
            touched = {r for e in ssa.cfg.effects for r in (*e.reads, *e.writes)}
            self.spill_parameter = next(
                (r for r in reversed(range(p.params)) if r not in touched), p.params - 1
            )
            names.spill = names.params[self.spill_parameter]
        first_capture: dict[int, int] = {}
        live_captures: set[int] = set()
        after_exit = False
        dead_resource = False
        for i in self.code:
            dead = ssa.cfg.owner[i.pc] not in ssa.cfg.idom
            if not dead:
                dead_resource = False
                after_exit = i.name in RETURNS or (
                    i.name == "JMP" and i.target is not None and i.target <= i.pc
                )
            # A jump may leave an unused Boolean materializer behind.
            # A source block skipped by a forward goto or break can also
            # contain real Boolean definitions with their own readers.
            if dead and i.name == "TBC":
                dead_resource = True
            if dead and i.name == "CLOSE" and not dead_resource:
                self.skip.add(i.pc)
            if (
                dead
                and i.semantic == "LOADBOOL"
                and not after_exit
                and not any(ssa.uses.get(v) for v in ssa.writes[i.pc].values())
            ):
                self.skip.add(i.pc)
            if (
                i.name == "JMP"
                and ssa.cfg.owner[i.pc] not in ssa.cfg.idom
                and (
                    i.target == i.pc + 1
                    or (
                        i.pc
                        and self.code[i.pc - 1].name == "JMP"
                        and self.code[i.pc - 1].target == i.target
                    )
                )
            ):
                self.skip.add(i.pc)
            if i.name == "CLOSURE":
                # An optimized self-assignment or dead store can disappear
                # while its REF capture remains. Nested functions must not
                # silently become eligible for constant closure sharing.
                if variant == "luau-ir" and p.children[i.bx].children:
                    for pos, uv in enumerate(captures(p, self.code, i)):
                        if (
                            uv.instack
                            and uv.index is not None
                            and pos not in p.value_captures.get(i.pc, ())
                        ):
                            self.reference_bindings.add(names.capture(i.pc, uv.index))
                for reg in ssa.cfg.effects[i.pc].reads:
                    self.captured.add(reg)
                    if not dead:
                        live_captures.add(reg)
                    if not p.stack_version and variant != "luau-ir":
                        first_capture.setdefault(reg, i.pc)
                    source = names.at(i.pc, reg) if p.stack_version else names.capture(i.pc, reg)
                    capture_names.setdefault(reg, set()).add(source)
            if i.target is not None:
                self.targets.add(i.target)
        # Closed register slots can be reused while the older binding is still live.
        # An escaping closure retains the cell that was active when it was created.
        jumps_back = [
            (i.target, i.pc)
            for i in self.code
            if i.name == "JMP"
            and i.target is not None
            and i.target <= i.pc
            and not (self.v <= "5.1" and i.pc and self.code[i.pc - 1].name == "TFORLOOP")
        ]
        self.reset_slots: dict[int, int] | None = None
        visible: list[int] = []
        if self.captured and not p.stack_version and variant != "luau-ir":
            self.reset_slots, visible = bindings.open_bindings(ssa)
        closed_mask = 0
        if self.reset_slots is not None:
            for mask in self.reset_slots.values():
                closed_mask |= mask
        # Expressions with many results or arguments need a contiguous
        # temporary range at the top of the compiler's register frame.
        width = max((i.b for i in self.code if i.name in ("CALL", "TAILCALL", "RETURN")), default=0)
        threshold = (
            # At most 199 local slots, leaving the last one for the spill
            # table if a large expression still needs out-of-line storage.
            min(p.stack, 199)
            if names.module_frame
            else min(155, max(0, 225 - width - names.extra_slots))
        )
        # After a spill, distinct names for a reused slot would both emit
        # slots[reg]. Only split lifetimes when each binding gets a local.
        separate: set[int] = set()
        # PUC terminal closes rarely need new names unless a loop
        # carries mutations. LuaJIT can retain a UCLO after a return
        # when another arm immediately reuses the captured slot.
        if (
            self.reset_slots
            and (
                closed_mask
                or jumps_back
                or variant == "normalized"
                or (
                    version == "5.1"
                    and infer_closed_captures
                    and any(
                        pc > 0
                        and self.code[pc - 1].name == "RETURN"
                        and ssa.cfg.owner[pc] not in ssa.cfg.idom
                        for pc in self.reset_slots
                    )
                )
            )
            and not p.locals
            and not self.compact
            and p.stack <= threshold
        ):
            separate = bindings.separate_captures(
                ssa, names, self.reset_slots, visible, capture_names
            )
            puc51 = version == "5.1" and (variant == "standard" or variant.startswith("lnum"))
            if version >= "5.1":
                separate.update(
                    bindings.iterator_captures(
                        ssa,
                        names,
                        self.reset_slots,
                        visible,
                        capture_names,
                        split_reused=puc51,
                        jit_reused=variant == "normalized" and infer_loop_captures,
                    )
                )
                separate.update(
                    bindings.isolated_captures(
                        ssa,
                        names,
                        self.reset_slots,
                        visible,
                        capture_names,
                        infer_recursive_siblings=infer_recursive_siblings and version == "5.1",
                    )
                )
            if variant == "normalized":
                separate.update(
                    bindings.closed_jit_values(
                        ssa,
                        names,
                        self.reset_slots,
                        visible,
                        capture_names,
                        separate,
                        min(145, threshold),
                    )
                )
            if version >= "5.1" and not p.stack_version and variant != "luau-ir":
                separate.update(
                    bindings.closed_intervals(
                        ssa,
                        names,
                        visible,
                        capture_names,
                        separate,
                        p.params,
                        # A LuaJIT UCLO with a backward displacement
                        # normalizes to the same close and latch pair.
                        infer_loop_captures=infer_loop_captures
                        and (puc51 or variant == "normalized"),
                        terminal_captures=puc51,
                        infer_closed_captures=infer_closed_captures,
                        jit_closes=self.reset_slots if variant == "normalized" else None,
                    )
                )
            if variant == "normalized" and infer_closed_captures:
                separate.update(
                    bindings.jit_reused_tables(
                        ssa, p, names, visible, capture_names, separate, min(145, threshold)
                    )
                )
        self.repeat_resources: dict[int, str] = {}
        if (
            version in ("5.4", "5.5")
            and self.reset_slots
            and jumps_back
            and not self.compact
            and p.stack + names.extra_slots <= min(145, threshold)
            and any(op.name == "TBC" for op in self.code)
        ):
            self.repeat_resources = bindings.repeat_resources(
                ssa, names, self.reset_slots, visible, capture_names
            )
            separate.update(self.code[pc].a for pc in self.repeat_resources)
        # A closure created solely in a skipped block cannot escape
        # from a live iteration. Boxing its slot would also change the
        # lifetime of unrelated live bindings in that register.
        self.inactive_captures = (
            self.captured - live_captures
            if version >= "5.1" and not p.stack_version and variant != "luau-ir"
            else set()
        )
        for reg in sorted(self.captured - separate - self.inactive_captures):
            explicit = reg < threshold and all(
                n in names.scopes and not any(a <= names.scopes[n][0] <= b for a, b in jumps_back)
                for n in capture_names[reg]
            )
            closes = (
                bool(closed_mask & (1 << reg))
                if self.reset_slots is not None
                else any(0 <= bindings.close_level(i) <= reg for i in self.code)
            )
            if not explicit and closes:
                label = names.regs[reg]
                # A private cell can retain a recorded name when every
                # use belongs to the same binding. Avoid applying it to
                # later register lifetimes.
                if len(capture_names[reg]) == 1:
                    binding = next(iter(capture_names[reg]))
                    if binding in names.scopes and all(
                        names.at(at, reg, write) == binding
                        for write, access in ((False, ssa.reads), (True, ssa.writes))
                        for at, refs in enumerate(access)
                        if reg in refs
                    ):
                        label = binding
                self.cells[reg] = self.auxiliary(label + "_cell")
        # Additional locals must fit in the source compiler's register
        # frame. Wide functions continue to use the original shared slots.
        self.detached = (
            bindings.reused_values(ssa, visible, self.cells)
            if p.stack + len(self.cells) <= 130
            else set()
        )
        self.volatile = {
            n
            for reg, bindings in capture_names.items()
            if not self.detached or reg not in self.cells
            for n in bindings
        }
        self.volatile.update(f"{c}[{self.index_text(1)}]" for c in self.cells.values())
        self.spilled = {
            r
            for r in range(max(p.params + int(self.vararg_name), threshold), p.stack)
            if r not in self.cells
        }
        if self.spill_parameter is not None and self.spill_parameter in touched:
            self.spilled.add(self.spill_parameter)
        # Capturing the original select or error can add upvalues to a
        # closure at its VM's limit. Group some stable parent bindings in
        # one table, never slots that can be closed and reused.
        cap = 32 if version == "5.0" else 60 if version == "5.1" else 255
        if variant == "luau-ir":
            cap = 200
        if any(len(child.upvalues) >= cap - 1 for child in p.children):
            closed = min(
                (bindings.close_level(i) for i in self.code if bindings.close_level(i) >= 0),
                default=p.stack,
            )
            for ins in self.code:
                if ins.name != "CLOSURE" or len(p.children[ins.bx].upvalues) < cap - 1:
                    continue
                candidates = [
                    reg
                    for reg in ssa.cfg.effects[ins.pc].reads
                    if reg < closed and not (implicit and reg == p.params)
                ]
                if len(candidates) > 1:
                    # Prefer locals, which already have explicit initializers.
                    # Stable parameters can share the same table when needed.
                    candidates.sort(key=lambda reg: reg < p.params)
                    self.spilled.update(candidates[:3])
        if p.stack_version:
            # Historical %name captures require a real lexical slot.
            self.spilled.difference_update(self.captured)
        self.volatile.update(
            f"{names.spill}[{self.index_text(r)}]" for r in self.spilled & self.captured
        )
        retained = set(names.scopes)
        if variant == "luau-ir" and p.params + width > 255:
            # A contiguous return can read the formal slots in place.
            # Folding an earlier parameter assignment into that list
            # can force the compiler to allocate a second full frame.
            retained.update(names.params[: p.params])
            retained.update(names.regs[: p.params])
        if variant == "luau-ir" and not p.locals:
            # Luau folds immutable locals, including constant operands of
            # concatenation and conditions. Retain an actual reassignment
            # when a stripped slot is initialized and updated in place.
            initial = set()
            for op in self.code:
                if op.a in initial and (
                    op.semantic in BINARY
                    or op.name in UNARY
                    or op.name in ("CONCAT", "LOADBOOL", "LOADK", "LOADNIL", "MOVE")
                ):
                    self.volatile.add(names.regs[op.a])
                if op.name in ("LOADK", "LOADBOOL", "LOADNIL"):
                    initial.add(op.a)
                elif op.a in ssa.writes[op.pc]:
                    initial.discard(op.a)
                if p.templates.get(op.pc):
                    retained.add(names.regs[op.a])
        self.guidance = Guidance()
        if compiler_profile is not None:
            for match in matches(compiler_profile, p, ssa):
                span = match.span
                # Explicit lifetimes, old captured cells and wide-frame
                # spill slots take precedence over allocation heuristics.
                if any(
                    r in self.captured
                    or (r in self.spilled and match.rule.bound > 0)
                    or names.at(pc, r, True) in retained
                    for pc, r in zip(span.definitions, span.registers, strict=True)
                ):
                    continue
                self.guidance.add(match)
        # Earlier values can use the same slot as a later capture. A
        # backward edge can carry an open binding to an earlier instruction.
        # Walk edges in reverse PC order to include chained back edges.
        if first_capture:
            for src, dest in sorted(
                (
                    (b.stop - 1, d)
                    for b in ssa.cfg.blocks.values()
                    for d in b.successors
                    if d <= b.start
                ),
                reverse=True,
            ):
                for reg, cutoff in first_capture.items():
                    if dest < cutoff <= src:
                        first_capture[reg] = dest
        self.folder = Folder(
            ssa,
            names,
            self.volatile,
            retained,
            self.targets,
            stack_version=p.stack_version,
            jit=p if variant == "normalized" else None,
            delayed_method=variant == "luau-ir",
            first_capture=first_capture,
            visible=visible,
            guidance=self.guidance,
            infer_order=compiler_profile is not None,
        )
        if self.folder.register_windows:
            # Formal slots remain bound for the entire function even
            # without debug symbols. Copies back to them are assignments.
            self.folder.local_names.update(names.params[: p.params])
        self.nil_slots: set[str] = set()
        self.entry_slots: list[str] = []
        if self.folder.paired_tests and not self.folder.jit:
            # PUC 5.1 omits some initial nil loads. Registers skipped
            # beneath a new allocation must not move into a nested arm.
            high = p.params + int(bool(p.flags & 1))
            first_write = True
            for op, effect in zip(self.code, ssa.cfg.effects, strict=True):
                if (
                    op.name == "FORPREP"
                    and (target := op.target) is not None
                    and op.pc < target < len(self.code)
                    and self.code[target].name == "FORLOOP"
                    and self.code[target].a == op.a
                    and op.a + 3 <= high
                ):
                    # The first FORLOOP assigns the visible index
                    # before entering the body, even if it is unused.
                    high = max(high, op.a + 4)
                if (
                    op.name == "JMP"
                    and (target := op.target) is not None
                    and op.pc < target < len(self.code) - 1
                    and (iterator := self.code[target]).name == "TFORLOOP"
                    and self.code[target + 1].name == "JMP"
                    and self.code[target + 1].target == op.pc + 1
                    and iterator.a + 3 <= high
                ):
                    # The initial jump executes TFORLOOP before the body.
                    # Its result slots are already initialized, even though
                    # their writes occur after the body in the listing.
                    high = max(high, iterator.a + 3 + iterator.c)
                if effect.writes:
                    low = min(effect.writes)
                    for slot in range(high, low):
                        # A declaration such as "local x,y = nil,0" can
                        # start both debug scopes after y's initializer.
                        # Use the name of the incoming nil version either way.
                        # A proposed display name may have replaced
                        # the scratch register after Names was built.
                        name = names.values.get((slot, 0), names.regs[slot])
                        self.nil_slots.add(name)
                        if first_write:
                            self.entry_slots.append(name)
                    if op.pc == 0 and op.name == "LOADNIL" and op.a >= high:
                        # luaK_nil omits initial loads above the active
                        # locals. A physical LOADNIL at entry therefore
                        # clears an existing binding, even if captured
                        # only later. Declare it before the assignment.
                        for reg in range(op.a, op.b + 1):
                            label = names.at(0, reg, True)
                            self.nil_slots.add(label)
                            self.entry_slots.append(label)
                            self.folder.local_names.add(label)
                    high = max(high, max(effect.writes) + 1)
                    first_write = False

    def auxiliary(self, preferred: str) -> str:
        label = self.names.allocate(preferred)
        if self.compact:
            self.auxiliary_table = True
            return f"{self.names.spill}.{label}"
        return label

    def index_text(self, n: int) -> str:
        if n == 0 and self.negative_zero:
            return "-0.0"
        return f"{n}.0" if n in self.float_indices else str(n)

    def _binding(self, name: str) -> str:
        # A closed variable or spill table can be used in a child with a
        # different numeric constant pool.
        base, bracket, suffix = name.partition("[")
        if bracket and suffix.endswith("]"):
            n = suffix[:-1].removesuffix(".0")
            if n == "-0":
                n = "0"
            if n.isdecimal():
                return f"{base}[{self.index_text(int(n))}]"
        return name

    def fail(self, reason: str, pc: int | None = None) -> NoReturn:
        raise ReconstructionError(f"pc {(self.pc if pc is None else pc) + 1}: {reason}")

    def reg(self, r: int, write: bool = False, *, loop: bool = False) -> Expr:
        if not 0 <= r < self.p.stack:
            self.fail(f"register R{r} outside frame")
        pc = self.pc
        if write and self.code[pc].test_copy:
            pc += 1
        name = self.names.at(pc, r, write)
        if loop:
            name = self.names.starts.get(
                (pc + (2 if self.v == "5.0" and self.code[pc].name == "SUB" else 1), r),
                self.names.regs[r],
            )
        if self.v == "5.0" and (loop or self.names.loop_binding(pc, r)):
            return Expr("reg", name, reg=r, pc=self.pc)
        if r in self.cells:
            use = (self.ssa.writes if write else self.ssa.reads)[pc].get(r)
            if loop or use is None or use not in self.detached:
                name = f"{self.cells[r]}[{self.index_text(1)}]"
        elif r in self.spilled:
            name = f"{self.names.spill}[{self.index_text(r)}]"
        return Expr("reg", name, reg=r, pc=self.pc)

    def const(self, idx: int) -> Expr:
        if not 0 <= idx < len(self.p.constants):
            self.fail(f"invalid constant K{idx}")
        if idx in self.p.extended_literals:
            return Expr("literal", self.p.extended_literals[idx])
        value = self.p.constants[idx]
        if self.p.stack_version and self.p.stack_version < "3.1" and isinstance(value, bytes):
            from ..stack.source import early_string

            return Expr("literal", early_string(value))
        if (
            self.p.stack_version in ("3.1", "3.2")
            and isinstance(value, float)
            and not (value.is_integer() and abs(value) <= 65535)
        ):
            from ..stack.numbers import spelling

            return Expr("literal", spelling(value, self.p.stack_version))
        return Expr("literal", literal(value, self.v, self.variant))

    def rk(self, idx: int, constant: bool = False) -> Expr:
        base = 250 if self.v == "5.0" else 256
        if self.v < "5.4" and idx >= base:
            return self.const(idx - base)
        return self.const(idx) if constant else self.reg(idx)

    def field(self, base: Expr, key: Expr) -> Expr:
        if key.kind == "literal" and key.text.startswith('"'):
            name = identifier(key.text[1:-1].encode())
            if name and name != "global":
                if (
                    base.kind == "name"
                    and base.text == "_ENV"
                    and name not in self.names.used
                    and name not in self.outer_names
                ):
                    self.names.chunk.bare_globals.add(name)
                    return Expr("name", name)
                return Expr("field", name, (base,))
        return Expr("index", args=(base, key))

    def up(self, n: int) -> Expr:
        if n >= len(self.ups):
            self.fail(f"invalid upvalue U{n}")
        return Expr("name", self.ups[n])

    def close(self, i: Instruction) -> list[Statement]:
        level = bindings.close_level(i)
        if level < 0:
            return []
        return [
            Statement(
                "assign", i.pc, (Expr("name", name),), (Expr("table", args=(self.reg(reg),)),)
            )
            for reg, name in self.cells.items()
            if reg >= level
            and (self.reset_slots is None or self.reset_slots.get(i.pc, 0) & (1 << reg))
        ]

    def _shared_factory(self, i: Instruction, factory: Expr) -> None:
        """Match Luau's first-use closure cache, including raw capture equality."""
        cache = self.names.chunk.closure_cache[self.p.native_id, i.bx]
        values = self.names.allocate("captured_values")
        result = self.names.allocate("instance")
        child = self.p.children[i.bx]
        recursive = {
            n
            for n, uv in enumerate(captures(self.p, self.code, i))
            if uv.instack and uv.index == i.a
        }
        # A self-reference is bound after creation. Read it from slot
        # zero, never from the previous value of the destination register.
        bound = [f"{values}[{0 if n in recursive else n + 1}]" for n in range(len(child.upvalues))]
        function = self.child(child, bound, self.names.used)
        self.wrapped_children.add(i.bx)

        def line(text: str, kind: str = "raw") -> None:
            value = Expr(kind, text, pc=i.pc)
            self.shared_definitions.append(Statement("raw", i.pc, rhs=(value,)))

        local = "" if self.compact else "local "
        line(f"{local}function {factory.text}({values})")
        # rawequal keeps identity comparisons independent of __eq. A
        # NaN is unequal even to itself. A mismatch must not replace the
        # original cached instance.
        checks = [cache]
        for j, arg in enumerate(bound):
            if j not in recursive:
                same = self.names.chunk.builtin("rawequal")
                checks.append(f"{same}({cache}[{j + 1}], {arg})")
        line(f"  if {' and '.join(checks)} then return {cache}[0] end")
        nested = function.replace("\n", "\n  ")
        line(f"  local {result} = {nested}", "function")
        line(f"  {values}[0] = {result}")
        line(f"  if not {cache} then")
        line(f"    {cache} = {values}")
        line("  end")
        line(f"  return {result}")
        line("end")

    def _shared_use(self, i: Instruction) -> Expr:
        factory = self.shared[i.bx]
        if not self.p.children[i.bx].upvalues:
            return factory
        fields = []
        for n, uv in enumerate(captures(self.p, self.code, i)):
            if uv.index is None:
                self.fail("unbound constant capture")
            if uv.instack and uv.index == i.a:
                continue
            if uv.instack:
                ref = Expr("capture", self.reg(uv.index).text, reg=uv.index, pc=i.pc)
            else:
                ref = self.up(uv.index)
            fields.append(Expr("pair", args=(Expr("literal", str(n + 1)), ref)))
        return Expr("call", args=(factory, Expr("table", args=tuple(fields))))

    def closure(self, i: Instruction) -> Expr:
        bound = []
        references = []
        parameters: dict[str, str] = {}
        recursive = ""
        for pos, u in enumerate(captures(self.p, self.code, i)):
            if u.index is None:
                self.fail("unbound upvalue")
            if not u.instack:
                bound.append(self.up(u.index).text)
            elif self.p.stack_version:
                # %name in a pre-5.0 closure copies the current value.
                # The first operand can share the destination's stack slot.
                if u.index in self.spilled:
                    self.fail("stack capture requires an unspilled local")
                name = self.reg(u.index).text
                references.append(Expr("capture", name, reg=u.index, pc=i.pc))
                bound.append("%" + name)
            elif pos in self.p.value_captures.get(i.pc, ()):
                if u.index == i.a:
                    # VAL of the closure's own destination denotes the new
                    # function, even after a later write reuses that register.
                    recursive = recursive or self.names.allocate("recursive")
                    bound.append(recursive)
                    continue
                if (
                    i.pc in self.guidance.direct
                    and u.index not in self.spilled
                    and u.index not in self.cells
                ):
                    value = self.reg(u.index).text
                    references.append(Expr("capture", value, reg=u.index, pc=i.pc))
                    bound.append(value)
                    self.guidance.record(i.pc, "immutable-capture")
                    continue
                # A parent DUPCLOSURE with nested closures can itself be a
                # shareable top-level binding. A factory parameter would
                # force its child to allocate a fresh function each time.
                if (
                    i.pc in self.p.duplicate_sites
                    and self.p.children[i.bx].children
                    and self.ssa.cfg.owner[i.pc] == 0
                    and not self.ssa.cfg.blocks[0].predecessors
                    and self.p.stack + self.snapshot_locals < 155
                ):
                    label = self.names.allocate("captured_value")
                    snapshot = Expr("name", label)
                    ref = Expr("capture", self.reg(u.index).text, reg=u.index, pc=i.pc)
                    self.folder.output.append(
                        Statement("assign", i.pc, (snapshot,), (ref,), local=True)
                    )
                    self.snapshot_locals += 1
                    bound.append(label)
                    continue
                # VAL observes the current value even if the original register
                # is later reused. The wrapper receives it exactly once.
                value = self.reg(u.index).text
                if value not in parameters:
                    parameters[value] = self.names.allocate(self.names.regs[u.index] + "_value")
                bound.append(parameters[value])
                references.append(Expr("capture", value, reg=u.index, pc=i.pc))
            elif loop := self.names.loop_binding(i.pc, u.index):
                bound.append(loop)
                references.append(Expr("capture", loop, reg=u.index, pc=i.pc))
            elif u.index in self.cells:
                cell = self.cells[u.index]
                if cell not in parameters:
                    parameters[cell] = self.names.allocate(
                        self.names.capture(i.pc, u.index) + "_ref"
                    )
                bound.append(parameters[cell] + "[1]")
            else:
                name = (
                    self.reg(u.index).text
                    if u.index in self.spilled
                    else self.names.capture(i.pc, u.index)
                )
                bound.append(name)
                references.append(Expr("capture", name, reg=u.index, pc=i.pc))
        # A wide Luau closure can read 200 parameters without moving them.
        # Passing those snapshots as individual arguments would need a
        # second contiguous range at the top of a 255-register frame.
        if (
            self.variant == "luau-ir"
            and len(parameters) > 1
            and (len(parameters) + self.p.stack >= 250 or len(parameters) >= 180)
        ):
            name = self.names.allocate("captured_values")
            saved = {alias: f"{name}[{idx}]" for idx, alias in enumerate(parameters.values(), 1)}
            for idx, text in enumerate(bound):
                root, _, suffix = text.partition("[")
                if root in saved:
                    bound[idx] = saved[root] + ("[" + suffix if suffix else "")
            fields = ", ".join(f"[{j}] = {src}" for j, src in enumerate(parameters, 1))
            parameters = {"{" + fields + "}": name}
        function = self.child(self.p.children[i.bx], bound, self.names.used)
        if not parameters and not recursive:
            return Expr("function", function, tuple(references), pc=i.pc)
        if recursive:
            self.recursive_sites.add(i.pc)
            body = f"local function {recursive}" + function.removeprefix("function")
            body += f"\nreturn {recursive}"
        else:
            body = "return " + function
        text = (
            f"(function({', '.join(parameters.values())})\n  "
            + body.replace("\n", "\n  ")
            + f"\nend)({', '.join(parameters)})"
        )
        self.wrapped_children.add(i.bx)
        return Expr("wrapped", text, tuple(references), pc=i.pc)

    def condition(self, i: Instruction) -> Expr:
        """The test for executing the paired JMP, not for skipping over it."""
        n = i.name
        if n in ("TEST", "TESTSET"):
            test = self.reg(i.b if i.test_copy else i.a)
            take = i.k if i.modern else i.c
        else:
            take = i.k if i.modern else i.a
            if not i.modern:
                left, right = self.rk(i.b), self.rk(i.c)
            else:
                left = self.reg(i.a)
                if n.endswith("I"):
                    right = Expr("literal", str(float(i.sb)) if i.c else str(i.sb))
                else:
                    right = self.rk(i.b, n == "EQK")
            symbol = COMPARE[i.semantic]
            if i.pc in self.guidance.reversed and symbol in ("<", "<="):
                # The compiler emitted LT/LE with reversed operands after
                # evaluating the source from left to right. Preserve its test
                # polarity, including in the presence of NaN and tag methods.
                symbol = ">" if symbol == "<" else ">="
                left, right = right, left
                self.guidance.record(i.pc, "restore-comparison")
            # A wrapped predicate also covers its comparison and paired
            # jump, even if both operands were produced on earlier PCs.
            test = Expr("bin", symbol, (left, right), span=(i.pc, i.pc + 1))
        return test if take else invert(test)

    def arithmetic(self, i: Instruction) -> Expr:
        left = self.rk(i.b)
        op = BINARY[i.semantic]
        if i.name in ("SHLI", "SHRI", "ADDI"):
            right = Expr("literal", str(i.sc))
        else:
            right = self.rk(i.c, i.name.endswith("K"))
        if i.modern:
            if i.pc + 1 >= len(self.code) or self.code[i.pc + 1].name not in MM:
                self.fail("missing arithmetic metamethod companion")
            mm = self.code[i.pc + 1]
            self.skip.add(mm.pc)
            # ADDI and SHRI also encode subtractions and left shifts by negated
            # immediates. The MM instruction records the original operation.
            if mm.name == "MMBINI":
                right = Expr("literal", str(mm.sb))
                if mm.c == 7:
                    op = "-"
                elif mm.c == 16:
                    op = "<<"
            if mm.k or i.name == "SHLI":
                left, right = right, left
        return Expr("bin", op, (left, right))

    def regs(
        self, start: int, stop: int, write: bool = False, *, loop: bool = False
    ) -> tuple[Expr, ...]:
        return tuple(self.reg(r, write, loop=loop) for r in range(start, stop))

    def values(self, start: int, count: int) -> tuple[Expr, ...]:
        if count >= 0:
            return self.regs(start, start + count)
        if self.open_values is None or self.open_values[0] < start:
            self.fail("open argument list without preceding open result")
        base, value = self.open_values
        self.open_values = None
        if self.delayed_vararg >= 0:
            self.open_start, self.delayed_vararg = self.delayed_vararg, -1
        return (*self.regs(start, base), value)

    def call(self, i: Instruction) -> Statement | None:
        pc, a, n = i.pc, i.a, i.name
        count = i.count
        if n == "VARARG":
            if not self.p.flags:
                self.fail("vararg instruction in a fixed-arity function")
            expr = Expr("vararg", pc=pc, expand=count != 2)
        else:
            args = (self.reg(a), *self.values(a + 1 + self.p.call_gap, i.b - 1))
            expr = Expr("call", args=args, pc=pc, expand=count != 2 or n == "TAILCALL")
        if n == "TAILCALL":
            last = pc
            if (
                pc + 1 < len(self.code)
                and self.code[pc + 1].name == "RETURN"
                and pc + 1 not in self.targets
            ):
                last = pc + 1
                self.skip.add(last)
            return Statement("return", pc, rhs=(expr,), last=last)
        if count == 0:
            self.open_values = a, expr
            if self.open_start < 0:
                self.open_start = pc
            return None
        if count == 1:
            return None if n == "VARARG" else Statement("call", pc, rhs=(expr,))
        if count > 2 and (self.p.stack_version or self.folder.register_windows):
            assigned = self._stack_results(i, expr, count - 1)
            if assigned:
                return assigned
        return Statement("assign", pc, self.regs(a, a + count - 1, True), (expr,))

    def _stack_results(self, i: Instruction, expr: Expr, count: int) -> Statement | None:
        """Avoid a second set of locals for consecutive reverse stores."""
        moves = self.code[i.pc + 1 : i.pc + 1 + count]
        if len(moves) != count or any(op.pc in self.targets or op.pc in self.skip for op in moves):
            return None
        if self.p.stack_version and len({op.a for op in moves}) != count:
            return None
        after = moves[-1].pc + 1
        if not self.p.stack_version and self.folder.starts_above(i.a, after):
            # A later call above these slots can prove that its caller
            # first saved the results as locals, then assigned fields.
            return None
        written = {op.a for op in moves if op.name == "MOVE"}
        if not self.p.stack_version and (written & self.spilled or written & self.cells.keys()):
            return None

        # Only the VM's own reverse commit order is eligible. Each
        # result must be private and read by its corresponding store.
        # A slot captured later is still private here. The cutoff also
        # accounts for backward edges carrying a capture into this block.
        def exposed(reg: int, pc: int) -> bool:
            return reg in self.captured and pc >= self.folder.first_capture.get(reg, 0)

        for reg, op in enumerate(reversed(moves), i.a):
            if op.name == "MOVE":
                if op.a >= i.a or op.b != reg:
                    return None
            elif self.p.stack_version:
                return None
            elif op.name in ("SETGLOBAL", "SETUPVAL"):
                if op.a != reg:
                    return None
                if op.name == "SETGLOBAL" and not global_identifier(
                    self.p.constants[op.bx], self.variant
                ):
                    return None
                if op.name == "SETUPVAL" and "[" in self.up(op.b).text:
                    return None
            elif op.name in ("SETTABLE", "SETI", "SETFIELD", "SETTABUP"):
                if op.c != reg or (op.modern and op.k):
                    return None
                # Moving an address ahead of a call can change the table
                # or key. Accept only stable locals and literal operands.
                if op.name == "SETTABUP":
                    if self.up(op.a).text != "_ENV" or any(t.name == "SETUPVAL" for t in moves):
                        return None
                for r in self.ssa.cfg.effects[op.pc].reads:
                    if r != reg and (
                        r >= i.a or r in written or exposed(r, op.pc) or r in self.spilled
                    ):
                        return None
                if op.name != "SETTABUP" and op.a >= i.a:
                    return None
                if (
                    op.name == "SETTABLE" or (op.name == "SETTABUP" and not op.modern)
                ) and op.b == reg:
                    return None
            else:
                return None
            if self.p.stack_version:
                continue
            definition = self.ssa.writes[i.pc].get(reg)
            if (
                definition is None
                or self.ssa.uses.get(definition) != [op.pc]
                or exposed(reg, op.pc)
                or reg in self.spilled
                or self.names.at(i.pc, reg, True) in self.names.scopes
                or (i.pc, op.pc) in self.guidance.retain
            ):
                return None
        variables = []
        for op in reversed(moves):
            self.pc = op.pc
            if op.name == "MOVE":
                variables.append(self.reg(op.a, True))
            else:
                store = self.lift(op)
                if store is None or store.kind != "store":
                    self.fail("invalid result store")
                variables.append(store.lhs[0])
            self.skip.add(op.pc)
        self.pc = i.pc
        return Statement("assign", i.pc, tuple(variables), (expr,), last=moves[-1].pc)

    def setlist(self, i: Instruction) -> Statement:
        if self.v == "5.0":
            # Bx is the final zero-based index. The open form consumes top.
            count = (i.bx & 31) + 1 if i.name == "SETLIST" else -1
            base, _ = list_offset(self.p, self.code, i)
            return Statement("setlist", i.pc, (self.reg(i.a),), self.values(i.a + 1, count), base)
        base, last = list_offset(self.p, self.code, i)
        if last > i.pc:
            self.skip.add(last)
        if base < 0:
            self.fail("negative table index")
        items = self.values(self.p.list_starts.get(i.pc, i.a + 1), i.b or -1)
        if self.folder.jit and items and items[-1].expand:
            # The open final field includes the CALL/VARG producer and
            # the TSETM that consumes its dynamic results.
            tail = items[-1]
            start = tail.span[0] if tail.span else tail.pc
            if 0 <= start <= i.pc:
                items = (*items[:-1], replace(tail, span=(start, i.pc)))
        if i.pc in self.p.map_keys:
            keys = self.p.map_keys[i.pc]
            pairs = (
                zip((self.const(idx) for idx in keys), items, strict=True)
                if keys
                else zip(items[::2], items[1::2], strict=True)
            )
            fields = tuple(Expr("pair", args=pair) for pair in pairs)
            return Statement("setmap", i.pc, (self.reg(i.a),), fields, last=last)
        return Statement("setlist", i.pc, (self.reg(i.a),), items, base, last=last)

    def for_loop(self, i: Instruction) -> Statement | None:
        target = i.target
        if target is None:
            return None
        a = i.a
        if i.name == "FORPREP":
            last = target - int(i.modern)
            if last <= i.pc or self.code[last].name != "FORLOOP" or self.code[last].a != a:
                self.fail("unmatched FORPREP")
            if self.p.loop_layout:
                index, limit, step, slot = self.p.loop_layout
                args = tuple(self.reg(a + k) for k in (index, limit, step))
                return Statement("for", i.pc, (self.reg(a + slot, loop=True),), args, last)
            var = a + (2 if self.v == "5.5" else 3)
            return Statement("for", i.pc, (self.reg(var, loop=True),), self.regs(a, a + 3), last)
        call = self.code[target]
        expected = "TFORLOOP" if self.v <= "5.1" else "TFORCALL"
        if call.name != expected or target <= i.pc or target + 1 >= len(self.code):
            return None
        latch = self.code[target + 1]
        if latch.target != i.pc + 1 or latch.name != ("JMP" if self.v <= "5.1" else "TFORLOOP"):
            return None
        self.skip.add(target + 1)
        a = call.a
        if self.v == "5.0":
            # The first visible result is also the next control variable.
            # 5.0 adjusts the expressions to two hidden slots plus all results.
            return Statement(
                "forin",
                i.pc,
                self.regs(a + 2, a + 3 + call.c, loop=True),
                self.regs(a, a + 3 + call.c),
                target,
            )
        if self.p.stack_version == "4.0":
            return Statement(
                "forin", i.pc, self.regs(a + 1, a + 3, loop=True), (self.reg(a),), target
            )
        first = a + (4 if self.v == "5.4" else 3)
        loop = Statement(
            "forin",
            i.pc,
            self.regs(first, first + call.c, loop=True),
            self.regs(a, a + (4 if i.modern else 3)),
            target,
        )
        if self.v <= "5.3" and self.variant not in ("normalized", "luau-ir"):
            self._legacy_iterator(loop, first, target)
        return loop

    def _legacy_iterator(self, loop: Statement, first: int, target: int) -> None:
        """Preserve the excess iterator slots emitted by Lua 5.1 through 5.3.3."""
        pc = loop.pc
        if not pc or pc + 1 >= target or not self.folder.output:
            return
        previous = self.folder.output[-1]
        # Discarded varargs have no standalone statement. A folded table or
        # closure can span several instructions, so use its producing opcode.
        before = self.code[pc - 1]
        varargs = before.name == "VARARG" and before.count == 1
        if not varargs:
            before = self.code[previous.pc]
        if (
            varargs
            or (before.name == "CALL" and before.c == 1)
            or before.name in ("SETTABLE", "SETLIST")
        ):
            last = before.a
        elif previous.kind == "assign" and len(previous.rhs) == 1:
            last = max(self.ssa.writes[previous.pc], default=-1)
        else:
            return
        count = last - first + 1
        reg = first + len(loop.lhs)
        body = self.ssa.cfg.blocks[self.ssa.cfg.owner[pc + 1]]
        if count <= 0 or not any(r in body.live_in for r in range(reg, reg + count)):
            return
        # The first local is read from the original slot while its initializer
        # writes above the surplus slots. Comparisons can precede that write.
        writes = self.ssa.writes
        first_write = next((min(writes[p]) for p in range(pc + 1, target) if writes[p]), -1)
        if first_write != reg + count:
            return
        if varargs:
            extras = (*self.regs(first, last), Expr("vararg", pc=before.pc, expand=True))
        elif pc in self.targets or before.name in ("SETTABLE", "SETLIST"):
            # Keep conditional values and table updates in their original blocks.
            extras = self.regs(first, last + 1)
        else:
            extras = self.regs(first, before.a)
            if before.name == "LOADNIL":
                # A nil range may include part of the control tuple.
                extras += (Expr("literal", "nil"),) * (count - len(extras))
            else:
                extras += previous.rhs
            if before.a >= first:
                self.folder.output.pop()
                loop.start = previous.start
        loop.rhs += extras
        self.excess_iterators[pc] = reg

    def _name_operand(self, op: Instruction) -> Expr:
        """Recover Lua 5.1's omitted initial nil when the next expression reuses the slot."""
        reg = op.a
        if (
            op.pc == 0
            and self.v == "5.1"
            and not self.p.native_pcs
            and reg == self.p.params + int(bool(self.p.flags & 1))
            and (0, reg) not in self.names.starts
            and self.ssa.reads[0].get(reg) == (reg, 0)
            and self.ssa.uses.get((reg, 0)) == [0]
        ):
            if self.folder.return_reuses_slot(reg, 1):
                return Expr("literal", "nil")
            if len(self.code) > 2 and self.ssa.cfg.owner[2] == self.ssa.cfg.owner[0]:
                load, store = self.code[1:3]
                if (
                    (load.name, load.a, load.b) == ("LOADNIL", reg, reg)
                    and store.name in ("SETUPVAL", "SETGLOBAL")
                    and store.a == reg
                    and (v := self.ssa.writes[1].get(reg)) is not None
                    and self.ssa.uses.get(v) == [2]
                ):
                    return Expr("literal", "nil")
        return self.reg(reg)

    def lift(self, i: Instruction) -> Statement | None:
        pc, n, a, b, c = i.pc, i.name, i.a, i.b, i.c
        if pc in self.skip or n == "VARARGPREP":
            return None
        if self.v == "5.0" and n == "SUB" and b == a and c == a + 2 and pc + 1 < len(self.code):
            # The 5.0 compiler emits index = start - step and a jump to
            # FORLOOP. A native numeric for will perform this subtraction.
            jump = self.code[pc + 1]
            target = jump.target
            if (
                jump.name == "JMP"
                and target is not None
                and target > pc + 1
                and self.code[target].name == "FORLOOP"
                and self.code[target].a == a
                and self.code[target].target == pc + 2
            ):
                self.skip.add(pc + 1)
                return Statement(
                    "for", pc, (self.reg(a, loop=True),), self.regs(a, a + 3), target, last=pc + 1
                )
        if n in ("FORPREP", "TFORPREP", "JMP"):
            loop = self.for_loop(i)
            if loop:
                return loop
            if n == "JMP":
                return Statement("jump", pc, dest=i.target, body=self.close(i))
            self.fail(f"unmatched {n}")
        if n in ("FORLOOP", "TFORCALL", "TFORLOOP"):
            if n == "TFORLOOP" and self.v > "5.1":
                return None
            # Generic loops pair the iterator call with a separate back edge.
            return Statement("latch", pc, last=pc if n == "FORLOOP" else pc + 1)
        if n in TESTS:
            if pc + 1 >= len(self.code) or self.code[pc + 1].name != "JMP":
                self.fail("test without jump")
            branch = self.code[pc + 1]
            self.skip.add(pc + 1)
            edge = self.close(branch)
            if i.test_copy:
                edge.insert(0, Statement("assign", pc, (self.reg(a, True),), (self.reg(b),)))
            return Statement(
                "branch",
                pc,
                rhs=(self.condition(i),),
                dest=branch.target,
                body=edge,
                last=branch.pc,
            )
        if n in ("RETURN", "RETURN0", "RETURN1"):
            count = {"RETURN0": 0, "RETURN1": 1}.get(n, b - 1)
            # PUC 5.1 elides initial nil loads in unused frame slots.
            # Preserve recorded bindings and the optional implicit arg table.
            if (
                pc == 0
                and self.v == "5.1"
                and not self.p.native_pcs
                and 0 < count <= 64
                and a >= self.p.params + int(bool(self.p.flags & 1))
                and all((0, r) not in self.names.starts for r in range(a, a + count))
            ):
                return Statement("return", pc, rhs=(Expr("literal", "nil"),) * count)
            values = self.values(a, count)
            if (
                self.v == "5.1"
                and not self.p.native_pcs
                and not self.p.locals
                and a == self.p.params + int(bool(self.p.flags & 1))
                and self.ssa.cfg.owner[pc] == 0
                and self.entry_slots
            ):
                # Initial nil results need no LOADNIL. They occupy the first
                # free slots before the first evaluated result.
                assigned = {reg for writes in self.ssa.writes for reg in writes}
                width = 0
                for value in values:
                    reg = value.reg
                    if (
                        value.kind != "reg"
                        or reg in self.captured
                        or reg in self.spilled
                        or self.ssa.reads[pc].get(reg) != (reg, 0)
                        or self.ssa.uses.get((reg, 0)) != [pc]
                        or reg in assigned
                        or value.text not in self.entry_slots
                    ):
                        break
                    self.entry_slots.remove(value.text)
                    self.nil_slots.discard(value.text)
                    width += 1
                values = (Expr("literal", "nil"),) * width + values[width:]
            return Statement("return", pc, rhs=values)
        if n in ("CALL", "TAILCALL", "VARARG"):
            return self.call(i)
        if n == "CLOSE":
            self.folder.output.append(Statement("boundary", pc))
            self.folder.output.extend(self.close(i))
            return None
        if n == "TBC":
            # The local itself must be fresh inside a repeat, even if
            # a residual goto requires its initializer to be hoisted.
            close_name = self.repeat_resources.get(pc) or self.names.allocate(
                self.reg(a).text.split("[")[0] + "_close"
            )
            return Statement("close", pc, (Expr("name", close_name),), (self.reg(a),))
        if n == "ERRNNIL":
            label = self.p.constants[i.bx - 1] if i.bx else b"?"
            msg = b"global '" + (label if isinstance(label, bytes) else b"?") + b"' already defined"
            test = Expr("bin", "~=", (self.reg(a), Expr("literal", "nil")))
            call = Expr(
                "call",
                args=(
                    Expr("name", self.names.chunk.builtin("error")),
                    Expr("literal", literal(msg, self.v)),
                ),
            )
            return Statement("if", pc, rhs=(test,), body=[Statement("call", pc, rhs=(call,))])
        if n in ("SETLIST", "SETLISTO"):
            return self.setlist(i)
        if n == "SETUPVAL":
            return Statement("store", pc, (self.up(b),), (self._name_operand(i),))
        if n in ("SETTABLE", "SETTABUP", "SETFIELD", "SETI"):
            base = self.up(a) if n == "SETTABUP" else self.reg(a)
            key = (
                Expr("literal", str(b))
                if n == "SETI"
                else self.rk(b, i.modern and n in ("SETFIELD", "SETTABUP"))
            )
            return Statement("store", pc, (self.field(base, key),), (self.rk(c, bool(i.k)),))
        if n == "LOADNIL":
            lhs = self.regs(a, b + 1 if self.v <= "5.1" else a + b + 1, True)
            return Statement("assign", pc, lhs, (Expr("literal", "nil"),))
        last = pc
        if n == "MOVE":
            value = self.reg(b)
        elif n in ("LOADI", "LOADF"):
            value = Expr("literal", str(float(i.sbx)) if n == "LOADF" else str(i.sbx))
        elif n in ("LOADK", "LOADKX"):
            if n == "LOADKX":
                last = pc + 1
                self.skip.add(last)
            value = self.const(i.bx if n == "LOADK" else self.code[pc + 1].ax)
        elif i.semantic == "LOADBOOL":
            val = n == "LOADTRUE" or (n == "LOADBOOL" and b != 0)
            value = Expr("literal", "true" if val else "false")
            if i.target is not None:
                return Statement("assignjump", pc, (self.reg(a, True),), (value,), i.target)
        elif n == "GETUPVAL":
            value = self.up(b)
        elif n in ("GETGLOBAL", "SETGLOBAL"):
            label = self.p.constants[i.bx]
            name = global_identifier(label, self.variant)
            if name:
                value = Expr("name", name)
            elif self.p.stack_version:
                self.fail("global has no historical Lua identifier")
            elif isinstance(label, bytes):
                # A LuaJIT name can include high bytes that are not UTF-8.
                # Resolve the current function's environment, including a
                # per-function setfenv, and keep the table key byte-exact.
                get_env = Expr("name", self.names.chunk.builtin("getfenv"))
                env = Expr("call", args=(get_env, Expr("literal", "1")))
                value = Expr("index", args=(env, self.const(i.bx)))
            else:
                self.fail("Lua 5.1 non-string global name")
            if n == "SETGLOBAL":
                return Statement("store", pc, (value,), (self._name_operand(i),))
        elif n in ("GETTABLE", "GETTABUP", "GETI", "GETFIELD", "GETVARG", "SELF"):
            base = self.up(b) if n == "GETTABUP" else self.reg(b)
            iskey = i.modern and (
                n in ("GETFIELD", "GETTABUP") or (n == "SELF" and (bool(i.k) or self.v == "5.5"))
            )
            key = Expr("literal", str(c)) if n == "GETI" else self.rk(c, iskey)
            value = self.field(base, key)
            if pc in self.guidance.brackets:
                eligible = value.kind == "field"
                if self.p.stack_version and key.kind == "reg":
                    # Early grammar preparation converts a folded string
                    # key to a field after this step. Only an identifier
                    # could actually have been written with dot syntax.
                    window = self.guidance.sites[pc].span
                    load = self.code[window.definitions[-1]]
                    eligible = load.name == "LOADK" and bool(
                        global_identifier(self.p.constants[load.bx], self.variant)
                    )
                if eligible:
                    value = Expr("index", "[]", (base, key))
                    self.guidance.record(pc, "preserve-key")
            if n == "SELF":
                return Statement("self", pc, self.regs(a, a + 2, True), (value, base))
        elif n == "NEWTABLE":
            if i.modern:
                last = pc + 1
                self.skip.add(last)
            fields = []
            next_index = 1
            for template_key, item in self.p.templates.get(pc, ()):
                if item is None:
                    if self.folder.jit and not isinstance(template_key, bytes):
                        # Revision 1 can retain an explicit nil hash key.
                        # It belongs to TDUP, with no following TSET.
                        fields.append(
                            Expr(
                                "pair",
                                args=(
                                    Expr("literal", literal(template_key, self.v)),
                                    Expr("literal", "nil", pc=pc),
                                ),
                            )
                        )
                    continue
                entry = Expr("literal", literal(item, self.v), pc=pc)
                if type(template_key) is int and template_key == next_index:
                    fields.append(entry)
                    next_index += 1
                else:
                    field_name = (
                        identifier(template_key) if isinstance(template_key, bytes) else None
                    )
                    if field_name:
                        fields.append(Expr("pair", field_name, (entry,)))
                    else:
                        fields.append(
                            Expr(
                                "pair", args=(Expr("literal", literal(template_key, self.v)), entry)
                            )
                        )
            value = Expr("table", args=tuple(fields), pc=pc)
        elif n == "CLOSURE":
            value = self._shared_use(i) if i.bx in self.shared else self.closure(i)
            if self.v <= "5.1":
                last += len(self.p.children[i.bx].upvalues)
        elif n in UNARY:
            value = Expr("un", UNARY[n], (self.reg(b),))
        elif n == "CONCAT":
            values = self.regs(a, a + b) if i.modern else self.regs(b, c + 1)
            value = Expr("concat", args=values, pc=pc)
        elif n in STACK_COMPARE:
            value = Expr("bin", STACK_COMPARE[n], (self.rk(b), self.rk(c)))
        elif i.semantic in BINARY:
            value = self.arithmetic(i)
            if i.modern:
                last = pc + 1
        else:
            self.fail(f"unsupported standalone {n}")
        return Statement("assign", pc, (self.reg(a, True),), (value,), last=last)

    def _hold_results(self, i: Instruction) -> None:
        """Keep a Luau producer ahead of a delayed builtin or method lookup."""
        assert self.open_values is not None
        base, value = self.open_values
        if self.variant != "luau-ir" or i.pc in self.targets:
            self.fail("unconsumed open results")

        if not delayed_lookup(self.p, self.code, i.pc, base):
            self.fail("unconsumed open results")
        if self.open_start < 0:
            return
        if value.kind == "vararg":
            # No pack statement is emitted. Attribute GETVARARGS to the
            # eventual consumer even with a NAMECALL or a key load between.
            self.delayed_vararg = self.open_start
        else:
            if not self.pending_results:
                self.pending_results = self.auxiliary("pending_results")
            saved = Expr("name", self.pending_results)
            pack = Expr("name", self.names.chunk.builtin("table.pack"))
            expand = Expr("name", self.names.chunk.builtin("table.unpack"))
            stmt = Statement(
                "assign",
                i.pc - 1,
                (saved,),
                (Expr("call", args=(pack, value)),),
                start=self.open_start,
            )
            self.folder.add(stmt)
            size = Expr("field", "n", (saved,))
            self.open_values = (
                base,
                Expr("call", args=(expand, saved, Expr("literal", "1"), size), expand=True),
            )
        self.open_start = -1

    def run(self) -> list[Statement]:
        # Bind once outside both arms of any branch. At each native use we
        # load the same function value, even if an earlier slot was reused.
        for child, pc in self.p.shared_closures.items():
            self.pc = pc
            name = Expr("name", self.auxiliary("shared_function"))
            self.shared[child] = name
            if self.p.children[child].upvalues:
                self._shared_factory(self.code[pc], name)
                continue
            function = self.closure(self.code[pc])
            self.shared_definitions.append(
                Statement("assign", pc, (name,), (function,), local=not self.compact)
            )
        for i in self.code:
            self.pc = i.pc
            if self.open_values is not None and i.name not in (
                "SETLIST",
                "SETLISTO",
                "CALL",
                "TAILCALL",
                "RETURN",
            ):
                self._hold_results(i)
            stmt = self.lift(i)
            if stmt is None:
                continue
            if self.open_start >= 0:
                if self.open_values is not None:
                    self.fail("open result list used by a fixed-arity instruction")
                stmt.start, self.open_start = self.open_start, -1
            if (
                i.name == "LOADNIL"
                and len(stmt.lhs) > 1
                and (
                    (i.pc == 0 and self.entry_slots)
                    or (
                        self.v >= "5.1"
                        and not self.p.stack_version
                        and not self.folder.delayed_method
                        and i.a < self.p.params
                    )
                )
            ):
                # The compiler coalesces adjacent clears, even across
                # parameters and fresh locals. A parallel assignment
                # would allocate extra temporaries above the locals.
                for slot in stmt.lhs:
                    self.folder.add(replace(stmt, lhs=(slot,)))
            elif (
                self.v == "5.1"
                and i.name == "LOADNIL"
                and 1 < len(stmt.lhs) <= 24
                and not self.p.stack_version
                and not self.folder.delayed_method
                and i.pc + 2 < len(self.code)
                and self.code[i.pc + 1].name == "SETGLOBAL"
                and self.code[i.pc + 1].a == i.b
                and self.code[i.pc + 2].name in ("CLOSURE", "GETGLOBAL", "GETUPVAL")
                and self.code[i.pc + 2].a == i.b
                and self.folder.ssa.cfg.owner[i.pc] == self.folder.ssa.cfg.owner[i.pc + 2]
                and (nil_value := self.folder.ssa.writes[i.pc].get(i.b)) is not None
                and self.folder.ssa.uses.get(nil_value) == [i.pc + 1]
                and nil_value not in self.folder.local_starts
            ):
                # The last clear supplies a global assignment. The next
                # expression reuses that slot above the surviving locals.
                self.folder.add(replace(stmt, lhs=stmt.lhs[:-1]))
                self.folder.add(replace(stmt, lhs=stmt.lhs[-1:]))
            elif i.name == "LOADNIL" and len(stmt.lhs) > 24:
                # A single assignment with 150+ destinations can exhaust Lua's
                # register file when mixed with spill-table writes. Nil loads
                # have no dependent RHS evaluations and can be split safely.
                for pos in range(0, len(stmt.lhs), 24):
                    self.folder.add(
                        Statement("assign", stmt.pc, stmt.lhs[pos : pos + 24], stmt.rhs)
                    )
            else:
                self.folder.add(stmt)
            if not self.folder.jit and i.pc in self.p.templates:
                for key, value in self.p.templates[i.pc]:
                    if value is None:
                        target = self.field(
                            self.reg(i.a, True), Expr("literal", literal(key, self.v))
                        )
                        self.folder.add(
                            Statement("store", i.pc, (target,), (Expr("literal", "nil"),))
                        )
        if self.open_values:
            self.fail("unconsumed open results")
        self.folder.delayed_constructors()
        for stmt in self.folder.output:
            if self.folder.jit and len(stmt.rhs) == 1 and stmt.rhs[0].kind == "table":
                stmt.rhs = (self.folder.complete_table(stmt.pc, stmt.rhs[0]),)
            if (
                stmt.kind == "assign"
                and len(stmt.lhs) > 64
                and len(stmt.rhs) == 1
                and stmt.rhs[0].expand
            ):
                # Evaluate the producer once and index explicitly. This
                # preserves holes, trailing nils, truncation and padding.
                packed = Expr("name", self.names.allocate("results"))
                body = [
                    Statement(
                        "assign",
                        stmt.pc,
                        (packed,),
                        (Expr("table", args=stmt.rhs),),
                        local=True,
                        start=stmt.start,
                        last=stmt.last,
                    )
                ]
                for pos in range(0, len(stmt.lhs), 24):
                    group = stmt.lhs[pos : pos + 24]
                    values = tuple(
                        Expr("index", args=(packed, Expr("literal", self.index_text(index))))
                        for index in range(pos + 1, pos + 1 + len(group))
                    )
                    body.append(Statement("assign", stmt.pc, group, values))
                stmt.kind, stmt.lhs, stmt.rhs, stmt.body = "do", (), (), body
            if stmt.kind == "self":
                # VM SELF saves the receiver before performing the field lookup.
                stmt.lhs, stmt.rhs = stmt.lhs[::-1], stmt.rhs[::-1]
            if stmt.kind in ("self", "store"):
                stmt.kind = "assign"
            if stmt.kind == "setmap":
                # The VM fills a map from the top of the stack down. A
                # parallel assignment commits in this same reverse order.
                stmt.lhs, stmt.rhs = (
                    tuple(self.field(stmt.lhs[0], pair.args[0]) for pair in stmt.rhs),
                    tuple(pair.args[1] for pair in stmt.rhs),
                )
                stmt.kind = "assign"
            if stmt.kind == "setlist":
                if stmt.dest is not None and stmt.rhs and not stmt.rhs[-1].expand:
                    # A fixed-length flush needs no global helper. Assignment
                    # preserves nil holes and commits from right to left.
                    base = stmt.lhs[0]
                    self.folder.fixed_offsets[stmt.pc] = stmt.dest
                    stmt.lhs = tuple(
                        Expr("index", args=(base, Expr("literal", self.index_text(k))))
                        for k in range(stmt.dest + 1, stmt.dest + len(stmt.rhs) + 1)
                    )
                    stmt.kind, stmt.dest = "assign", None
                    continue
                if not self.helper:
                    self.helper = self.auxiliary("append_values")
                # Preserve the decoded width for the later constructor pass.
                # The fallback literal may spell zero as 0.0 or -0.0.
                if stmt.dest is not None:
                    self.folder.open_offsets[stmt.pc] = stmt.dest
                call = Expr(
                    "call",
                    args=(
                        Expr("name", self.helper),
                        stmt.lhs[0],
                        Expr("literal", self.index_text(stmt.dest or 0)),
                        *stmt.rhs,
                    ),
                )
                stmt.kind, stmt.lhs, stmt.rhs, stmt.dest = "call", (), (call,), None
        return self.folder.output
