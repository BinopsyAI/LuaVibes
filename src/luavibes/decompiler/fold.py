"""Local expression reconstruction constrained by SSA uses and evaluation order."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Literal

from ..analysis import SSA, Value
from ..chunk.prototype import Prototype
from ..ir import list_width_55
from ..literals import global_identifier, identifier, literal
from ..opcodes import Instruction
from ..opcodes.tables import BINARY, COMPARE, MM, UNARY
from ..patterns.policy import Guidance
from .ast import Expr, Statement, invert
from .jit_order import LegacyOrder
from .jit_tables import (
    mixed_tnew,
    open_constructor,
    ordered_tail,
    place_constants,
    positional,
    private_arguments,
    template_layout,
)
from .names import Names
from .open_tables import stage_fields


def _before(expr: Expr, target: Expr, volatile: set[str], delayed_method: bool) -> bool:
    """True if no earlier sibling of target can call Lua or observe a mutable value."""
    if expr is target:
        return True
    for index, part in enumerate(expr.args):
        if index and expr.kind == "method" and not delayed_method:
            # Looking up receiver:method can run __index before the first
            # explicit argument, even when the receiver is a stable local.
            return False
        if any(node is target for node in part.walk()):
            if index and expr.kind == "bin" and expr.text in ("and", "or"):
                # A producer evaluated before a test cannot move to a
                # conditional operand that the test may skip entirely.
                return False
            return _before(part, target, volatile, delayed_method)
        if part.kind == "pair" and all(
            x.kind == "literal" or (x.kind == "reg" and x.text not in volatile) for x in part.args
        ):
            continue
        if part.kind != "literal" and not (part.kind == "reg" and part.text not in volatile):
            return False
    return True


def _single_value(producer: Statement) -> Expr:
    """Preserve the origin of one inlined argument or list item when it wraps."""
    value = producer.rhs[0].single()
    pc = value.pc if value.pc >= 0 else producer.pc
    if producer.start != producer.last:
        return replace(value, pc=pc, span=(producer.start, producer.last))
    return value if value.pc >= 0 else replace(value, pc=pc)


def _literal_table(value: Expr) -> bool:
    return value.kind == "table" and all(
        node.kind in ("table", "pair", "literal") for node in value.walk()
    )


def _key(expr: Expr) -> str | None:
    """Comparable string or integer key. Computed keys and numeric aliases may overlap."""
    if expr.text:
        return f'"{expr.text}"'
    key = expr.args[0] if expr.kind == "pair" else expr.args[1]
    if key.kind == "literal" and key.text in ("0.0", "-0.0"):
        # The printer retains the number spelling. Both zero signs
        # and integer zero still denote the same table entry.
        return "0"
    if key.kind == "literal" and (key.text.startswith('"') or key.text.isdecimal()):
        return key.text
    return None


def _record_key(expr: Expr) -> str | None:
    """Compare signed and fractional PUC record keys without changing the literals."""
    key = _key(expr)
    if key is not None or expr.kind != "index":
        return key
    operand = expr.args[1]
    if operand.kind != "literal":
        return None
    text = operand.text
    if text.removeprefix("-").isdecimal():
        return text
    # The printer uses a round-tripping decimal. Integral floats can
    # alias integer keys, even when LNUM keeps their types separate.
    whole, dot, fraction = text.removeprefix("-").partition(".")
    if dot and whole.isdecimal() and fraction.isdecimal():
        return text.removesuffix(".0")
    return None


def _comparison_inputs(op: Instruction) -> tuple[int, int]:
    """5.4 moved the test polarity to k and the operands to A and B."""
    return (op.a, op.b) if op.modern else (op.b, op.c)


def _table_sizes(alloc: Instruction) -> tuple[int | None, int | None]:
    """Return proven array size and hash capacity for a PUC NEWTABLE."""
    if alloc.modern:
        # 5.4+ swaps the size fields, rounds the hash to a power
        # of two and stores high array bits in an EXTRAARG.
        return (None if alloc.k else alloc.c, 1 << (alloc.b - 1) if alloc.b else 0)
    # The older floating-byte encoding is exact for small constructors.
    # A larger hash records the rounded capacity, not the field count.
    h = alloc.c
    return (alloc.b if alloc.b < 16 else None, h if h < 16 else ((h & 7) + 8) << ((h >> 3) - 1))


def _record_minimum(alloc: Instruction) -> int:
    """Smallest hash field count that produces this NEWTABLE encoding."""
    if alloc.modern:
        return 1 + ((1 << (alloc.b - 1)) // 2) if alloc.b else 0
    if alloc.c <= 16:
        return alloc.c
    # The previous floating-byte bucket is the largest smaller count.
    prev = alloc.c - 1
    return (((prev & 7) + 8) << ((prev >> 3) - 1)) + 1


class Folder:
    def __init__(
        self,
        ssa: SSA,
        names: Names,
        captured: set[str],
        local_names: set[str],
        targets: set[int],
        *,
        guidance: Guidance,
        infer_order: bool,
        stack_version: str | None = None,
        jit: Prototype | None = None,
        delayed_method: bool = False,
        first_capture: dict[int, int] | None = None,
        visible: list[int] | None = None,
    ):
        # Luau emits NAMECALL after argument setup. PUC-Lua and LuaJIT
        # look up the method before the arguments, potentially invoking Lua.
        self.delayed_method = delayed_method
        self.guidance = guidance
        self.infer_order = infer_order
        self.order_conflicts = {match.span.pc for match in guidance.conflicts}
        self.stack_version = stack_version
        self.jit = jit
        self.legacy_order: LegacyOrder | None = None
        self.generic_iterators = (
            {site.pc for site in jit.jit_iterator_inputs if site.instack and not site.specialized}
            if jit
            else set()
        )
        self.immutable_slots = (
            {
                uv.index
                for child in jit.children
                for uv in child.upvalues
                if uv.instack and uv.kind == 1 and uv.index is not None
            }
            - {
                uv.index
                for child in jit.children
                for uv in child.upvalues
                if uv.instack and not uv.kind and uv.index is not None
            }
            if jit
            else set()
        )
        # Lua 5.1 and normalized LuaJIT use a paired JMP for TESTSET,
        # without the implicit close action of a Lua 5.2/5.3 jump.
        self.paired_tests = bool(
            not stack_version
            and not delayed_method
            and ssa.cfg.code
            and ssa.cfg.code[0].version == "5.1"
        )
        # The later register machines use the same consecutive argument
        # windows. Exclude any close-bearing control flow from these joins.
        self.register_windows = self.paired_tests or bool(
            not stack_version
            and not delayed_method
            and ssa.cfg.code
            and ssa.cfg.code[0].version in ("5.2", "5.3", "5.4", "5.5")
            and not any(
                (op.name == "TBC" and ssa.cfg.owner[op.pc] in ssa.cfg.idom)
                or (
                    op.name == "CLOSE"
                    and ssa.cfg.owner[op.pc] in ssa.cfg.idom
                    and not (
                        op.pc
                        and ssa.cfg.code[op.pc - 1].name == "TFORLOOP"
                        and (not visible or not (visible[op.pc] >> op.a))
                    )
                )
                or (
                    op.name == "JMP"
                    and op.version in ("5.2", "5.3")
                    and op.a
                    and ssa.cfg.owner[op.pc] in ssa.cfg.idom
                )
                for op in ssa.cfg.code
            )
        )
        # In 5.4+ the implicit final return starts at the first free
        # register, even if the printer hides the operands of RETURN0.
        end = ssa.cfg.code[-1] if ssa.cfg.code else None
        self.final_slots = (
            end.a
            if end and end.modern and end.name in ("RETURN0", "RETURN") and end.b == 1
            else None
        )
        self.string_templates = (
            {
                pc
                for pc, fields in jit.templates.items()
                if all(isinstance(k, bytes) and v is not None for k, v in fields)
            }
            if jit
            else set()
        )
        self.local_starts = {v: pc for (pc, _), v in ssa.entries.items()}
        self.reserved_keys = (
            {
                pc: {literal(k, "5.1"): k for k, v in fields if isinstance(k, bytes) and v is None}
                for pc, fields in jit.templates.items()
            }
            if jit
            else {}
        )
        self.ssa = ssa
        self.names = names
        self.captured = captured
        self.first_capture = first_capture or {}
        self.visible = visible or []
        self.local_names = local_names
        self.targets = targets
        self.output: list[Statement] = []
        self.earlier_locals: set[str] = set()
        self.global_prefix = 0
        self.consumed: set[tuple[int, int]] = set()
        self.table_keys: dict[int, set[str | None]] = {}
        self.computed_key_prefixes: set[int] = set()
        self.template_run_ends: dict[int, int] = {}
        self.delayed_tables: dict[int, tuple[int, ...]] = {}
        self.open_offsets: dict[int, int] = {}
        self.fixed_offsets: dict[int, int] = {}
        self.retained_slots: set[tuple[int, int]] = set()
        self.list_sizes: dict[int, int] = {}
        self.falsy_tests: list[int] = []
        self._constant_first_use: dict[int, int] | None = None
        self._upvalue_first_use: dict[int, int] | None = None
        self.published_values: set[int] = set()
        self._recursive_inputs: Counter[tuple[Value, int]] | None = None
        self.private_arguments = private_arguments(jit, ssa, self._private_fill) if jit else set()
        self.record_fields: set[int] = set()
        self.mixed_child_fields: set[int] = set()

    def _recursive_uses(self) -> Counter[tuple[Value, int]]:
        """Identify phi edges feeding only a closure's self-reference."""
        if self._recursive_inputs is None:
            self._recursive_inputs = Counter()
            for group in self.ssa.phis.values():
                for reg, phi in group.items():
                    users = self.ssa.uses.get(phi.value, ())
                    if len(users) != 1 or phi.value in self.local_starts:
                        continue
                    use = self.ssa.cfg.code[users[0]]
                    if (
                        use.name == "CLOSURE"
                        and use.a == reg
                        and self.ssa.reads[use.pc].get(reg) == phi.value
                    ):
                        for pred, value in phi.incoming.items():
                            if pred < 0:
                                continue  # the synthetic function entry has no instruction
                            at = self.ssa.cfg.blocks[pred].stop - 1
                            self._recursive_inputs[value, at] += 1
        return self._recursive_inputs

    def observed(self, ref: Expr, pc: int) -> bool:
        """Could a closure already see writes to this named slot?"""
        return ref.text in self.captured and pc >= self.first_capture.get(ref.reg, 0)

    def _single_use(self, prev: Statement, reg: int, target: Expr) -> bool:
        value = self.ssa.writes[prev.pc].get(reg)
        # A capture is a binding, not a replaceable expression in the child.
        # Its displayed name can differ from the slot name after spilling.
        if target.kind != "reg" or value is None or target.pc < 0:
            return False
        if self.observed(target, target.pc):
            # A closed upvalue keeps the previous cell. Reusing the
            # register for a single-use temporary is safe within one
            # straight-line block if the write and read are both private.
            if (
                not self.visible
                or self.ssa.cfg.owner[prev.pc] != self.ssa.cfg.owner[target.pc]
                or (self.visible[prev.pc] | self.visible[target.pc]) & (1 << reg)
                or target.pc <= prev.pc
            ):
                return False
        if self.ssa.reads[target.pc].get(reg) != value:
            return False
        # A predecessor's final instruction and a phi input on the outgoing
        # edge can share a PC. They are two uses even at the same address.
        remaining = [pc for pc in self.ssa.uses.get(value, []) if (pc, reg) not in self.consumed]
        if self.register_windows and len(remaining) > 1 and reg in self.first_capture:
            # A recursive closure captures the value it has just written
            # to its destination, not the expression that occupied it before.
            remaining = [
                pc
                for pc in remaining
                if pc == target.pc
                or self.ssa.cfg.code[pc].name != "CLOSURE"
                or self.ssa.cfg.code[pc].a != reg
            ]
            if len(remaining) > 1 and target.pc in remaining:
                # Even a recursive local declared after an if can make
                # the old slot look live on both incoming paths. Count
                # only edge uses, preserving any read at that same PC.
                edges = self._recursive_uses()
                if sum(edges[value, pc] for pc in set(remaining)) == len(remaining) - 1:
                    return True
        if remaining == [target.pc]:
            return True
        # Control registers also feed the internal loop latch. Lua's native
        # for statement owns those reads after the control expressions run.
        code = self.ssa.cfg.code
        if code[target.pc].name in ("FORPREP", "TFORPREP") and target.pc in remaining:
            return all(
                pc == target.pc or code[pc].name in ("FORLOOP", "TFORCALL", "TFORLOOP")
                for pc in remaining
            )
        return False

    def first_upvalue_uses(self) -> dict[int, int]:
        if self._upvalue_first_use is None:
            self._upvalue_first_use = {}
            for pc, effect in enumerate(self.ssa.cfg.effects):
                for uv in effect.upvalues:
                    self._upvalue_first_use.setdefault(uv, pc)
        return self._upvalue_first_use

    def _upvalue_write_order(self, prev: Statement, op: Instruction) -> bool | None:
        # The parser resolves a destination before its RHS. In
        # x = y.read(), x can be the first capture even though the
        # first executable access loads y. A saved result reverses
        # this order. Only newly introduced upvalues are evidence.
        if not self.infer_order:
            return None
        first = self.first_upvalue_uses()
        if first.get(op.b) != op.pc:
            if self.jit and (direct := self._jit_self_upvalue_call(prev, op, first)) is not None:
                return direct
            code = self.ssa.cfg.code
            if (
                self.jit
                and not prev.local
                and prev.rhs[0].kind == "bin"
                and prev.rhs[0].text in ("and", "or")
                and 0 <= prev.start < first.get(op.b, -1) <= prev.last == op.pc - 1
                and op.a not in self.first_capture
                and (tail := code[prev.last]).name == "GETUPVAL"
                and (tail.a, tail.b) == (op.a, op.b)
                and (phi := self.ssa.phis.get(op.pc, {}).get(op.a)) is not None
                and self.ssa.uses.get(phi.value) == [op.pc]
                and self.ssa.private_join(phi, prev.start, op.pc)
            ):
                # An assignment such as x = ready and convert(x) or x
                # resolves x before the other captures. With an explicit
                # local, the callee would be numbered before x.
                for load in code[prev.start : first[op.b]]:
                    if load.name == "GETUPVAL" and first.get(load.b) == load.pc:
                        return op.b < load.b
            if (
                self.paired_tests
                and not self.jit
                and 0 <= prev.start < first.get(op.b, -1) <= prev.last
                and prev.rhs[0].kind == "bin"
                and prev.rhs[0].text in ("and", "or")
                and (load := code[prev.start]).name == "GETUPVAL"
                and load.a == op.a
                and op.b < load.b
                and first.get(load.b) == load.pc
                and code[prev.start + 1].name == "TEST"
                and code[prev.start + 1].a == op.a
                and code[first[op.b]].name == "GETUPVAL"
                and op.a in self.ssa.phis.get(op.pc, {})
            ):
                # A later operand of this same short circuit reads the
                # destination. Its earlier capture number came from the LHS.
                return True
            return None
        keys = [uv for uv, at in first.items() if prev.start <= at <= prev.last and uv != op.b]
        return op.b < min(keys) if keys else None

    def _jit_self_upvalue_call(
        self, prev: Statement, store: Instruction, first: dict[int, int]
    ) -> bool | None:
        """Use an upvalue callee and a later argument to distinguish the LHS."""
        assert self.jit is not None
        ssa = self.ssa
        cfg = ssa.cfg
        code = cfg.code
        base = store.a
        dest_read = first.get(store.b, -1)
        if (
            prev.local
            or prev.rhs[0].kind not in ("call", "method")
            or not 0 <= prev.start < dest_read < prev.pc == prev.last == store.pc - 1
            or not cfg.dominates(cfg.owner[prev.start], cfg.owner[store.pc])
            or base in self.first_capture
            or (self.visible and self.visible[store.pc] & (1 << base))
        ):
            return None
        callee, call, read = code[prev.start], code[prev.pc], code[dest_read]
        if (
            (callee.name, callee.a) != ("GETUPVAL", base)
            or first.get(callee.b) != callee.pc
            or (call.name, call.a, call.c) != ("CALL", base, 2)
            or read.name != "GETUPVAL"
            or (result := ssa.writes[call.pc].get(base)) is None
            or ssa.uses.get(result) != [store.pc]
        ):
            return None

        # Follow the private callee slot through fixed field lookups.
        # Its final value must already be in place before the first read
        # of the destination. A nested argument can span several words,
        # branch, or supply an open list to CALLM.
        source = callee
        method = prev.rhs[0].kind == "method"
        while True:
            value = ssa.writes[source.pc].get(base)
            if value is None:
                return None
            uses = ssa.uses.get(value, [])
            if uses == [call.pc]:
                if method or ssa.reads[call.pc].get(base) != value:
                    return None
                break
            if method and len(uses) == 2 and self.method_base(uses[0]) == base:
                # A method also copies its receiver to the first argument.
                slot = code[uses[0]].a
                receiver = ssa.writes[uses[0]].get(slot)
                if (
                    uses[1] != uses[0] + 1
                    or receiver is None
                    or ssa.reads[call.pc].get(slot) != receiver
                    or ssa.uses.get(receiver) != [call.pc]
                ):
                    return None
                method = False
            elif len(uses) != 1:
                return None
            field = code[uses[-1]]
            if (
                not source.pc < field.pc < dest_read
                or field.name != "GETTABLE"
                or field.a != base
                or field.b != base
                or field.c < field.rk_base
                or ssa.reads[field.pc].get(base) != value
            ):
                return None
            source = field

        # A temporary introduces the fresh callee first. A smaller
        # destination descriptor must have been introduced by the LHS.
        return store.b < callee.b

    def _literal_return(self, reg: int, after: int) -> bool:
        """A fresh constant followed by RET1 reclaims LuaJIT's lowest scratch slot."""
        cfg = self.ssa.cfg
        if not self.jit or after <= 0 or after + 1 >= len(cfg.code):
            return False
        load, ret = cfg.code[after : after + 2]
        return (
            load.name == "LOADK"
            and load.a == reg
            and (ret.name, ret.a, ret.b) == ("RETURN", reg, 2)
            and cfg.owner[after - 1] == cfg.owner[after + 1]
            and self.jit.native_pcs[ret.pc] == self.jit.native_pcs[load.pc] + 1
        )

    def return_reuses_slot(self, reg: int, after: int) -> bool:
        """Check for a new single-result return value in a released slot."""
        cfg = self.ssa.cfg
        if not self.register_windows or after < 1 or after + 1 >= len(cfg.code):
            return False
        load, ret = cfg.code[after : after + 2]
        return (
            load.name
            in (
                "GETGLOBAL",
                "GETTABUP",
                "GETUPVAL",
                "LOADK",
                "LOADI",
                "LOADF",
                "LOADNIL",
                "LOADBOOL",
                "LOADFALSE",
                "LOADTRUE",
            )
            and load.a == reg
            and load.target is None
            and (ret.name == "RETURN1" or (ret.name == "RETURN" and ret.b == 2))
            and ret.a == reg
            and cfg.owner[after - 1] == cfg.owner[after + 1]
            and reg not in self.ssa.reads[after]
            and (v := self.ssa.writes[after].get(reg)) is not None
            and self.ssa.reads[ret.pc].get(reg) == v
            and self.ssa.uses.get(v) == [ret.pc]
        )

    def _direct_name_write(self, prev: Statement, store: Statement, target: Expr) -> bool:
        """Recognize the scratch slot used to evaluate a bare global or upvalue RHS."""
        if (
            not self.register_windows
            or store.rhs != (target,)
            or self.observed(target, store.pc)
            or prev.last + 1 != store.pc
        ):
            return False
        code = self.ssa.cfg.code
        op = code[store.pc]
        if op.name == "SETTABUP":
            if op.c != target.reg or (op.modern and op.k):
                return False
        elif op.name not in ("SETGLOBAL", "SETUPVAL") or op.a != target.reg:
            return False
        if op.name == "SETUPVAL" and self.infer_order:
            direct = self._upvalue_write_order(prev, op)
            if direct is not None:
                return direct
            first = self.first_upvalue_uses()
            if (
                self.paired_tests
                and not self.jit
                and prev.rhs[0].kind == "bin"
                and prev.start > 0
                and code[prev.start - 1].name == "SETTABLE"
                and code[prev.start - 1].a == op.a
                and (prev.start - 1, op.a) in self.consumed
                and op.pc == prev.last + 1
                and prev.start + 1 == prev.pc == prev.last
                and (read := code[prev.start]).name == "GETUPVAL"
                and (read.a, read.b) == (op.a, op.b)
                and (arithmetic := code[prev.pc]).semantic in BINARY
                and arithmetic.a == arithmetic.b == op.a
                and arithmetic.c >= arithmetic.rk_base
                and op.pc + 1 < len(code)
                and code[op.pc + 1].name == "RETURN"
                and code[op.pc + 1].b == 1
                and self.ssa.cfg.owner[read.pc] == self.ssa.cfg.owner[op.pc]
                and target.text not in self.local_names
                and (prev.pc, op.pc) not in self.retained_slots
            ):
                # A terminal update of the same upvalue uses one
                # private scratch slot for the read and the result.
                return True
            if (
                self.paired_tests
                and not self.jit
                and self._upvalue_arithmetic_window(prev, op, first)
            ):
                return True
            # An assignment can read its destination as a call argument.
            # For a bare upvalue callee and simple arguments, the parser
            # sees the callee before those arguments. A lower-numbered
            # capture first read in an argument was resolved at the LHS.
            callee, call = code[prev.start], code[prev.pc]
            if (
                self.paired_tests
                and not self.jit
                and call.name == "CALL"
                and call.a == op.a
                and call.c == 2
                and callee.name == "GETUPVAL"
                and callee.a == call.a
                and op.b < callee.b
                and first.get(callee.b) == prev.start
                and prev.start < first.get(op.b, store.pc) < prev.pc
                and self.ssa.cfg.owner[prev.start] == self.ssa.cfg.owner[store.pc]
                and all(arg.name in ("GETUPVAL", "MOVE") for arg in code[prev.start + 1 : prev.pc])
            ):
                return True
        if op.name == "SETUPVAL" and prev.rhs[0].kind == "table" and self.jit:
            # A local can hold the replacement table. Require evidence
            # that the same register is already serving a new purpose.
            after = store.pc + 1
            if after + 1 >= len(code) or after in self.targets or after + 1 in self.targets:
                return False
            read, test = code[after : after + 2]
            if read.a != op.a:
                return False
            if self._literal_return(op.a, after):
                return True
            if (
                read.name == "LOADK"
                and after + 3 < len(code)
                and all(
                    (code[after + n].name, code[after + n].a) == ("LOADK", op.a + n) for n in (1, 2)
                )
                and (code[after + 3].name, code[after + 3].a) == ("FORPREP", op.a)
                and self.ssa.cfg.owner[after] == self.ssa.cfg.owner[after + 3]
            ):
                return True
            if read.name == "GETGLOBAL":
                # A fresh GGET at the same level proves the scratch
                # register was released by the upvalue store.
                return True
            if (
                read.name == "GETTABLE"
                and read.b < op.a
                and read.c >= read.rk_base
                and test.name == "GETTABLE"
                and test.a == test.b == op.a
                and test.c >= test.rk_base
                and op.a not in self.ssa.reads[after]
            ):
                # A subsequent field chain starts with a new receiver
                # and uses the old result slot as its scratch register.
                return True
            if read.name == "NEWTABLE":
                return test.name == "SETUPVAL" and test.a == op.a and test.b != op.b
            if read.name != "GETUPVAL":
                return False
            if test.name == "TEST" and test.a == op.a:
                return True
            # Another upvalue can be the table for an immediately
            # following store. Its address must be used only once.
            version = self.ssa.writes[after].get(op.a)
            users = self.ssa.uses.get(version, []) if version else []
            return (
                len(users) == 1
                and users[0] > after
                and code[users[0]].name == "SETTABLE"
                and code[users[0]].a == op.a
                and self.ssa.cfg.owner[after] == self.ssa.cfg.owner[users[0]]
                and users[0] + 1 < len(code)
                and op.a in self.ssa.writes[users[0] + 1]
                and op.a not in self.ssa.reads[users[0] + 1]
            )
        if not self.jit and op.name in ("SETGLOBAL", "SETTABUP"):
            # PUC interns the name on the left before parsing the RHS.
            order = self._field_order(prev, store)
            if order is not None:
                return order == "key"
        # LuaJIT resolves the global name at the store. A following
        # expression starting in the same slot rules out a live local.
        after = store.pc + 1
        if (
            self.paired_tests
            and not self.jit
            and op.name == "SETUPVAL"
            and prev.rhs[0].kind == "table"
            and len(prev.rhs[0].args) == 1
            and prev.rhs[0].args[0].expand
            and code[prev.last].name == "SETLIST"
            and code[prev.last].a == target.reg
            and after < len(code)
            and (join := code[after].target if code[after].name == "JMP" else after) is not None
            and after <= join < len(code)
            and join in self.targets
            and code[join].name == "GETGLOBAL"
            and code[join].a == op.a
            and self.ssa.cfg.owner[prev.start] == self.ssa.cfg.owner[store.pc]
            and join in self.ssa.cfg.blocks
            and op.a not in self.ssa.cfg.blocks[join].live_in
        ):
            return True
        if (
            op.name == "SETUPVAL"
            and self.paired_tests
            and not self.jit
            and after + 2 < len(code)
            and after in self.targets
            and prev.rhs[0].kind in ("call", "method")
            and self.ssa.cfg.owner[prev.pc] == self.ssa.cfg.owner[store.pc]
            and (code[prev.pc].name, code[prev.pc].a, code[prev.pc].c) == ("CALL", target.reg, 2)
            and (code[after].name, code[after].a, code[after].b) == ("GETUPVAL", op.a, op.b)
            and (code[after + 1].name, code[after + 1].a) == ("TEST", op.a)
            and code[after + 2].name == "JMP"
        ):
            # A loop head has another predecessor. It reloads the
            # upvalue before the test, without reading the previous call.
            return True
        if after >= len(code) or after in self.targets:
            return False
        if self._testset_reclaims(target.reg, after):
            return True
        if (
            self.jit
            and code[after].name == "TEST"
            and code[after].a < target.reg
            and after + 1 < len(code)
            and code[after + 1].name == "JMP"
        ):
            # A test of a lower local can immediately follow an update.
            # The branch frame proves the RHS slot has been released.
            base = self.jit.jit_jump_bases.get(self.jit.native_pcs[after + 1])
            if base is not None and base <= target.reg:
                return True
        if self.jit and op.name == "SETUPVAL" and self._jit_upvalue_comparison(prev, op, after):
            return True
        if self.method_base(after) == target.reg and code[after].b < target.reg:
            return True
        if self.jit and code[after].name == "JMP" and (dest := code[after].target) is not None:
            # A plain forward jump ending this arm records the first
            # free slot after the global assignment.
            return (
                after < dest
                and self.jit.jit_jump_bases.get(self.jit.native_pcs[after]) == target.reg
            )
        return self.reclaimed(target.reg, after)

    def _jit_upvalue_comparison(self, prev: Statement, store: Instruction, after: int) -> bool:
        """Check whether a comparison jump releases the arithmetic result slot."""
        assert self.jit is not None
        cfg = self.ssa.cfg
        code = cfg.code
        reg = store.a
        if (
            prev.rhs[0].kind != "bin"
            or code[prev.pc].semantic not in BINARY
            or after + 1 >= len(code)
            or code[after].semantic not in COMPARE
            or cfg.owner[prev.start] != cfg.owner[after]
            or code[after + 1].name != "JMP"
            or (code[after + 1].target or 0) <= after + 1
            or after + 1 in self.targets
            or any(slot >= reg for slot in cfg.effects[after].reads)
            or self.jit.jit_jump_bases.get(self.jit.native_pcs[after + 1]) != reg
        ):
            return False
        # The jump base is the first free slot after a comparison of
        # lower registers. Folding must also preserve upvalue numbering.
        first = self.first_upvalue_uses()
        return first.get(store.b, store.pc) < prev.start or not any(
            uv < store.b and prev.start <= pc <= prev.last for uv, pc in first.items()
        )

    def released_table_store_slot(self, store: Instruction, reg: int) -> bool:
        """Check the next frame boundary for a released constructor slot."""
        cfg = self.ssa.cfg
        after = store.pc + 1
        if (
            after >= len(cfg.code)
            or after in self.targets
            or cfg.owner[after] != cfg.owner[store.pc]
        ):
            return False
        following = cfg.code[after]
        return (
            following.name == "SELF" and following.a == reg and following.b < reg
        ) or self._returned_store_slot(following, reg)

    def _direct_upvalue_table_write(self, prev: Statement, store: Statement, target: Expr) -> bool:
        """Fold a private constructor into a modern named upvalue field."""
        cfg = self.ssa.cfg
        op = cfg.code[store.pc]
        return (
            self.infer_order
            and op.name == "SETTABUP"
            and op.version in ("5.4", "5.5")
            and not op.k
            and op.c == target.reg
            and store.rhs == (target,)
            and store.lhs[0].args[0].kind == "name"
            and _literal_table(prev.rhs[0])
            and cfg.code[prev.pc].name == "NEWTABLE"
            and prev.last + 1 == store.pc
            and prev.start >= 0
            and cfg.owner[prev.start] == cfg.owner[store.pc]
            and not self.observed(target, store.pc)
            and self._field_order(prev, store) != "value"
            and self.released_table_store_slot(op, target.reg)
        )

    def _direct_upvalue_field_call(self, prev: Statement, store: Statement, target: Expr) -> bool:
        """Fold a field store when the following method lookup reuses the call slot."""
        ssa = self.ssa
        cfg = ssa.cfg
        op = cfg.code[store.pc]
        reg = target.reg
        if (
            not self.infer_order
            or op.version not in ("5.4", "5.5")
            or op.name != "SETTABUP"
            or op.k
            or op.c != reg
            or store.rhs != (target,)
            or store.lhs[0].args[0].kind != "name"
            or "[" in store.lhs[0].args[0].text
            or prev.local
            or prev.rhs[0].kind != "call"
            or not 0 <= prev.start < prev.pc == prev.last == store.pc - 1
            or op.pc + 2 >= len(cfg.code)
            or cfg.owner[prev.start] != cfg.owner[op.pc + 2]
            or self.observed(target, op.pc)
        ):
            return False
        call = cfg.code[prev.pc]
        load, method = cfg.code[op.pc + 1 : op.pc + 3]
        if (
            (call.name, call.a, call.c) != ("CALL", reg, 2)
            or (load.name, load.a, load.b, load.c) != ("GETTABUP", reg, op.a, op.b)
            or (method.name, method.a, method.b) != ("SELF", reg, reg)
            or self._field_order(prev, store) == "value"
        ):
            return False
        # Resolving a newly referenced receiver at the LHS can change
        # upvalue numbering even though SETTABUP reads it after the call.
        first = self.first_upvalue_uses()
        return first.get(op.a, op.pc) < prev.start or not any(
            uv < op.a and prev.start <= pc <= prev.last for uv, pc in first.items()
        )

    def _upvalue_arithmetic_window(
        self, prev: Statement, store: Instruction, first: dict[int, int]
    ) -> bool:
        """Recognize an arithmetic RHS whose slot is reused by a guarded return."""
        ssa = self.ssa
        cfg = ssa.cfg
        code = cfg.code
        reg = store.a
        test_pc = store.pc + 1
        if (
            prev.rhs[0].kind != "bin"
            or code[prev.pc].semantic not in BINARY
            or cfg.owner[prev.start] != cfg.owner[store.pc]
            or reg not in ssa.writes[prev.start]
            or reg in ssa.reads[prev.start]
            or test_pc + 2 >= len(code)
            or cfg.owner[store.pc] != cfg.owner[test_pc]
            # A direct assignment resolves its destination before its RHS.
            or (
                first.get(store.b, store.pc) >= prev.start
                and any(uv < store.b and prev.start <= pc <= prev.last for uv, pc in first.items())
            )
        ):
            return False

        test, jump, early = code[test_pc : test_pc + 3]
        alternate = jump.target
        if (
            (test.name != "TEST" and test.semantic not in COMPARE)
            or any(r >= reg for r in cfg.effects[test.pc].reads)
            or jump.name != "JMP"
            or alternate not in (early.pc + 1, early.pc + 2)
            or early.name != "RETURN"
            or early.b == 0
            or any(r >= reg for r in cfg.effects[early.pc].reads)
        ):
            return False
        branch = cfg.blocks.get(alternate)
        if branch is None or branch.predecessors != [jump.pc] or reg in branch.live_in:
            return False
        if alternate == early.pc + 2:
            skip = code[early.pc + 1]
            if skip.name != "JMP" or skip.target is None or skip.target < branch.stop:
                return False

        # The lower-register return does not reveal the free slot.
        # The other path starts there and returns a new result from it.
        ret = code[branch.stop - 1]
        return (
            ret.name == "RETURN"
            and ret.a == reg
            and ret.b > 1
            and (value := ssa.reads[ret.pc].get(reg)) is not None
            and ssa.uses.get(value) == [ret.pc]
            and code[alternate].a == reg
            and reg in ssa.writes[alternate]
            and reg not in ssa.reads[alternate]
            and all(
                reg not in ssa.writes[pc]
                or (
                    (operand := ssa.reads[pc].get(reg)) is not None
                    and ssa.uses.get(operand) == [pc]
                )
                for pc in range(alternate + 1, ret.pc)
            )
            and (
                not self.visible
                or not any(
                    self.visible[pc] & (1 << reg) for pc in (prev.start, store.pc, alternate)
                )
            )
        )

    def _testset_reclaims(self, reg: int, pc: int) -> bool:
        """The test takes a lower value or initializes the same slot on fall-through."""
        code = self.ssa.cfg.code
        return (
            pc + 2 < len(code)
            and code[pc].name == "TESTSET"
            and code[pc].a == reg
            and code[pc].b < reg
            and code[pc + 1].name == "JMP"
            and reg in self.ssa.writes[pc + 2]
            and reg not in self.ssa.reads[pc + 2]
        )

    def _literal_testset_arm(self, reg: int, branch: Statement) -> bool:
        """Prove a false literal relinquishes its slot to a TESTSET arm."""
        code = self.ssa.cfg.code
        start = branch.last + 1
        if (
            not self.paired_tests
            or code[branch.pc].name != "TEST"
            or code[branch.pc].a != reg
            or code[branch.pc].c != 0
            or branch.last != branch.pc + 1
            or branch.dest is None
            or code[branch.last].target != branch.dest
            or not self._testset_reclaims(reg, start)
            or (join := code[start + 1].target) is None
            or not start + 2 < join <= branch.dest
        ):
            return False
        if self.reclaimed(reg, branch.dest):
            return True
        # The intermediate lookup of a chained field occupies the first
        # free slot. An assignment to a live flag would compute it above
        # that flag, even if the final lookup could write the flag itself.
        if join != start + 4:
            return False
        first, nested = code[start + 2 : join]
        return (
            first.name == nested.name == "GETTABLE"
            and first.a == nested.a == nested.b == reg
            and first.b < reg
        )

    def reclaimed(
        self,
        reg: int,
        pc: int,
        *,
        lower_tables: bool = False,
        guard_transfers: bool = False,
        tested_choice: bool = False,
    ) -> bool:
        """Does the next expression start at this slot, even after lower-slot work?"""
        cfg = self.ssa.cfg
        start = pc
        while pc < len(cfg.code):
            if reg in self.ssa.reads[pc]:
                return False
            if reg in self.ssa.writes[pc]:
                return not tested_choice or self._tested_choice_reclaims(reg, pc)
            op = cfg.code[pc]
            if any(n >= reg for n in (*self.ssa.reads[pc], *self.ssa.writes[pc])):
                return False
            # Follow only the fall-through of plain tests. A copy,
            # closure boundary or another entry ends the evidence.
            if (
                self.paired_tests
                and (op.name == "TEST" or op.semantic in COMPARE)
                and pc + 1 < len(cfg.code)
                and cfg.code[pc + 1].name == "JMP"
                and (cfg.code[pc + 1].target or 0) > pc + 1
            ):
                branch = cfg.code[pc + 1].target
                pc += 2
                if (
                    guard_transfers
                    and branch == pc + 1
                    and (
                        self.jit is None
                        or self.jit.jit_jump_bases.get(self.jit.native_pcs[pc - 1]) == reg
                    )
                    and (
                        (cfg.code[pc].name == "RETURN" and cfg.code[pc].b == 1)
                        or (cfg.code[pc].name == "JMP" and (cfg.code[pc].target or 0) > branch)
                    )
                ):
                    # This arm transfers control without using a slot.
                    # The other arm still shows where the next window starts.
                    pc = branch
            elif lower_tables and op.name == "NEWTABLE":
                # An allocation directly into a lower slot does not use
                # the expression window tracked by this scan.
                pc += 1
            elif op.name in ("SETUPVAL", "SETGLOBAL", "SETTABLE", "GETTABLE", "LOADK", "MOVE"):
                pc += 1
            else:
                return False
            if pc in self.targets and (
                pc not in cfg.blocks
                or any(not start <= p < pc for p in cfg.blocks[pc].predecessors)
            ):
                return False
        return False

    def _tested_choice_reclaims(self, reg: int, pc: int) -> bool:
        """A literal in an operand-valued choice is tested in the free slot."""
        cfg = self.ssa.cfg
        if pc < 2 or pc + 4 >= len(cfg.code) or pc in self.targets:
            return False
        branch, alternate, load, test, done, fallback = cfg.code[pc - 2 : pc + 4]
        if (
            (branch.name != "TEST" and branch.semantic not in COMPARE)
            or (alternate.name, alternate.target) != ("JMP", fallback.pc)
            or (load.name, load.a) != ("LOADK", reg)
            or (test.name, test.a, test.c) != ("TEST", reg, 1)
            or test.pc in self.targets
            or done.pc in self.targets
            or (done.name, done.target) != ("JMP", fallback.pc + 1)
            or set(cfg.blocks[fallback.pc].predecessors) != {alternate.pc, cfg.owner[test.pc]}
            or reg in self.ssa.reads[fallback.pc]
            or (first := self.ssa.writes[pc].get(reg)) is None
            or (last := self.ssa.writes[fallback.pc].get(reg)) is None
            or (phi := self.ssa.phis.get(fallback.pc + 1, {}).get(reg)) is None
        ):
            return False
        # Assigning the choice to an already active local loads the first
        # literal above it and copies via TESTSET. An unrelated overwrite
        # (for example, an assignment inside an if arm) cannot prove reuse.
        return set(phi.incoming.values()) == {first, last} and self.ssa.private_join(
            phi, branch.pc, fallback.pc + 1
        )

    def method_base(self, pc: int) -> int | None:
        """LuaJIT saves a receiver above its method before loading the callee."""
        code = self.ssa.cfg.code
        if self.jit and 0 <= pc < len(code) - 1 and code[pc].name == "MOVE":
            op, lookup = code[pc : pc + 2]
            if (
                lookup.name == "GETTABLE"
                and lookup.b == op.b
                and op.a == lookup.a + self.jit.call_gap + 1
            ):
                return lookup.a
        return None

    def starts_call(self, pc: int, reg: int) -> bool:
        """A fresh function lookup used directly by a call starts its scratch window."""
        ssa = self.ssa
        cfg = ssa.cfg
        if not 0 <= pc < len(cfg.code) or pc in self.targets:
            return False
        load = cfg.code[pc]
        return (
            load.name in ("GETUPVAL", "GETGLOBAL", "GETTABUP")
            and load.a == reg
            and self._direct_callee(pc, reg)
        )

    def _direct_callee(self, pc: int, reg: int) -> bool:
        ssa = self.ssa
        cfg = ssa.cfg
        callee = ssa.writes[pc].get(reg)
        if callee is None or len(users := ssa.uses.get(callee, [])) != 1:
            return False
        call = cfg.code[users[0]]
        return (
            call.name in ("CALL", "TAILCALL")
            and call.a == reg
            and cfg.owner[pc] == cfg.owner[call.pc]
        )

    def starts_above(self, reg: int, pc: int) -> bool:
        """Does the next expression leave an earlier result window allocated?"""
        code = self.ssa.cfg.code
        if pc >= len(code):
            return False
        op = code[pc]
        if op.modern and op.name in ("RETURN0", "RETURN"):
            return op.a > reg
        if (base := self.method_base(pc)) is not None:
            return base > reg
        return min(self.ssa.writes[pc], default=reg) > reg

    def _returned_logical_update(self, prev: Statement, ref: Expr, end: int) -> bool:
        """Recognize a guarded write below the fallback's evaluation window."""
        if not self.paired_tests or not 0 <= prev.start < prev.last - 1 or prev.last + 1 != end:
            return False
        value = prev.rhs[0]
        if value.kind != "bin" or value.text not in ("and", "or"):
            return False
        left = value.args[0]
        reg = ref.reg
        if (left.kind, left.reg, left.text, left.pc) != ("reg", reg, ref.text, prev.start):
            return False

        ssa = self.ssa
        cfg = ssa.cfg
        test, jump = cfg.code[prev.start : prev.start + 2]
        write = cfg.code[prev.last]
        if (
            (test.name, test.a, test.c) != ("TEST", reg, int(value.text == "or"))
            or (jump.name, jump.target) != ("JMP", end)
            or write.a != reg
        ):
            return False
        # The alternative evaluates above the destination and then copies
        # down. LuaJIT can also write its CAT result directly into the local.
        if self.jit:
            base = self.jit.jit_jump_bases.get(self.jit.native_pcs[jump.pc], 0)
            if not reg < base <= write.b or write.name not in ("MOVE", "CONCAT"):
                return False
        elif write.name != "MOVE" or write.b <= reg:
            return False

        old = ssa.reads[test.pc].get(reg)
        new = ssa.writes[write.pc].get(reg)
        phi = ssa.phis.get(end, {}).get(reg)
        return (
            old is not None
            and new is not None
            and phi is not None
            and phi.incoming == {cfg.owner[jump.pc]: old, cfg.owner[write.pc]: new}
            and ssa.reads[end].get(reg) == phi.value
        )

    def returned_local(self, prev: Statement, ret: Statement) -> bool:
        """Identify a real binding used by a one-result return."""
        if (
            self.delayed_method
            or self.stack_version
            or ret.kind != "return"
            or len(ret.rhs) != 1
            or ret.rhs[0].kind != "reg"
            or ret.pc < 0
            or prev.pc < 0
        ):
            return False
        code = self.ssa.cfg.code
        op = code[ret.pc]
        reg = ret.rhs[0].reg
        if op.a != reg or not (op.name == "RETURN1" or (op.name == "RETURN" and op.b == 2)):
            return False
        # The implicit 5.4/5.5 return starts above *all* surviving
        # locals. A directly returned expression would use that first
        # free slot, not a slot below it.
        if ret.pc == len(code) - 2 and self.final_slots is not None:
            return 0 <= reg < self.final_slots
        if self._returned_logical_update(prev, ret.rhs[0], ret.pc):
            return True
        if 0 <= prev.start < prev.last - 2 and prev.last == ret.pc - 1:
            # A Boolean loaded below a still-live operand must assign
            # to a local. A fresh returned expression uses a higher slot.
            left, right = code[prev.last - 1 : prev.last + 1]
            if (
                self.register_windows
                and not self.jit
                and left.semantic == right.semantic == "LOADBOOL"
                and left.a == right.a == reg
                and left.target == ret.pc
                and not any(reg in self.ssa.writes[pc] for pc in range(prev.start, prev.last - 1))
                and any(
                    node.kind == "reg"
                    and node.reg > reg
                    and node.pc >= 0
                    and (source := self.ssa.reads[node.pc].get(node.reg))
                    and self.ssa.lifetimes[source][0] < prev.start
                    for value in prev.rhs
                    for node in value.walk()
                )
            ):
                return True
            # Lua 5.1 can load the result below a temporary comparison
            # operand when assigning to an existing local. Folding that
            # operand into the expression hides its slot from the AST.
            if (
                self.paired_tests
                and not self.jit
                and prev.start < prev.pc == prev.last - 3
                and code[prev.pc].name in COMPARE
                and code[prev.pc + 1].name == "JMP"
                and code[prev.pc + 1].target == right.pc
                and (left.name, left.a, left.b, left.c) == ("LOADBOOL", reg, 0, 1)
                and (right.name, right.a, right.b, right.c) == ("LOADBOOL", reg, 1, 0)
                and self.ssa.cfg.owner[prev.start] == self.ssa.cfg.owner[prev.pc]
                and not any(reg in self.ssa.writes[pc] for pc in range(prev.start, prev.pc))
                and any(
                    operand > reg and prev.start <= self.ssa.lifetimes[value][0] < prev.pc
                    for operand, value in self.ssa.reads[prev.pc].items()
                )
                and (phi := self.ssa.phis.get(ret.pc, {}).get(reg)) is not None
                and self.ssa.private_join(phi, prev.start, ret.pc)
            ):
                return True
            # LuaJIT records the first free register on both jumps
            # of the Boolean materializer. An existing destination is
            # below both frames, even in a stripped dump.
            if self.jit and prev.start < prev.last - 3:
                test, no, skip, yes = code[prev.last - 3 : prev.last + 1]
                if (
                    test.name == skip.name == "JMP"
                    and no.name == yes.name == "LOADK"
                    and no.a == yes.a == reg
                    and self.jit.constants[no.bx] is False
                    and self.jit.constants[yes.bx] is True
                    and test.target == yes.pc
                    and skip.target == ret.pc
                ):
                    frames = self.jit.jit_jump_bases
                    floor = frames.get(self.jit.native_pcs[test.pc], 0)
                    if reg < floor and floor == frames.get(self.jit.native_pcs[skip.pc]):
                        return True
        # A single local can be returned in place. A copy upward
        # establishes a separate binding. A constructor copied down
        # publishes a fresh table to a previously allocated local.
        move = code[prev.pc]
        return (
            self.register_windows
            and move.name == "MOVE"
            and move.a == reg
            and prev.last == prev.pc == ret.pc - 1
            and (
                (reg > move.b and prev.rhs[0].kind == "reg")
                or (reg < move.b and prev.rhs[0].kind == "table")
            )
            and self.ssa.cfg.owner[prev.pc] == self.ssa.cfg.owner[ret.pc]
        )

    def _copied_binding(self, prev: Statement, target: Expr) -> bool:
        """An eager copy into a callee or return list preserves a separate binding."""
        cfg = self.ssa.cfg
        move = cfg.code[target.pc]
        if (
            move.name != "MOVE"
            or move.b != target.reg
            or move.a != target.reg + 1
            or prev.last + 1 != move.pc
            or self.stack_version
            or self.delayed_method
            or move.version < "5.1"
        ):
            return False
        producer = cfg.code[prev.pc]
        if producer.a != target.reg or not (
            producer.name == "CLOSURE" or (producer.name == "CALL" and producer.c == 2)
        ):
            return False
        copy = self.ssa.writes[move.pc].get(move.a)
        if not copy or len(uses := self.ssa.uses.get(copy, [])) != 1 or move.pc >= uses[0]:
            return False
        # An immediately invoked expression would already occupy the
        # callee slot. A close elsewhere in the function does not change
        # the meaning of this copy within a single basic block.
        consumer = cfg.code[uses[0]]
        return (
            (
                consumer.name in ("CALL", "TAILCALL")
                or (consumer.name == "RETURN" and consumer.b >= 3)
            )
            and consumer.a == move.a
            and self.ssa.reads[consumer.pc].get(move.a) == copy
            and cfg.owner[prev.pc] == cfg.owner[move.pc] == cfg.owner[consumer.pc]
        )

    def _higher_return_list(self, pc: int, base: int) -> bool:
        """Does this arm build and return a fixed list starting at base?"""
        cfg = self.ssa.cfg
        reg = base
        for at in range(pc, cfg.blocks[cfg.owner[pc]].stop):
            op = cfg.code[at]
            if op.name == "RETURN1":
                return reg == base + 1 and op.a == base
            if op.name == "RETURN":
                return reg > base and op.a == base and op.b == reg - base + 1
            if op.a != reg or op.name not in (
                "LOADNIL",
                "LOADK",
                "LOADBOOL",
                "MOVE",
                "GETUPVAL",
                "LOADI",
                "LOADF",
                "LOADTRUE",
                "LOADFALSE",
            ):
                return False
            if (op.name == "LOADBOOL" and op.c) or (op.name == "MOVE" and op.b >= base):
                return False
            reg += len(self.ssa.writes[at])
        return False

    def _reserved_across_tests(self, reg: int, pc: int) -> bool:
        """Find the first allocation after lower-register Lua 5.1 predicates."""
        cfg = self.ssa.cfg
        start = pc
        while pc + 1 < len(cfg.code) and pc not in self.targets:
            op, jump = cfg.code[pc : pc + 2]
            if op.name == "SETTABLE" and op.a < reg and all(x < reg for x in cfg.effects[pc].reads):
                # A run of writes through lower locals does not require
                # a scratch register and leaves the call result in place.
                pc += 1
                continue
            if op.name != "TEST" and op.semantic not in COMPARE:
                break
            if (
                jump.name != "JMP"
                or (jump.target or 0) <= pc + 2
                or pc + 1 in self.targets
                or cfg.effects[pc].writes
                or any(r >= reg for r in cfg.effects[pc].reads)
            ):
                return False
            pc += 2
        if pc == start or pc >= len(cfg.code) or pc in self.targets:
            return False
        op = cfg.code[pc]
        # A predicate can run without changing the expression window.
        # A fresh expression above the tested result exposes its local slot.
        return (
            op.name in ("GETGLOBAL", "GETUPVAL", "NEWTABLE", "SELF", "GETTABLE")
            and op.a == reg + 1
            and all(r < reg for r in cfg.effects[pc].reads)
        )

    def _jit_saved_guard_result(self, producer: Instruction, test: Instruction) -> bool:
        """Check whether a LuaJIT early return keeps the tested call's local slot."""
        jit = self.jit
        code = self.ssa.cfg.code
        reg = test.a
        if (
            jit is None
            or (producer.name, producer.a, producer.c) != ("CALL", reg, 2)
            or test.name != "TEST"
            or producer.pc + 1 != test.pc
            or test.pc + 3 >= len(code)
        ):
            return False
        jump, early_return, following = code[test.pc + 1 : test.pc + 4]
        if (
            (jump.name, jump.target) != ("JMP", following.pc)
            or (early_return.name, early_return.b) != ("RETURN", 1)
            or early_return.pc in self.targets
            or jit.jit_jump_bases.get(jit.native_pcs[jump.pc]) != reg + 1
        ):
            return False
        # An inline negation releases the temporary before JMP. A positive
        # test can record it in JMP.A, so look for a new window above it.
        if test.c:
            return True
        if (base := self.method_base(following.pc)) is not None:
            return base == reg + 1 and following.b < reg
        # A constant upvalue write can lower to a synthetic load in a
        # higher slot. Only a native allocation establishes the boundary.
        return (
            following.name in ("GETGLOBAL", "GETUPVAL", "GETTABLE", "LOADK", "NEWTABLE", "CLOSURE")
            and following.a == reg + 1
            and (
                following.pc + 1 == len(code)
                or jit.native_pcs[following.pc] != jit.native_pcs[following.pc + 1]
            )
            and all(slot < reg for slot in self.ssa.reads[following.pc])
        )

    def _puc51_saved_guard_result(self, producer: Instruction, test: Instruction) -> bool:
        """Check whether a Lua 5.1 guard keeps the slot for a later call assignment."""
        cfg = self.ssa.cfg
        code = cfg.code
        reg = test.a
        if (
            not self.paired_tests
            or self.jit
            or (producer.name, producer.a, producer.c) != ("CALL", reg, 2)
            or test.name != "TEST"
            or producer.pc + 1 != test.pc
            or test.pc + 4 >= len(code)
        ):
            return False
        jump, early_return, load, lookup = code[test.pc + 1 : test.pc + 5]
        if (
            (jump.name, jump.target) != ("JMP", load.pc)
            or (early_return.name, early_return.b) != ("RETURN", 1)
            or early_return.pc in self.targets
            or (load.name, load.a) != ("GETGLOBAL", reg + 1)
            or (lookup.name, lookup.a, lookup.b) != ("GETTABLE", load.a, load.a)
            or lookup.c < lookup.rk_base
            or cfg.owner[load.pc] != cfg.owner[lookup.pc]
        ):
            return False
        # The continuation opens a new expression above the tested slot.
        # Check that the first overwrite copies a tested call result down
        # into that slot, as an assignment to the surviving local would.
        for pc in range(lookup.pc + 1, min(lookup.pc + 64, len(code) - 1)):
            if reg not in self.ssa.writes[pc]:
                continue
            call, copy, check = code[pc - 1 : pc + 2]
            return (
                copy.name == "MOVE"
                and copy.b > reg
                and (call.name, call.a, call.c) == ("CALL", copy.b, 2)
                and (check.name, check.a) == ("TEST", reg)
                and cfg.owner[call.pc] == cfg.owner[check.pc]
                and cfg.dominates(load.pc, cfg.owner[copy.pc])
            )
        return False

    def _puc51_equality_call_slot(self, producer: Instruction, test: Instruction, reg: int) -> bool:
        """Check the first call frame after comparing a result with a literal."""
        ssa = self.ssa
        cfg = ssa.cfg
        code = cfg.code
        if (
            not self.paired_tests
            or self.jit
            or (producer.name, producer.a, producer.c) != ("CALL", reg, 2)
            or test.name != "EQ"
            or not (
                (test.b == reg and test.c >= test.rk_base)
                or (test.c == reg and test.b >= test.rk_base)
            )
            or producer.pc + 1 != test.pc
            or test.pc + 2 >= len(code)
            or cfg.owner[producer.pc] != cfg.owner[test.pc]
        ):
            return False

        jump, first = code[test.pc + 1 : test.pc + 3]
        owner = cfg.owner[test.pc]
        limit = jump.target
        if (
            jump.name != "JMP"
            or limit is None
            or limit <= first.pc
            or cfg.blocks[jump.pc].predecessors != [owner]
        ):
            return False
        pc = first.pc
        predecessors = {owner}
        if first.name == "RETURN" and first.b == 1 and limit == pc + 1:
            # The return allocates no registers. The jump's sole successor
            # opens the next expression in the same scope as the test.
            if cfg.blocks[pc].predecessors != [owner]:
                return False
            pc = limit
            limit = len(code)
            predecessors = {jump.pc}

        while pc < limit:
            if set(cfg.blocks[pc].predecessors) != predecessors:
                return False
            op = code[pc]
            if (
                op.name in ("TEST", "EQ")
                and pc + 2 < limit
                and all(slot < reg for slot in cfg.effects[pc].reads)
                and (code[pc + 1].name, code[pc + 1].target) == ("JMP", pc + 2)
                and cfg.blocks[pc + 1].predecessors == [pc]
            ):
                # Both paths of this empty conditional reach the same
                # expression without opening any scratch registers.
                predecessors = {pc, pc + 1}
                pc += 2
                continue
            return self._puc51_guard_call(pc, reg + 1)
        return False

    def _puc51_guard_call(self, pc: int, base: int) -> bool:
        """Recognize a call whose fresh callee reserves the first available slot."""
        ssa = self.ssa
        cfg = ssa.cfg
        op = cfg.code[pc]
        if op.a != base:
            return False
        if op.name == "SELF":
            return op.b < base - 1 and op.c >= op.rk_base and self._direct_callee(pc, base)
        if op.name not in ("GETUPVAL", "GETGLOBAL"):
            return False
        if self._direct_callee(pc, base):
            return True
        if pc + 1 >= len(cfg.code) or cfg.owner[pc + 1] != cfg.owner[pc]:
            return False
        lookup = cfg.code[pc + 1]
        # The load can be the receiver of a method or a named field call.
        return (
            lookup.name in ("SELF", "GETTABLE")
            and lookup.a == lookup.b == base
            and lookup.c >= lookup.rk_base
            and (receiver := ssa.writes[pc].get(base)) is not None
            and ssa.uses.get(receiver) == [lookup.pc]
            and self._direct_callee(lookup.pc, base)
        )

    def _reserved_slot(self, prev: Statement, target: Expr, consumer: Statement) -> bool:
        """Check whether a single-use operand occupied a local below the expression."""
        cfg = self.ssa.cfg
        op = cfg.code[target.pc]
        reg = target.reg
        if (
            (op.name == "RETURN1" or (op.name == "RETURN" and op.b == 2))
            and not (self.final_slots == reg and op.pc == len(cfg.code) - 2)
            and any(
                v.kind == "reg" and v.reg == reg and v.text == target.text
                for v in prev.rhs[0].walk()
            )
        ):
            return True
        producer = cfg.code[prev.pc]
        if (
            op.semantic in BINARY
            and op.a == op.b == producer.a == reg
            and consumer.kind == "assign"
            and len(consumer.lhs) == 1
            and consumer.lhs[0].reg == reg
            and op.pc == consumer.pc
            and (prior := self.ssa.writes[prev.pc].get(reg)) is not None
            and self.ssa.reads[op.pc].get(reg) == prior
        ):
            if (
                producer.semantic in BINARY
                and producer.b == reg
                and prev.start < prev.pc
                and producer.c == reg + 1
                and producer.c in self.ssa.reads[prev.pc]
                and prev.rhs[0].kind == "bin"
                and prev.rhs[0].args[0].reg == reg
                and prev.rhs[0].args[0].text == target.text
            ):
                # A single expression would keep its partial sums in a
                # free register above the local until its final operation.
                return True
            if (
                op.c == reg + 1
                and op.c in self.ssa.reads[op.pc]
                and producer.name in ("LOADK", "LOADI", "LOADF")
                and prev.rhs[0].kind == "literal"
                and isinstance(seed := self.ssa.constants.get(prior), (int, float))
                and not isinstance(seed, bool)
                and -128 <= seed <= 127
                and (producer.name != "LOADK" or producer.bx < producer.rk_base)
                and op.semantic == "ADD"
                and consumer.start < op.pc
            ):
                # A small numeric literal could use a constant operand.
                # A load below the computed addend starts a local.
                return True
        if (
            not self.paired_tests
            and (op.name == "RETURN1" or (op.name == "RETURN" and op.b == 2))
            and producer.name == "MOVE"
            and producer.a == reg > producer.b
            and producer.b in self.ssa.phis.get(prev.start, {})
        ):
            # The joined value stayed in a lower binding. A final
            # single-value return can use it directly without a copy.
            return True
        if producer.name == "MOVE" and producer.a < producer.b and producer.a == reg:
            # A call above a previously reserved local was copied down.
            # Substituting through that local drops the assignment itself.
            if (
                (op.name in ("SETTABLE", "SETFIELD", "SETI") and op.a == reg)
                or op.name in ("MOVE", "TEST")
                or (op.name in ("RETURN", "RETURN1") and op.b == 2)
                or op.semantic in COMPARE
            ) and prev.rhs[0].kind in ("call", "method"):
                return True
        if op.name == "MOVE":
            # A copy into a higher slot can establish a new binding.
            # Don't conflate a recycled slot with an earlier lifetime.
            first_value = self.ssa.lifetimes.get((reg, 1))
            return op.a > reg and (
                prev.rhs[0].kind != "function"
                or (first_value is not None and first_value[0] >= prev.start)
            )
        if (
            self.paired_tests
            and not self.jit
            and producer.name == "CALL"
            and producer.a == reg
            and producer.c == 2
            and op.name == "GETTABLE"
            and op.a < reg == op.b
            and (op.c < reg or op.c >= op.rk_base)
            and prev.pc + 1 == op.pc
            and op.pc + 1 < len(cfg.code)
            and cfg.owner[prev.pc] == cfg.owner[op.pc + 1]
            and (method := cfg.code[op.pc + 1]).name == "SELF"
            and method.a == reg + 1
            and method.b < reg
        ):
            # The lookup updates a lower local. The following method call
            # still starts above the table result, so that result occupies
            # a local slot even though the lookup was its only use.
            return True
        if (
            op.name in ("GETTABLE", "GETFIELD", "GETI", "SELF")
            or op.semantic in BINARY
            or op.name in UNARY
        ):
            if (
                op.modern
                and op.semantic in BINARY
                and op.a == reg + 1
                and op.b == reg
                and op.pc + 3 < len(cfg.code)
                and cfg.code[op.pc + 1].name in MM
                and (receiver := cfg.code[op.pc + 2]).name == "GETUPVAL"
                and receiver.a == reg
                and (store := cfg.code[op.pc + 3]).name == "SETTABLE"
                and (store.a, store.b) == (reg, reg + 1)
                and (store.k or store.c < reg)
                and cfg.owner[prev.pc] == cfg.owner[store.pc]
                and (result := self.ssa.writes[op.pc].get(op.a)) is not None
                and self.ssa.uses.get(result) == [store.pc]
            ):
                # The compiler placed the finished index above a
                # receiver loaded later into the operand's own slot.
                return False
            return op.a > reg
        if op.name in ("SETTABLE", "SETFIELD", "SETI") and reg < op.a:
            # A closure assigned to a literal key from below the table
            # was bound before allocation. Inlining reverses both producers
            # and can renumber captures in later fields.
            if prev.rhs[0].kind == "function" and (
                op.name in ("SETFIELD", "SETI") or (not op.modern and op.b >= op.rk_base)
            ):
                return True
            # Keep empty values and computed fields with their immediate
            # field in a returned literal. The map links the store.
            # A nested field crosses another allocation, so the earlier
            # binding also controls register and closure numbering.
            value = prev.rhs[0]
            if (
                consumer.kind in ("assign", "return")
                and len(consumer.rhs) == 1
                and consumer.rhs[0].kind == "table"
                and consumer.rhs[0].pc >= 0
                and cfg.code[consumer.rhs[0].pc].a == op.a
                and (value.kind == "function" or (value.kind == "table" and not value.args))
            ):
                allocation = self.ssa.writes[consumer.rhs[0].pc].get(op.a)
                uses = self.ssa.uses.get(allocation, []) if allocation else []
                if uses and cfg.code[uses[-1]].name == "RETURN" and op.a not in self.first_capture:
                    return False
            return True
        if (
            self._jit_saved_guard_result(producer, op)
            or self._puc51_saved_guard_result(producer, op)
            or self._puc51_equality_call_slot(producer, op, reg)
        ):
            return True
        if op.name == "TEST" or op.semantic in COMPARE:
            after = target.pc + 2
        elif op.name in ("SETTABLE", "SETFIELD", "SETI") and op.a == reg:
            after = target.pc + 1
        else:
            return False
        if after >= len(cfg.code) or after in self.targets:
            return False
        first = cfg.code[after]
        if (
            self.register_windows
            and not self.jit
            and producer.name == "CALL"
            and producer.c == 2
            and producer.a == reg
            and op.semantic in COMPARE
            and prev.last + 1 == op.pc
            and first.a == reg + 1
            and self._higher_return_list(after, reg + 1)
        ):
            # A direct call in the condition releases the result slot.
            # This list begins above it, so the call initialized a local.
            return True
        if (
            op.modern
            and op.name == "EQ"
            and producer.name == "CALL"
            and producer.c == 2
            and first.name in ("LOADFALSE", "LFALSESKIP", "LOADTRUE")
            and first.a > reg
        ):
            ret = after + (2 if first.name == "LFALSESKIP" else 1)
            if (
                ret < len(cfg.code)
                and cfg.code[ret].name == "RETURN1"
                and cfg.code[ret].a == first.a
            ):
                # An immediate Boolean return allocates its value above the
                # locals that survived the equality, even in stripped code.
                return True
        if (
            self.jit
            and op.name == "TEST"
            and op.c
            and producer.name == "CALL"
            and producer.a == reg
            and producer.c == 2
            and prev.pc + 1 == op.pc
            and not consumer.body
            and first.name == "RETURN"
            and first.b == 2
            and first.a < reg
            and after + 2 == len(cfg.code)
            and cfg.code[after + 1].name == "RETURN"
            and cfg.code[after + 1].b == 1
            and cfg.code[op.pc + 1].target == after + 1
            and self.jit.jit_jump_bases.get(self.jit.native_pcs[op.pc + 1]) == reg + 1
        ):
            # NOT normally releases the call slot before the jump.
            # Here the frame still includes the tested result.
            return True
        if (
            self.paired_tests
            and not self.jit
            and producer.name == "CALL"
            and producer.a == reg
            and producer.c == 2
            and prev.pc + 1 == op.pc
            and (op.semantic in COMPARE or op.name == "TEST")
            and cfg.code[op.pc + 1].name == "JMP"
            and (cfg.code[op.pc + 1].target or 0) > after
            and self._reserved_across_tests(reg, after)
        ):
            return True
        if (
            op.semantic in COMPARE
            and producer.name in ("CALL", "GETTABLE", "GETI", "GETFIELD")
            and first.semantic in ("LOADK", "LOADBOOL")
            and first.a < reg
            and after + 2 < len(cfg.code)
            and cfg.code[target.pc + 1].target == after + 2
            and cfg.code[after + 1].name == "JMP"
            and (cfg.code[after + 1].target or 0) > after + 2
            and cfg.code[after + 2].name
            in ("GETGLOBAL", "GETTABUP", "GETUPVAL", "NEWTABLE", "SELF")
            and cfg.code[after + 2].a == reg + 1
        ):
            # The first arm merely changes an outer local. The
            # alternative allocates above the tested value, which must
            # have remained active across the entire conditional.
            return True
        if (
            not self.jit
            and producer.name == "CALL"
            and (op.name == "TEST" or op.semantic in COMPARE)
            and first.name in ("SETTABLE", "SETFIELD", "SETI", "SETGLOBAL", "SETUPVAL", "SETTABUP")
            and all(r < reg for r in cfg.effects[after].reads)
            and cfg.code[target.pc + 1].target == after + 1
            and after + 1 < len(cfg.code)
            and cfg.code[after + 1].a == reg + 1
            and cfg.code[after + 1].name
            in ("SELF", "GETUPVAL", "GETGLOBAL", "GETTABUP", "NEWTABLE")
        ):
            # This arm writes through lower slots without allocating
            # temporaries. The join starts above the tested call's
            # result, so it is still a local in the enclosing block.
            return True
        if (
            op.name == "TEST"
            and (
                first.semantic in ("LOADK", "LOADBOOL")
                or (
                    self.paired_tests
                    and first.name == "NEWTABLE"
                    and not first.b
                    and not first.c
                    and producer.name == "CALL"
                    and producer.a == reg
                    and producer.c == 2
                    and (
                        self.jit is None
                        or self.jit.jit_jump_bases.get(self.jit.native_pcs[target.pc + 1])
                        == reg + 1
                    )
                )
            )
            and first.a == reg
            and cfg.code[target.pc + 1].target == after + 1
            and after + 1 < len(cfg.code)
            and self.starts_above(reg, after + 1)
        ):
            # Even an unused result can reserve a local. Keep its
            # initializer and default together when no phi survives.
            return True
        if (
            self.paired_tests
            and not self.jit
            and op.semantic in COMPARE
            and first.name == "LOADK"
            and first.a < reg
            and after + 1 < len(cfg.code)
            and after + 1 not in self.targets
        ):
            # An initial update of an outer local needs no scratch
            # slot. The next expression reveals the live frame.
            first = cfg.code[after + 1]
            if (
                first.name == "JMP"
                and first.target is not None
                and first.pc < first.target < min(first.pc + 64, len(cfg.code))
                and cfg.code[first.target].name == "NEWTABLE"
                and cfg.code[first.target].a == reg + 1
                and all(
                    inst.name in ("JMP", "EQ", "TEST", "LOADK", "LOADBOOL")
                    and all(r < reg for r in self.ssa.writes[inst.pc])
                    for inst in cfg.code[first.pc + 1 : first.target]
                )
            ):
                # If all arms only update lower slots, the first
                # allocation at the join still exposes the live local.
                return True
        if (
            self.jit
            and prev.rhs[0].kind in ("call", "method")
            and producer.name == "CALL"
            and producer.a == reg
            and producer.c == 2
            and consumer.kind == "store"
            and consumer.pc == op.pc
            and op.name == "SETTABLE"
            and op.a == reg
            and op.b >= op.rk_base
            and op.c <= reg + 1
            and first.name == "CLOSURE"
            and first.a == reg + 1
            and cfg.owner[producer.pc] == cfg.owner[first.pc]
            and self.jit.native_pcs[first.pc] == self.jit.native_pcs[op.pc] + 1
        ):
            # A named-field store releases its temporary receiver before the
            # next closure is created. If the closure starts one slot above
            # the call result, the receiver remained active as a local.
            return True
        if self.jit:
            if op.semantic in COMPARE:
                jump = self.jit.native_pcs[target.pc + 1]
                # LuaJIT releases both temporary comparison operands
                # before it encodes the first free slot in JMP.A. The
                # tested value below that boundary is a saved local.
                return self.jit.jit_jump_bases.get(jump, 0) > reg
            if after + 1 < len(cfg.code):
                # Normalization can split a single constant store into
                # a synthetic load and a write. Neither reserves a slot.
                if self.jit.native_pcs[after] == self.jit.native_pcs[after + 1]:
                    return False
                # A method saves the receiver *above* the function slot
                # before loading the callee back into that lower slot.
                if (base := self.method_base(after)) is not None:
                    return base == reg + 1
        if (
            self.jit
            and op.name == "SETTABLE"
            and op.a == reg
            and first.a == reg + 1
            and first.name in ("CLOSURE", "VARARG")
            and (binding := self.ssa.writes[after].get(first.a)) is not None
            and any(cfg.code[use].name == "CLOSURE" for use in self.ssa.uses.get(binding, ()))
        ):
            # The next statement allocates a captured local above the store's
            # receiver. Folding that receiver loses the lower frame slot.
            return True
        return first.a == reg + 1 and first.name in (
            "GETGLOBAL",
            "GETTABUP",
            "GETFIELD",
            "GETI",
            "LOADI",
            "LOADF",
            "GETUPVAL",
            "GETTABLE",
            "LOADK",
            "LOADBOOL",
            "NEWTABLE",
            "MOVE",
            "SELF",
        )

    def _returned_store_slot(self, ret: Instruction, reg: int) -> bool:
        """Check the frame when an indexed store is immediately followed by a return."""
        if ret.semantic != "RETURN":
            return False
        if ret.b == 1:
            # An empty return records the first free slot itself.
            return ret.a == reg
        if ret.b != 2 or ret.a >= reg:
            return False
        code = self.ssa.cfg.code
        after = ret.pc + 1
        if after == len(code) - 1:
            # The implicit return reveals whether a receiver local remains.
            return self.final_slots == reg
        if after >= len(code) or after not in self.targets:
            return False
        latch = code[after]
        # A generic-for body ends before its latch. The first slot above
        # the loop variables is available for an indexed address.
        return latch.name == "TFORCALL" and reg == latch.a + latch.c + (
            4 if latch.version == "5.4" else 3
        )

    def _constructor_receiver(self, prev: Statement, store: Statement, ref: Expr) -> bool:
        """Recover an upvalue receiver kept live through a fresh constructor."""
        cfg = self.ssa.cfg
        code = cfg.code
        op = code[store.pc]
        left, right = store.lhs[0], store.rhs[0]
        reg = ref.reg
        start = prev.pc + 1
        if (
            op.name != "SETTABLE"
            or op.a != reg
            or not self.register_windows
            or code[prev.pc].name != "GETUPVAL"
            or prev.start != prev.pc
            or prev.last != prev.pc
            or ref.pc != op.pc
            or self.observed(ref, op.pc)
            or store.start != start
            or store.last != op.pc
            or cfg.owner[prev.pc] != cfg.owner[op.pc]
            or right.kind != "table"
            or right.pc != start
            or code[start].name != "NEWTABLE"
            or code[start].a != op.c
            or op.c != reg + 1
            or (table := self.ssa.writes[start].get(op.c)) is None
            or self.ssa.reads[op.pc].get(op.c) != table
            or not all(
                node.kind in ("table", "pair", "literal")
                or (node.kind == "reg" and 0 <= node.reg < reg and "[" not in node.text)
                for node in right.walk()
            )
        ):
            return False

        after = op.pc + 1
        if after >= len(code) or after in self.targets or cfg.owner[op.pc] != cfg.owner[after]:
            return False

        # These address forms load the upvalue before the constructor. A
        # constant key on modern Lua can instead read it late via SETTABUP.
        if self.jit:
            return (
                left.kind == "field"
                and op.b >= op.rk_base
                and (self.method_base(after) == reg or self.starts_call(after, reg))
            )
        if not op.modern or op.k or left.kind != "index":
            return False
        key = left.args[1]
        if (
            key.kind != "reg"
            or key.pc != op.pc
            or not 0 <= key.reg == op.b < reg
            or "[" in key.text
        ):
            return False
        return (
            self.released_table_store_slot(op, reg)
            or self.starts_call(after, reg)
            or self._guarded_call_slot(after, reg)
        )

    def _guarded_call_slot(self, pc: int, reg: int) -> bool:
        """Check for a fresh call window in the fall-through of a lookup test."""
        cfg = self.ssa.cfg
        if pc + 3 >= len(cfg.code):
            return False
        first, test, jump, body = cfg.code[pc : pc + 4]
        lookups = ("GETFIELD", "GETI", "GETTABLE")
        if (
            first.name not in lookups
            or first.a != reg
            or any(r >= reg for r in cfg.effects[first.pc].reads)
            or (test.name, test.a) != ("TEST", reg)
            or jump.name != "JMP"
            or jump.target is None
            or jump.target <= body.pc
            or cfg.owner[first.pc] != cfg.owner[test.pc]
            or body.pc in self.targets
        ):
            return False

        if self.starts_call(body.pc, reg) or (
            body.name == "SELF" and body.a == reg and body.b < reg
        ):
            return True
        if body.name not in lookups or body.a != reg or body.pc + 1 >= jump.target:
            return False
        method = cfg.code[body.pc + 1]
        return (
            all(r < reg for r in cfg.effects[body.pc].reads)
            and (method.name, method.a, method.b) == ("SELF", reg, reg)
            and cfg.owner[body.pc] == cfg.owner[method.pc]
        )

    def _receiver_store(self, prev: Statement, store: Statement, ref: Expr) -> bool:
        """Identify an eager table lookup before a field assignment."""
        if (
            store.kind != "store"
            or len(store.lhs) != 1
            or len(store.rhs) != 1
            or store.lhs[0].kind not in ("field", "index")
            or store.lhs[0].args[0] is not ref
        ):
            return False
        load = self.ssa.cfg.code[prev.pc]
        if load.name == "GETTABUP":
            # A global field receiver has already been read when the
            # closure is created. A new callee in that same slot proves
            # the receiver was not a local kept across the next call.
            cfg = self.ssa.cfg
            op = cfg.code[store.pc]
            return (
                self.register_windows
                and load.modern
                and load.a == ref.reg
                and store.lhs[0].kind == "field"
                and store.rhs[0].kind == "function"
                and prev.start == prev.pc == prev.last == store.pc - 2
                and (op.name, op.a, op.c, op.k) == ("SETFIELD", ref.reg, ref.reg + 1, 0)
                and (fn := cfg.code[store.pc - 1]).name == "CLOSURE"
                and fn.a == op.c
                and (closure := self.ssa.writes[fn.pc].get(fn.a)) is not None
                and self.ssa.uses.get(closure) == [store.pc]
                and self.starts_call(store.pc + 1, ref.reg)
                and cfg.owner[prev.pc] == cfg.owner[store.pc + 1]
            )
        if load.name not in ("GETUPVAL", "GETGLOBAL"):
            return False
        if self._constructor_receiver(prev, store, ref):
            return True
        if not self.paired_tests:
            code = self.ssa.cfg.code
            op = code[store.pc]
            if (
                not op.modern
                or not self.register_windows
                or op.name != "SETTABLE"
                or op.a != ref.reg
                or store.lhs[0].kind != "index"
                or not 0 <= prev.start == prev.pc == prev.last == op.pc - 1
                or code[prev.pc].name != "GETUPVAL"
                or op.pc + 1 >= len(code)
                or op.pc + 1 in self.targets
                or self.ssa.cfg.owner[prev.pc] != self.ssa.cfg.owner[op.pc + 1]
            ):
                return False
            following = code[op.pc + 1]
            if not (
                (following.name, following.a) == ("GETUPVAL", op.a)
                or self._returned_store_slot(following, op.a)
            ):
                return False
            key = store.lhs[0].args[1]
            value = store.rhs[0]
            # A local key and an already available RHS require no
            # evaluation between the upvalue read and the update.
            return (
                key.kind == "reg"
                and key.pc == op.pc
                and 0 <= key.reg == op.b < op.a
                and "[" not in key.text
                and (
                    (op.k and value.kind == "literal")
                    or (
                        not op.k
                        and value.kind == "reg"
                        and value.pc == op.pc
                        and "[" not in value.text
                        and 0 <= value.reg == op.c < op.a
                    )
                )
            )
        # PUC 5.1 and LuaJIT fetch the table before either the key or
        # the RHS. Even if a call replaces the upvalue, the register
        # still holds the original table. Require evidence of slot reuse.
        op = self.ssa.cfg.code[store.pc]
        code = self.ssa.cfg.code
        after = store.pc + 1
        if (
            op.name != "SETTABLE"
            or op.a != ref.reg
            or after >= len(self.ssa.writes)
            or (
                after in self.targets
                and not (
                    self.jit is not None
                    and store.rhs[0].kind == "literal"
                    and store.lhs[0].kind == "field"
                    and self.ssa.cfg.code[prev.pc].name == "GETUPVAL"
                    and self.ssa.cfg.code[after].name == "GETUPVAL"
                    and ref.reg in self.ssa.writes[after]
                )
            )
            or not (
                self.reclaimed(ref.reg, after)
                or self.method_base(after) == ref.reg
                or (
                    not self.jit
                    and prev.start == prev.pc == prev.last == op.pc - 1
                    and code[prev.pc].name == "GETUPVAL"
                    and op.pc not in self.targets
                    and not self.observed(ref, op.pc)
                    and all(reg <= ref.reg for reg in self.ssa.reads[op.pc])
                    and self.reclaimed(ref.reg, after, guard_transfers=True, tested_choice=True)
                )
            )
            or ref.reg in self.ssa.reads[after]
        ):
            return False
        left, right = store.lhs[0], store.rhs[0]
        if left.kind == "index" and left.args[1].kind != "literal":
            key = left.args[1]
            if (
                key.kind == "reg"
                and key.pc == op.pc
                and 0 <= key.reg == op.b < ref.reg
                and key.text not in self.captured
                and "[" not in key.text
                and (
                    ref.reg < op.c < op.rk_base
                    or (
                        self.jit is not None
                        and prev.pc == op.pc - 1
                        and (
                            self.ssa.cfg.code[prev.pc].name == "GETUPVAL"
                            or self._literal_return(ref.reg, after)
                        )
                        and right.kind == "reg"
                        and right.pc == op.pc
                        and 0 <= right.reg == op.c < ref.reg
                        and right.text not in self.captured
                        and "[" not in right.text
                    )
                    or (
                        not self.jit
                        and (
                            (right.kind == "literal" and op.c >= op.rk_base)
                            or (
                                right.kind == "reg"
                                and right.pc == op.pc
                                and 0 <= right.reg == op.c < ref.reg
                                and right.text not in self.captured
                                and "[" not in right.text
                            )
                        )
                    )
                )
            ):
                # The receiver was fetched before the RHS. The key
                # is still read directly from an unmodified local.
                return True
            if not ref.reg < op.b < op.rk_base:
                return False
        elif self.ssa.cfg.code[prev.pc].name == "GETGLOBAL":
            return False
        return (
            right.kind == "literal"
            or (right.kind == "reg" and "[" not in right.text)
            or (right.kind == "table" and not right.args)
            or (
                self.jit is not None
                and left.kind == "field"
                and right.kind == "table"
                and op.c == ref.reg + 1
                and op.b >= op.rk_base
                and code[prev.pc].name == "GETUPVAL"
                and code[after].name == "GETUPVAL"
                and code[after].a == ref.reg
                and self.ssa.cfg.owner[prev.pc] == self.ssa.cfg.owner[after]
                and code[prev.pc + 1].name == "NEWTABLE"
                and code[prev.pc + 1].a == op.c
                and self.ssa.writes[prev.pc + 1].get(op.c) == self.ssa.reads[op.pc].get(op.c)
                and not any(x.reg == ref.reg for x in right.walk())
            )
            or (
                right.kind in ("name", "field", "index", "call", "method", "bin", "concat")
                and ref.reg < op.c < op.rk_base
            )
        )

    def _late_local_read(self, exprs: tuple[Expr, ...], target: Expr, producer: Statement) -> bool:
        """Is the captured left operand still read in place by this instruction?"""
        if self.register_windows and len(exprs) == 2 and exprs[1] is target:
            base = exprs[0]
            cfg = self.ssa.cfg
            op = cfg.code[target.pc]
            # With a constant field name the VM reads the table directly
            # from its slot after the RHS. An earlier snapshot would use
            # a separate register, which must remain a separate binding.
            return (
                base.kind == "reg"
                and base.pc == op.pc
                and 0 <= base.reg == op.a < target.reg == op.c
                and base.text in self.captured
                and "[" not in base.text
                and self.ssa.cfg.code[producer.pc].name != "MOVE"
                and (
                    self.reclaimed(target.reg, target.pc + 1)
                    or (
                        op.modern
                        and op.name == "SETFIELD"
                        and not op.k
                        and producer.rhs[0].kind in ("call", "method")
                        and producer.last == op.pc - 1
                        and cfg.code[producer.pc].name == "CALL"
                        and cfg.code[producer.pc].a == target.reg
                        and cfg.code[producer.pc].c == 2
                        and self._constant_order(producer, op.pc) == "key"
                    )
                    or (
                        self.jit is not None
                        and producer.rhs[0].kind in ("table", "call", "method")
                        and self._constant_order(producer, op.pc) == "key"
                    )
                    or (
                        self.paired_tests
                        and not self.jit
                        and self.infer_order
                        and producer.rhs[0].kind == "table"
                        and producer.start == producer.pc
                        and (allocation := cfg.code[producer.pc]).name == "NEWTABLE"
                        and allocation.a == target.reg
                        and producer.last == op.pc - 1
                        and cfg.owner[producer.pc] == cfg.owner[op.pc]
                        and not any(
                            child.name == "CLOSURE" and base.reg in cfg.effects[child.pc].reads
                            for child in cfg.code[producer.pc : op.pc]
                        )
                        and self._constant_order(producer, op.pc) == "key"
                    )
                    or (
                        self.paired_tests
                        and not self.jit
                        and self.infer_order
                        and producer.rhs[0].kind in ("call", "method")
                        and (call := cfg.code[producer.pc]).name == "CALL"
                        and call.a == target.reg
                        and call.c == 2
                        and call.pc == producer.last == op.pc - 1
                        and cfg.owner[producer.start] == cfg.owner[op.pc]
                        and (callee := cfg.code[producer.start]).name == "GETGLOBAL"
                        and callee.a == call.a
                        and not any(
                            child.name == "CLOSURE" and base.reg in cfg.effects[child.pc].reads
                            for child in cfg.code[producer.start : call.pc]
                        )
                        # The parser saw the key before the call. The
                        # result need not be reclaimed on a later path.
                        and self._constant_order(producer, op.pc) == "key"
                    )
                )
                and (
                    not self.observed(target, target.pc)
                    or (
                        self.jit is not None
                        and bool(self.visible)
                        and producer.start == producer.pc == producer.last == op.pc - 1
                        and cfg.owner[producer.pc] == cfg.owner[op.pc]
                        and cfg.code[producer.pc].name == "GETTABLE"
                        and cfg.code[producer.pc].b == base.reg
                        and not (self.visible[producer.pc] | self.visible[op.pc])
                        & (1 << target.reg)
                    )
                )
                and (
                    (op.name == "SETTABLE" and not op.modern and op.b >= op.rk_base)
                    or (op.name == "SETFIELD" and not op.k)
                )
            )
        if self.paired_tests and not self.jit and len(exprs) == 3 and exprs[-1] is target:
            base, key, _ = exprs
            op = self.ssa.cfg.code[target.pc]
            if (
                op.name == "SETTABLE"
                and base.kind == key.kind == "reg"
                and base.pc == key.pc == op.pc
                and 0 <= key.reg == op.b < base.reg == op.a < target.reg == op.c
                and "[" not in base.text + key.text
                and not self.observed(base, op.pc)
                and not self.observed(target, op.pc)
                and self.ssa.cfg.code[producer.pc].name in ("GETGLOBAL", "GETUPVAL")
                and (owner := self.ssa.reads[op.pc].get(base.reg)) is not None
                and owner[1]
                and (alloc := self.ssa.cfg.code[self.ssa.lifetimes[owner][0]]).name == "NEWTABLE"
                and alloc.b == 0
                and len(self.output) >= 2
                and self.output[-1] is producer
                and (init := self.output[-2]).pc == alloc.pc
                and init.kind == "assign"
                and init.last + 1 == producer.start
                and len(init.rhs) == 1
                and init.rhs[0].kind == "table"
                and len(init.rhs[0].args) < _record_minimum(alloc)
                and self._private_prefix(init, owner, op.pc)
            ):
                # Lua 5.1 can read a captured local key in place at
                # SETTABLE after a global lookup. A published table
                # can instead receive a separately rooted RHS local.
                return True
        if self.jit and len(exprs) == 3 and exprs[-1] is target:
            base, key, _ = exprs
            op = self.ssa.cfg.code[target.pc]
            # A native TSETS can lower to LOADK and SETTABLE at the
            # same instruction when the normalized constant pool is
            # larger. It still reads a literal key and the original base.
            if (
                key.kind == "literal"
                and base.kind == "reg"
                and op.name == "SETTABLE"
                and base.pc == op.pc
                and 0 <= base.reg == op.a < target.reg == op.c
                and base.text in self.captured
                and "[" not in base.text
                and not self.observed(target, target.pc)
                and producer.rhs[0].kind in ("table", "call", "method")
                and producer.last + 2 == op.pc
                and (load := self.ssa.cfg.code[op.pc - 1]).name == "LOADK"
                and load.a == op.b
                and self.jit.native_pcs[load.pc] == self.jit.native_pcs[op.pc]
                and self._constant_order(producer, op.pc) == "key"
            ):
                return True
            if (
                op.name == "SETTABLE"
                and base.kind == key.kind == "reg"
                and base.pc == key.pc == op.pc
                and op.a == base.reg < op.b == key.reg < op.c == target.reg
                and "[" not in base.text + key.text
                and (temp := self.ssa.reads[op.pc].get(key.reg)) is not None
                and temp[1]
                and (at := self.ssa.lifetimes[temp][0]) == producer.start - 1
                and self.ssa.cfg.code[at].name == "LOADK"
                and self.ssa.uses[temp] == [op.pc]
                and not self.observed(key, op.pc)
                and self.reclaimed(key.reg, op.pc + 1)
            ):
                # A key beyond the byte operand is loaded above the
                # receiver. TSETV still reads the receiver in place.
                return True
            # A TSETV can read a key directly from its binding after
            # evaluating the RHS. Do not discard a saved copy of the key.
            return (
                op.name == "SETTABLE"
                and base.kind == key.kind == "reg"
                and base.pc == key.pc == op.pc
                and (op.a, op.b, op.c) == (base.reg, key.reg, target.reg)
                and key.reg < base.reg < target.reg
                and key.text in self.captured
                and base.text not in self.captured
                and "[" not in base.text + key.text
            )
        if not self.register_windows or len(exprs) != 1:
            return False
        expr = exprs[0]
        if expr.kind == "un" and expr.text == "not ":
            expr = expr.args[0]
        if expr.kind not in ("index", "bin") or expr.args[1] is not target:
            return False
        left = expr.args[0]
        if (
            left.kind != "reg"
            or left.pc != target.pc
            or not 0 <= left.reg < target.reg
            or "[" in left.text
            or left.text not in self.captured
        ):
            return False
        # The right operand can replace the captured local. A separate
        # MOVE would indicate an earlier snapshot and must survive.
        op = self.ssa.cfg.code[target.pc]
        if expr.kind == "index":
            return op.name == "GETTABLE" and (op.b, op.c) == (left.reg, target.reg)
        if op.name in ("EQ", "LT", "LE"):
            return _comparison_inputs(op) == (left.reg, target.reg)
        return op.name in BINARY and (op.b, op.c) == (left.reg, target.reg)

    def _jit_guarded_store_slot(self, prev: Statement, store: Statement, ref: Expr) -> bool:
        """Find receiver and RHS locals still allocated at an independent guard."""
        jit = self.jit
        ssa = self.ssa
        cfg = ssa.cfg
        if jit is None or jit.call_gap or not 0 <= store.pc < len(cfg.code):
            return False
        put = cfg.code[store.pc]
        if (
            put.name != "SETTABLE"
            or put.b < put.rk_base
            or not isinstance(jit.constants[put.b - put.rk_base], bytes)
            or put.c > put.a + 1
            or not (ref.reg == put.a or ref.reg == put.c == put.a + 1)
            or ref.pc != put.pc
            or put.pc + 3 >= len(cfg.code)
            or cfg.owner[prev.pc] != cfg.owner[put.pc]
        ):
            return False
        test, jump, arm = cfg.code[put.pc + 1 : put.pc + 4]
        base = jit.jit_jump_bases.get(jit.native_pcs[jump.pc])
        if (
            test.name != "TEST"
            or test.a >= put.a
            or cfg.owner[test.pc] != cfg.owner[put.pc]
            or jump.name != "JMP"
            or jump.target is None
            or jump.target <= arm.pc
            or base is None
            or base not in (put.a + 1, put.a + 2)
            or base <= ref.reg
            or (block := cfg.blocks.get(arm.pc)) is None
            or block.predecessors != [cfg.owner[test.pc]]
        ):
            return False

        # The guard reads a lower local. Its native JMP records the live
        # frame, and the arm's call starts at that same first free slot.
        if self.method_base(arm.pc) != base and not self.starts_call(arm.pc, base):
            return False
        receiver = ssa.reads[put.pc].get(put.a)
        if receiver is None or not receiver[1]:
            return False
        call = cfg.code[ssa.lifetimes[receiver][0]]
        if (
            (call.name, call.a, call.c) != ("CALL", put.a, 2)
            or cfg.owner[call.pc] != cfg.owner[put.pc]
            or (callee := ssa.reads[call.pc].get(put.a)) is None
            or not callee[1]
        ):
            return False
        lookup = ssa.lifetimes[callee][0]
        return (
            lookup > 0
            and cfg.owner[lookup - 1] == cfg.owner[call.pc]
            and self.method_base(lookup - 1) == put.a
            and (saved := cfg.code[lookup - 1]).a in ssa.reads[call.pc]
            and ssa.reads[call.pc][saved.a] == ssa.writes[saved.pc].get(saved.a)
            and (ref.reg == put.a or (call.pc < prev.start and prev.last + 1 == put.pc))
        )

    def _published_value(self, prev: Statement, store: Statement, ref: Expr) -> bool:
        """Check that a stored value still has a strong reference in a local."""
        cfg = self.ssa.cfg
        if (
            self.stack_version
            or self.delayed_method
            or prev.rhs[0].kind in ("literal", "wrapped")
            or (prev.rhs[0].kind == "table" and prev.pc != prev.rhs[0].pc)
            or store.kind != "store"
            or len(store.lhs) != 1
            or store.rhs != (ref,)
            or prev.last + 1 != store.start
            or store.pc != ref.pc
        ):
            return False
        op, left = cfg.code[store.pc], store.lhs[0]
        reg = ref.reg
        if (
            op.name not in ("SETTABLE", "SETFIELD", "SETI")
            or op.version < "5.1"
            or op.c != reg
            or (op.modern and op.k)
            or left.kind not in ("field", "index")
            or (
                left.kind == "index"
                and left.args[1].kind != "literal"
                and not (
                    left.args[1].kind == "reg"
                    and left.args[1].pc == op.pc
                    and left.args[1].reg == op.b < reg
                    and op.name == "SETTABLE"
                )
            )
            or left.args[0].kind != "reg"
            or not 0 <= left.args[0].reg == op.a < reg
        ):
            return False
        # A temporary would be reused immediately. An independent
        # expression starting one slot higher proves the local is still
        # live even if it was stored only once (e.g. into a weak table).
        # Skip simple assignments to lower locals and inline captures.
        for pc in range(op.pc + 1, min(op.pc + 16, len(cfg.code))):
            if cfg.owner[pc] != cfg.owner[op.pc]:
                break
            if pc in cfg.bindings:
                continue
            nxt = cfg.code[pc]
            if (
                pc == op.pc + 1
                and nxt.name == "JMP"
                and (dest := nxt.target) is not None
                and pc + 1 < dest < len(cfg.code)
                and cfg.owner[pc + 1] not in cfg.idom
                and cfg.idom.get(dest) == cfg.owner[pc]
                and not any(cfg.owner[t] in cfg.idom for t in range(pc + 1, dest))
            ):
                # A source goto can skip a complete dead block. Only
                # the first live expression tells us whether the
                # published value is still held in a local.
                return (
                    cfg.code[dest].a == reg + 1
                    and self.starts_above(reg, dest)
                    and reg + 1 in self.ssa.writes[dest]
                )
            if (
                pc == op.pc + 1
                and (nxt.name == "TEST" or nxt.semantic in COMPARE)
                and all(r < reg for r in cfg.effects[pc].reads)
                and pc + 2 < len(cfg.code)
                and cfg.code[pc + 1].name == "JMP"
                and (other := cfg.code[pc + 1].target) is not None
                and pc + 2 < other < len(cfg.code)
            ):
                # A test of lower locals needs no scratch register.
                # Both successors must still allocate above the value.
                return all(
                    self.starts_above(reg, arm) and cfg.code[arm].a == reg + 1
                    for arm in (pc + 2, other)
                )
            if nxt.semantic not in (
                "GETGLOBAL",
                "GETTABUP",
                "GETTABLE",
                "GETUPVAL",
                "NEWTABLE",
                "LOADK",
                "LOADBOOL",
                "MOVE",
                "CLOSURE",
                "SELF",
            ):
                break
            if nxt.a < reg:
                # SELF also writes A+1. A callee or address loaded
                # below this slot can immediately reclaim it as part
                # of the same expression's argument window.
                if nxt.semantic not in ("LOADK", "LOADBOOL", "CLOSURE"):
                    break
                continue
            if (base := self.method_base(pc)) is not None:
                return base == reg + 1
            return nxt.a == reg + 1 and self.starts_above(reg, pc)
        return False

    def _saved_rhs(self, prev: Statement, store: Statement, ref: Expr) -> bool:
        """Look for a value bound before the compiler saw its assignment target."""
        if (
            store.kind != "store"
            or len(store.lhs) != 1
            or store.rhs != (ref,)
            or prev.last + 1 != store.start
            or store.pc != ref.pc
        ):
            return False
        code = self.ssa.cfg.code
        op, left = code[store.pc], store.lhs[0]
        if left.kind == "name":
            if op.name not in ("SETGLOBAL", "SETTABUP"):
                return False
        elif left.kind == "field" or (left.kind == "index" and left.args[1].kind == "literal"):
            if op.name not in ("SETTABLE", "SETFIELD") or op.c != ref.reg or (op.modern and op.k):
                return False
            base = left.args[0]
            if base.kind != "reg" or not 0 <= base.reg == op.a < ref.reg:
                return False
            owner = self.ssa.reads[op.pc].get(base.reg)
            if owner and owner[1]:
                at = self.ssa.lifetimes[owner][0]
                if self.jit and at in self.jit.templates:
                    # A reserved key, or a template that only entered
                    # the pool during value setup, belongs to the
                    # constructor. A previously created record may
                    # instead be receiving an independently saved RHS.
                    hint = self.jit.jit_tables[at]
                    # A child initialized with a literal prefix can receive
                    # a call result just before its parent takes it. The
                    # next child must reuse the first child's register.
                    if (
                        prev.rhs[0].kind in ("call", "method")
                        and op.a + 1 == ref.reg
                        and op.pc + 2 < len(code)
                        and at + 1 == prev.start
                        and at in self.string_templates
                        and not hint.capacity
                        and self.ssa.uses.get(owner) == [op.pc, op.pc + 1]
                        and self.ssa.cfg.owner[at] == self.ssa.cfg.owner[op.pc + 2]
                        and (parent := code[op.pc + 1]).name == "SETTABLE"
                        and parent.c == op.a
                        and parent.a < op.a
                        and parent.b >= parent.rk_base
                        and code[op.pc + 2].name == "NEWTABLE"
                        and code[op.pc + 2].a == op.a
                        and self._field_order(prev, store) == "value"
                    ):
                        return False
                    if (
                        _key(left) in self.reserved_keys.get(at, {})
                        or (self.legacy_order is not None and store.pc in self.legacy_order.stores)
                        or hint.previous_object_pc > self.jit.native_pcs[at]
                        or not self.jit.templates[at]
                        or at in self.private_arguments
                        or op.pc in self.record_fields
                        or (
                            prev.rhs[0].kind not in ("call", "method")
                            and store.pc + 1 < len(code)
                            and code[store.pc + 1].semantic != "RETURN"
                            and not self.starts_above(ref.reg, store.pc + 1)
                        )
                    ):
                        return False
                if not self.jit and code[at].name == "NEWTABLE":
                    # A name in a surrounding record can be read first
                    # by a nested value. Stay inside an unfilled record.
                    _, capacity = _table_sizes(code[at])
                    if capacity and len(self.table_keys.get(at, ())) < capacity:
                        return False
        else:
            return False
        if self.final_slots == ref.reg + 1 and (
            store.pc == len(code) - 2
            or (store.pc == len(code) - 3 and code[store.pc + 1].semantic == "RETURN")
        ):
            return True
        if (
            not self.jit
            and prev.rhs[0].kind == "function"
            and store.pc + 1 < len(code)
            and (following := code[store.pc + 1]).name
            in ("GETGLOBAL", "GETTABUP", "GETUPVAL", "NEWTABLE", "CLOSURE")
            and following.a == ref.reg + 1
            and following.pc not in self.targets
        ):
            # A closure has its own constant pool. The enclosing
            # function can still reveal the binding at its next fetch.
            return True
        if self.jit and left.kind == "name":
            # GSET interns its own name at the store.
            return False
        return self._field_order(prev, store) == "value"

    def _closed_argument_names(self, sequence: Expr, pc: int) -> set[str]:
        """Identify scratch reads in slots whose previous cells have been closed."""
        if not self.visible or self.stack_version or self.delayed_method or pc < 0:
            return set()
        ssa = self.ssa
        cfg = ssa.cfg
        candidates: set[str] = set()
        blocked: set[str] = set()
        for node in sequence.walk():
            if node.kind != "reg" or node.text not in self.captured:
                continue
            reg = node.reg
            if (
                reg >= 0
                and pc < node.pc
                and "[" not in node.text
                and reg in self.first_capture
                and (value := ssa.reads[node.pc].get(reg)) is not None
                and value[1]
                and self.first_capture[reg] < (start := ssa.lifetimes[value][0]) <= pc
                and ssa.writes[start].get(reg) == value
                and cfg.owner[start] == cfg.owner[pc] == cfg.owner[node.pc]
                and not (self.visible[start] | self.visible[pc] | self.visible[node.pc])
                & (1 << reg)
            ):
                candidates.add(node.text)
            else:
                # The evaluation-order check works by spelling. Every
                # occurrence must refer to a private value in this block.
                blocked.add(node.text)
        return candidates - blocked

    def _fold(self, prev: Statement, s: Statement) -> bool:
        if prev.kind == "self" and s.rhs:
            return self._method(prev, s)
        if prev.kind != "assign" or len(prev.rhs) != 1 or not prev.lhs:
            return False
        if len(prev.lhs) > 1:
            cfg = self.ssa.cfg
            if (
                cfg.code[prev.pc].name == "LOADNIL"
                and not self.stack_version
                and self._nil_arguments(prev, s)
            ):
                return True
            # A generic for consumes exactly three or four iterator results.
            if (
                s.kind == "forin"
                and len(prev.lhs) == len(s.rhs)
                and all(
                    a.kind == b.kind == "reg"
                    and a.reg == b.reg
                    and (
                        a.text not in self.captured
                        or self._private_iterator_result(prev, s, a.reg)
                        or (
                            self.register_windows
                            and s.dest is not None
                            and s.dest + 2 < len(self.ssa.writes)
                            and not self.observed(a, s.dest + 1)
                            and s.dest + 2 in cfg.blocks
                            and (
                                a.reg not in cfg.blocks[s.dest + 2].live_in
                                or self._iterator_self_capture(s.dest, a.reg) is not None
                            )
                        )
                    )
                    for a, b in zip(prev.lhs, s.rhs, strict=True)
                )
            ):
                s.rhs = prev.rhs
                return True
            return False
        reg = prev.lhs[0].reg
        if reg < 0:
            return False
        value = prev.rhs[0]
        if value.kind == "table" and self._table(prev, s):
            return True
        if (
            value.kind == "table"
            and s.kind == "store"
            and len(s.rhs) == 1
            and s.rhs[0].kind == "reg"
            and s.rhs[0].reg == reg
            and s.lhs[0].kind in ("field", "index")
            and self.ssa.cfg.code[prev.pc].name == "NEWTABLE"
            and (owner := self.ssa.writes[prev.pc].get(reg)) is not None
            and self.ssa.reads[s.pc].get(reg) == owner
            and len(self.ssa.uses.get(owner, ())) > 1
        ):
            # A conditional can save a second reference. Even when
            # that arm is skipped, the first reference must live until
            # the compiler reuses its slot.
            self.published_values.add(prev.pc)
        if prev.lhs[0].text in self.local_names:
            return False
        # Substitution in a predicate with an edge assignment would duplicate its source.
        if any(reg in stmt.regs() for stmt in s.body):
            return False
        exprs = (*s.lhs, *s.rhs) if s.kind in ("store", "setlist", "setmap") else s.rhs
        matches = [node for expr in exprs for node in expr.walk() if node.reg == reg]
        if len(matches) != 1 or not self._single_use(prev, reg, matches[0]):
            return False
        target = matches[0]
        edge = (prev.pc, target.pc)
        if edge in self.retained_slots:
            return False
        if s.kind == "return" and self.returned_local(prev, s):
            self.retained_slots.add(edge)
            return False
        if (
            target.pc in self.generic_iterators
            and value.kind in ("reg", "name")
            and value.text in ("pairs", "next")
        ):
            # This MOV comes from an ordinary local. Substituting a
            # specialized iterator's spelling would force ISNEXT here,
            # even though the compiler deliberately emitted ITERC.
            self.retained_slots.add(edge)
            return False
        if s.kind == "store" and self._jit_guarded_store_slot(prev, s, target):
            self.retained_slots.add(edge)
            return False
        if s.kind == "store" and self._published_value(prev, s, target):
            self.published_values.add(prev.pc)
            self.retained_slots.add(edge)
            return False
        if self.register_windows and self.infer_order and self._saved_rhs(prev, s, target):
            self.retained_slots.add(edge)
            return False
        if value.kind == "function" and s.kind == "store" and s.lhs[0].kind == "name":
            # A global store ends the folding window. Only earlier
            # assignments still present here can reserve a local slot.
            # Count the finished prefix once, excluding this closure.
            while self.global_prefix < len(self.output) - 1:
                item = self.output[self.global_prefix]
                if item.kind == "assign":
                    self.earlier_locals.update(v.text for v in item.lhs if v.kind == "reg")
                self.global_prefix += 1
        # FNEW records captures on the child. Lowering also inserts
        # bookkeeping words for them, so this native two-word idiom can
        # be longer than the zero-capture compiler pattern. A later
        # capture of this slot cannot see an earlier temporary.
        direct_jit = (
            self.jit is not None
            and value.kind == "function"
            and self.ssa.cfg.code[prev.pc].name == "CLOSURE"
            and self.ssa.cfg.code[s.pc].name == "SETGLOBAL"
            and prev.last == s.pc - 1
            and (prev.pc < prev.last or reg in self.first_capture)
            and not self.observed(target, s.pc)
            and edge not in self.guidance.retain
        )
        if (
            (edge in self.guidance.declarations or direct_jit)
            and value.kind == "function"
            and s.kind == "store"
            and s.lhs[0].kind == "name"
            and s.rhs == (target,)
        ):
            # A global function declaration assigns once, after creation.
            # The slot is neither captured as a local nor subsequently read.
            s.kind = "definition"
            s.rhs = prev.rhs
            if edge in self.guidance.declarations:
                self.guidance.record(target.pc, "function-declaration")
            return True
        if edge in self.guidance.retain:
            self.guidance.record(self.guidance.retain[edge], "retain-binding")
            return False
        if self.infer_order and (
            self._copied_binding(prev, target)
            or (self.register_windows and self._reserved_slot(prev, target, s))
        ):
            self.retained_slots.add((prev.pc, s.pc))
            return False
        if self.infer_order and self.register_windows and s.kind == "branch":
            # Check substitution against source evaluation order. Commit
            # the new spelling only if all of the usual guards pass.
            exprs = (self._ordered_test(prev, s, target),)
        if self.stack_version:
            # Before 5.0 parentheses around a final call do not force a
            # single return. Preserve the assignment that fixes its arity.
            if value.kind in ("call", "method") and (
                (s.kind == "return" and s.rhs[-1] is target)
                or (
                    self.stack_version == "4.0"
                    and any(
                        node.kind in ("call", "method")
                        and len(node.args) > 1
                        and node.args[-1] is target
                        for expr in exprs
                        for node in expr.walk()
                    )
                )
            ):
                return False
            # Historical Lua requires a name (or a suffix chain on a
            # name) to begin a call or an indexing expression.
            prefix = value.kind in ("reg", "name", "index", "field") or (
                self.stack_version >= "3.1" and value.kind in ("call", "method")
            )
            if not prefix and any(
                node.kind in ("field", "index", "call", "method") and node.args[0] is target
                for expr in exprs
                for node in expr.walk()
            ):
                return False
        if (
            s.kind == "branch"
            and self.ssa.cfg.code[prev.pc].name in ("AND", "OR")
            and value.kind == "bin"
            and value.args[1].kind == "literal"
        ):
            # Luau may eliminate an entire constant-valued condition,
            # including the observable lookup on its left. Preserve the
            # materialization performed by ANDK or ORK before the test.
            return False
        if value.kind not in ("reg", "literal") and any(
            part.kind == "bin"
            and part.text in ("and", "or")
            and any(node is target for node in part.args[1].walk())
            for expr in exprs
            for part in expr.walk()
        ):
            # Both registers of a Luau AND/OR have already been evaluated.
            return False
        literal_operation = False
        if value.kind == "literal":
            # PUC-Lua still emits a test for 'if false' and 'if nil'.
            # A following expression starting at that slot distinguishes
            # the scratch value from a named flag below the arm's frame.
            test_literal = (
                s.kind == "branch"
                and self.register_windows
                and not self.jit
                and value.text in ("false", "nil")
                and prev.start == prev.pc == target.pc - 1
                and self.ssa.cfg.code[target.pc].name == "TEST"
                # An earlier predicate can jump to the alternative of
                # a larger operand-valued expression in this same slot.
                and target.pc + 2 not in self.targets
                and (self.reclaimed(reg, target.pc + 2) or self._literal_testset_arm(reg, s))
            )
            # Folding a constant across a test or into a constant-only
            # operation lets the next compiler delete that entire operation.
            # Keep the original register in these cases, especially for
            # floating-point and version-dependent arithmetic.
            if s.kind == "branch" and s.rhs[0] is target and not test_literal:
                return False
            for expr in exprs:
                for part in expr.walk():
                    if part.kind == "un" and part.args[0] is target and not test_literal:
                        unary = self.ssa.cfg.code[target.pc]
                        load = self.ssa.cfg.code[prev.pc]
                        if (
                            unary.modern
                            and unary.name == "LEN"
                            and unary.a == unary.b == reg
                            and prev.last + 1 == unary.pc
                            and load.name in ("LOADK", "LOADKX")
                            and value.text.startswith('"')
                        ):
                            # PUC Lua 5.4 and 5.5 compile a string length
                            # as a constant load followed by an in-place LEN.
                            continue
                        # These compilers deliberately materialize -0.0
                        # as a zero load and a runtime negation. Preserve
                        # the floating spelling on integer-aware Lua.
                        if (
                            self.register_windows
                            and unary.name == "UNM"
                            and unary.a == unary.b == reg
                            and target.pc == prev.pc + 1
                            and (
                                (self.jit and value.text == "0")
                                or (unary.version >= "5.3" and value.text == "0.0")
                            )
                        ):
                            continue
                        return False
                    if (
                        part.kind == "bin"
                        and part.text == "-"
                        and part.args[1] is target
                        and (
                            self.stack_version == "4.0"
                            or (self.ssa.cfg.code[prev.pc].modern and value.text == "0")
                        )
                    ):
                        # Lua 4.0 ADDI invokes a different tag method. In
                        # 5.4+ ADDI 0 also loses the sign of -0.0 minus 0.
                        return False
                    if (
                        part.kind == "bin"
                        and any(a is target for a in part.args)
                        and any(a.kind == "literal" for a in part.args)
                    ):
                        # Historical compilers retain operations on small
                        # literals. Restrict the exception to the tested
                        # numeric domain and only a direct instruction.
                        if (
                            target.pc in self.guidance.literal
                            and self.stack_version
                            and part.text in ("+", "*", "/")
                            and all(
                                len(x.text) <= 3 and x.text.isdecimal() and 0 < int(x.text) <= 255
                                for x in (value, *(a for a in part.args if a is not target))
                            )
                        ):
                            literal_operation = True
                            continue
                        return False
        mutable = value.kind == "name" or (value.kind == "reg" and value.text in self.captured)
        # Preserve provenance when the compiler database has a matching
        # lookup. Slot-based rules below are specific to the consumer.
        eager_global = False
        eager_receiver = value.kind == "name" and self._receiver_store(prev, s, target)
        if mutable:
            # Compilers can use an existing slot for the left operand of a
            # binary operator, table access or constructor pair. A call or
            # metamethod in the right operand may mutate that slot first.
            for expr in exprs:
                for part in expr.walk():
                    if (
                        part.kind in ("bin", "index", "pair")
                        and len(part.args) == 2
                        and part.args[0] is target
                        and part.args[1].kind not in ("literal", "reg")
                    ):
                        if eager_receiver and part is s.lhs[0]:
                            continue
                        if (
                            part.kind in ("bin", "index")
                            and value.kind == "name"
                            and part.args[1].kind in ("name", "call")
                            and edge in self.guidance.ordered
                        ):
                            eager_global = True
                            continue
                        if (
                            self.register_windows
                            and part.kind == "index"
                            and value.kind == "name"
                            and (
                                self.ssa.cfg.code[prev.pc].name == "GETUPVAL"
                                or (
                                    self.infer_order
                                    and self.ssa.cfg.code[prev.pc].name in ("GETGLOBAL", "GETTABUP")
                                )
                            )
                            and self.ssa.cfg.code[target.pc].name == "GETTABLE"
                            and self.ssa.cfg.code[target.pc].a <= reg
                            and self.ssa.cfg.code[target.pc].b == reg
                        ):
                            # The global or upvalue base is loaded into
                            # the target before the key is evaluated.
                            # A captured local can instead be read in place.
                            continue
                        if (
                            self.paired_tests
                            and part.kind == "bin"
                            and value.kind == "name"
                            and self.ssa.cfg.code[prev.pc].name in ("GETUPVAL", "GETGLOBAL")
                            and (binary := self.ssa.cfg.code[target.pc]).semantic in BINARY
                            and binary.a <= reg == binary.b
                            and binary.c == reg + 1
                        ):
                            # Both inputs occupy temporary slots. A 5.1
                            # global or upvalue is read before evaluating
                            # the right operand, even when it can call Lua.
                            continue
                        if (
                            self.register_windows
                            and self.infer_order
                            and part.kind == "bin"
                            and value.kind == "name"
                            and self.ssa.cfg.code[prev.pc].name
                            in ("GETUPVAL", "GETGLOBAL", "GETTABUP")
                            and (test := self.ssa.cfg.code[target.pc]).name in ("EQ", "LT", "LE")
                            and set(_comparison_inputs(test)) == {reg, reg + 1}
                        ):
                            # Unlike an in-place local read, a global or
                            # upvalue takes its own slot before the right
                            # operand of this comparison is evaluated.
                            continue
                        return False
        if value.kind != "literal" and not (
            value.kind == "reg" and value.text not in self.captured
        ):
            # Assigning a field evaluates its base and key, without reading the field.
            if s.kind == "store" and s.lhs[0].kind in ("field", "index"):
                address = s.lhs[0].args
                # A closure literal binds the current locals but does not run
                # its body. A direct register address and a simple key require
                # no lookup before the store, even when the table is captured.
                direct_closure = (
                    value.kind == "function"
                    and self.stack_version is None
                    and s.rhs == (target,)
                    and address[0].kind == "reg"
                    and all(
                        arg.kind == "literal" or (arg.kind == "reg" and "[" not in arg.text)
                        for arg in address
                    )
                )
                # SETTABUP reads its upvalue receiver at the store. A
                # proven scratch value can move into the RHS without
                # changing when that read or the write occurs.
                if (
                    direct_closure
                    or self._direct_upvalue_table_write(prev, s, target)
                    or self._direct_upvalue_field_call(prev, s, target)
                ):
                    exprs = s.rhs
                else:
                    exprs = (*address, *s.rhs)
            elif (
                s.kind == "store"
                and s.lhs[0].kind == "name"
                and s.rhs == (target,)
                and target.text not in self.captured
                and target.text not in self.earlier_locals
                and self.ssa.cfg.code[s.pc].name == "SETGLOBAL"
                and self.ssa.cfg.code[s.pc].version == "5.1"
                and not self.delayed_method
                and (
                    value.kind == "table"
                    or (
                        value.kind == "function"
                        and self.ssa.cfg.code[prev.pc].name == "CLOSURE"
                        and prev.pc < prev.last == s.pc - 1
                    )
                )
            ):
                # Lua 5.1 inline capture words belong to CLOSURE. Keeping a
                # scratch local for this single store shifts the register of
                # the next declaration. A global store has no evaluated key.
                exprs = s.rhs
            elif (
                s.kind == "store"
                and s.lhs[0].kind == "name"
                and (self.stack_version or self._direct_name_write(prev, s, target))
            ):
                exprs = s.rhs
            sequence = Expr("list", args=exprs)
            if not _before(
                sequence, target, self.captured, self.delayed_method
            ) and not self._late_local_read(exprs, target, prev):
                # An eventual capture does not make the current callee or
                # the address of a private table write observable yet.
                if (
                    (
                        not self.register_windows
                        and not (
                            self.ssa.cfg.code[prev.pc].version >= "5.2"
                            and not self.delayed_method
                            and not self.stack_version
                            and self.ssa.cfg.owner[prev.pc] == self.ssa.cfg.owner[target.pc]
                        )
                    )
                    or not self.first_capture
                    or not (
                        any(expr.kind in ("call", "concat") for expr in s.rhs)
                        or s.kind in ("for", "forin", "setlist", "branch")
                        or (s.kind == "store" and s.lhs[0].kind in ("field", "index"))
                        or (s.kind == "return" and len(s.rhs) > 1)
                    )
                ):
                    return False
                early = {
                    node.text
                    for node in sequence.walk()
                    if node.kind == "reg" and s.last < self.first_capture.get(node.reg, 0)
                }
                early.update(self._closed_argument_names(sequence, prev.pc))
                if not early or not _before(sequence, target, self.captured - early, False):
                    return False
        if len(prev.lhs) == 1 and value.expand:
            value = value.single()
        # The same producer can become a constructor key, value or
        # nested argument. Carry its origin on either side of the store.
        if value.pc < 0 or prev.start != prev.last:
            value = replace(value, span=(prev.start, prev.last))
        if s.kind in ("store", "setlist", "setmap"):
            # Lua may defer reading a local or upvalue used as an assignment
            # base/key until after evaluating the RHS. A preceding MOVE can
            # be an intentional snapshot of the binding across those effects.
            if any(node is target for e in s.lhs for node in e.walk()):
                if value.kind == "table":
                    return False
                direct_method = (
                    self.stack_version is not None
                    and self.stack_version < "3.1"
                    and value.kind == "name"
                    and len(s.rhs) == 1
                    and s.rhs[0].kind == "function"
                    and s.lhs[0].kind == "index"
                    and s.lhs[0].args[0] is target
                    and s.lhs[0].args[1].kind == "literal"
                )
                # A bare global prefix of a fixed field is read before
                # the RHS on 5.1. Do not extend this to locals or upvalues,
                # whose values may change before the actual field write.
                global_prefix = (
                    value.kind == "name"
                    and self.ssa.cfg.code[prev.pc].name == "GETGLOBAL"
                    and self.ssa.cfg.code[prev.pc].version == "5.1"
                    and not self.delayed_method
                    and (
                        s.lhs[0].kind == "field"
                        or (
                            s.lhs[0].kind == "index"
                            and s.lhs[0].args[1].kind == "literal"
                            and self.register_windows
                        )
                    )
                    and s.lhs[0].args[0] is target
                )
                # A computed key is discharged before parsing the value.
                # Only a global/upvalue load is known
                # to be eager here. A MOVE can snapshot a mutable local.
                eager_key = (
                    self.register_windows
                    and value.kind == "name"
                    and self.ssa.cfg.code[prev.pc].name in ("GETUPVAL", "GETGLOBAL", "GETTABUP")
                    and s.lhs[0].kind == "index"
                    and s.lhs[0].args[1] is target
                    and (write := self.ssa.cfg.code[target.pc]).name == "SETTABLE"
                    and write.a < reg == write.b
                )
                if mutable and not (direct_method or global_prefix or eager_receiver or eager_key):
                    return False
            s.lhs = tuple(e.substitute(target, value) for e in s.lhs)
        if self.jit and value.kind == "table":
            value = self.complete_table(prev.pc, value)
        if s.kind == "branch" and self.register_windows:
            s.rhs = exprs
        s.rhs = tuple(e.substitute(target, value) for e in s.rhs)
        if literal_operation:
            self.guidance.record(target.pc, "literal-operation")
        if eager_global:
            self.guidance.record(target.pc, "inline-global")
        return True

    def _ordered_test(self, tmp: Statement, branch: Statement, ref: Expr) -> Expr:
        """Recover a reversed comparison from two temporaries or the constant pool."""
        op = self.ssa.cfg.code[ref.pc]
        test = branch.rhs[0]
        if ref.pc in self.guidance.reversed or ref.pc in self.order_conflicts:
            return test
        comparison = test.args[0] if test.kind == "un" and test.text == "not " else test
        if comparison.kind != "bin":
            return test
        left, right = comparison.args
        if (
            op.name == "EQK"
            and op.modern
            and comparison.text in ("==", "~=")
            and left is ref
            and right.kind == "literal"
            and self._constant_order(tmp, ref.pc, op.b) == "key"
        ):
            # EQK always encodes the literal on the right, even when
            # the parser interned it before the evaluated operand.
            return test.substitute(comparison, replace(comparison, args=(right, left)))
        if op.name not in ("LT", "LE") or comparison.text not in ("<", "<="):
            return test
        first, second = _comparison_inputs(op)
        if (
            right is ref
            and second == ref.reg
            and first == ref.reg + 1
            and first < op.rk_base
            and tmp.last + 1 == branch.start
            and left.kind != "reg"
            and (value := self.ssa.reads[ref.pc].get(first)) is not None
            and self.ssa.lifetimes[value][0] >= branch.start
        ):
            # Both operands were computed, in increasing slot order,
            # yet the comparison consumes them in decreasing order.
            if left.kind == "literal":
                # A large immediate occupies a second register. Its
                # load follows the field lookup or call on the left of
                # the original > or >= expression.
                swap = (
                    op.modern
                    and ref.pc == branch.start + 1
                    and self.ssa.cfg.code[branch.start].name in ("LOADI", "LOADF", "LOADK")
                    and self.ssa.lifetimes[value] == (branch.start, ref.pc)
                    and self.ssa.uses.get(value) == [ref.pc]
                )
            elif self.jit:
                jump = self.jit.native_pcs[ref.pc + 1]
                swap = self.jit.jit_jump_bases.get(jump, ref.reg + 1) <= ref.reg
            else:
                after = ref.pc + 2
                swap = (
                    after < len(self.ssa.writes)
                    and ref.reg in self.ssa.writes[after]
                    and ref.reg not in self.ssa.reads[after]
                ) or (
                    self.final_slots == ref.reg
                    and after == len(self.ssa.writes) - 2
                    and self.ssa.cfg.code[after].name in ("RETURN", "RETURN1", "RETURN0")
                )
        elif self.jit or op.modern:
            return test
        elif left.kind == "literal" and right is ref and op.b >= op.rk_base:
            swap = self._constant_order(tmp, ref.pc, op.b - op.rk_base) == "value"
        elif right.kind == "literal" and left is ref and op.c >= op.rk_base:
            swap = self._constant_order(tmp, ref.pc, op.c - op.rk_base) == "key"
        else:
            return test
        # luaK_infix interns the left operand before evaluating the
        # right. codecomp then swaps the registers for > and >=.
        # Reverse only that swap, never the boolean polarity of LT/LE.
        if not swap:
            return test
        symbol = ">" if comparison.text == "<" else ">="
        restored = replace(comparison, text=symbol, args=(right, left))
        return test.substitute(comparison, restored)

    def _nil_fields(self, prev: Statement, flush: Statement, offset: int) -> tuple[Expr, ...]:
        """Match consecutive private nils against one physical list batch."""
        width = len(prev.lhs)
        if (
            prev.kind != "assign"
            or prev.local
            or prev.pc < 0
            or len(prev.rhs) != 1
            or prev.rhs[0].kind != "literal"
            or prev.rhs[0].text != "nil"
            or self.ssa.cfg.code[prev.pc].name != "LOADNIL"
            or flush.pc < 0
            or self.ssa.cfg.code[flush.pc].name not in ("SETLIST", "SETLISTO")
            or self.jit
            or self.delayed_method
            or self.stack_version
            or not 0 <= offset <= len(flush.rhs) - width
            or (prev.pc, flush.pc) in self.guidance.retain
        ):
            return ()
        slots = flush.rhs[offset : offset + width]
        if any(
            dest.kind != "reg"
            or dest.text in self.captured
            or dest.text in self.local_names
            or ref.reg != dest.reg
            or ref.pc != flush.pc
            or not self._single_use(prev, dest.reg, ref)
            for ref, dest in zip(slots, prev.lhs, strict=True)
        ):
            return ()
        return (replace(prev.rhs[0], pc=prev.pc),) * width

    def _nil_return_slots(self, prev: Statement, ret: Statement) -> tuple[Expr, ...]:
        """Match a physical LOADNIL range to private fixed return operands."""
        if (
            not self.register_windows
            or prev.kind != "assign"
            or prev.local
            or prev.pc < 0
            or len(prev.lhs) < 2
            or len(prev.rhs) != 1
            or prev.rhs[0].kind != "literal"
            or prev.rhs[0].text != "nil"
            or self.ssa.cfg.code[prev.pc].name != "LOADNIL"
            or ret.kind != "return"
            or ret.pc < 0
            or (prev.pc, ret.pc) in self.guidance.retain
            or (prev.pc, ret.pc) in self.retained_slots
        ):
            return ()
        op = self.ssa.cfg.code[ret.pc]
        offset, width = prev.lhs[0].reg - op.a, len(prev.lhs)
        if op.name != "RETURN" or not 0 <= offset <= len(ret.rhs) - width:
            return ()
        slots = ret.rhs[offset : offset + width]
        if any(
            dest.text in self.captured
            or dest.text in self.local_names
            or ref.reg != dest.reg
            or ref.pc != ret.pc
            or not self._single_use(prev, dest.reg, ref)
            for ref, dest in zip(slots, prev.lhs, strict=True)
        ):
            return ()
        return slots

    def _nil_arguments(self, prev: Statement, s: Statement) -> bool:
        """A single LOADNIL can supply consecutive arguments, results or list fields."""
        if any(x.text in self.local_names for x in prev.lhs):
            return False
        captured = [dest for dest in prev.lhs if dest.text in self.captured]
        first, width = prev.lhs[0].reg, len(prev.lhs)
        cfg = self.ssa.cfg
        if s.kind == "setlist" and s.pc >= 0:
            offset = first - self.ssa.cfg.code[s.pc].a - 1
            if fields := self._nil_fields(prev, s, offset):
                s.rhs = (*s.rhs[:offset], *fields, *s.rhs[offset + width :])
                return True
        if slots := self._nil_return_slots(prev, s):
            offset = first - self.ssa.cfg.code[s.pc].a
            nils = (replace(prev.rhs[0], pc=prev.pc),) * len(slots)
            s.rhs = (*s.rhs[:offset], *nils, *s.rhs[offset + len(slots) :])
            return True
        for expr in s.rhs:
            for call in expr.walk():
                if call.kind not in ("call", "method"):
                    continue
                if captured:
                    # A later closure can reuse the same physical registers.
                    # Check the native call window and reaching definitions
                    # before treating those earlier slots as literal arguments.
                    if (
                        not self.paired_tests
                        or self.jit
                        or prev.local
                        or not self.visible
                        or not prev.pc < call.pc
                        or cfg.owner[prev.pc] != cfg.owner[call.pc]
                        or (op := cfg.code[call.pc]).name not in ("CALL", "TAILCALL")
                        or not op.a < first
                        or first + width > op.a + op.b
                        or (prev.pc, call.pc) in self.guidance.retain
                        or any(
                            call.pc >= self.first_capture.get(dest.reg, 0)
                            or (self.visible[prev.pc] | self.visible[call.pc]) & (1 << dest.reg)
                            for dest in captured
                        )
                    ):
                        continue
                for index, arg in enumerate(call.args[1:], 1):
                    if arg.reg != first or index + width > len(call.args):
                        continue
                    slots = call.args[index : index + width]
                    if not all(
                        ref.reg == dest.reg
                        and ref.pc == arg.pc
                        and self._single_use(prev, dest.reg, ref)
                        for ref, dest in zip(slots, prev.lhs, strict=True)
                    ):
                        continue
                    nil = replace(prev.rhs[0], pc=prev.pc)
                    args = call.args[:index] + (nil,) * width + call.args[index + width :]
                    new = replace(call, args=args)
                    s.rhs = tuple(e.substitute(call, new) for e in s.rhs)
                    return True
        return False

    def _saved_method(self, items: list[Statement], stop: int, s: Statement) -> int:
        """Match receiver copies and report how many statements the call absorbed."""
        if stop < 2:
            return 0
        saved, lookup = items[stop - 2], items[stop - 1]
        cfg = self.ssa.cfg
        if (
            saved.kind != "assign"
            or lookup.kind != "assign"
            or saved.pc + 1 != lookup.start
            or lookup.start in self.targets
            or cfg.owner[saved.pc] != cfg.owner[lookup.pc]
            or cfg.code[saved.pc].name != "MOVE"
            or cfg.code[lookup.pc].name != "GETTABLE"
        ):
            return 0
        field = lookup.rhs[0]
        op = cfg.code[lookup.pc]
        count = 2
        if self.jit:
            if field.kind == "index" and not field.text and field.args[1].kind == "literal":
                # The index can come from TGETS or from KSTR + TGETV.
                load = cfg.code[lookup.start]
                if op.c >= op.rk_base:
                    index = op.c - op.rk_base
                elif lookup.pc == lookup.start + 1 and load.name == "LOADK" and load.a == op.c:
                    index = load.bx
                else:
                    return 0
                label = global_identifier(self.jit.constants[index], "normalized")
                if not label:
                    return 0
                lookup = replace(lookup, rhs=(Expr("field", label, (field.args[0],)),))
            elif field.kind != "field":
                return 0
        elif op.version == "5.5" and stop >= 3 and field.kind == "index":
            # Lua 5.5 SELF accepts only a short constant. Its long form
            # loads the key *before* saving the receiver.
            key_load = items[stop - 3]
            key = field.args[1]
            if (
                key_load.kind != "assign"
                or cfg.code[key_load.pc].name not in ("LOADK", "LOADKX")
                or key_load.last + 1 != saved.start
                or saved.start in self.targets
                or key.reg != key_load.lhs[0].reg
                or key.text in self.local_names
                or not self._single_use(key_load, key.reg, key)
            ):
                return 0
            lookup = replace(lookup, rhs=(replace(field, args=(field.args[0], key_load.rhs[0])),))
            count = 3
        else:
            return 0
        receiver, base = saved.rhs[0], lookup.rhs[0].args[0]
        if (
            receiver.kind != "reg"
            or (receiver.reg, receiver.text) != (base.reg, base.text)
            or saved.lhs[0].reg != lookup.lhs[0].reg + 1 + (self.jit.call_gap if self.jit else 0)
            or any(x.text in self.local_names for x in (*saved.lhs, *lookup.lhs))
            or self.ssa.reads[saved.pc].get(receiver.reg) != self.ssa.reads[lookup.pc].get(base.reg)
        ):
            return 0
        if not self._method(lookup, s, saved):
            return 0
        # The expression now reads the receiver once at the lookup. Drop
        # only the earlier read so that chained method calls can fold too.
        self.consumed.add((saved.pc, receiver.reg))
        return count

    def _method(self, prev: Statement, s: Statement, saved: Statement | None = None) -> bool:
        first, second = prev.lhs[0], (saved.lhs[0] if saved else prev.lhs[1])
        for expr in s.rhs:
            for call in expr.walk():
                if call.kind != "call" or len(call.args) < 2:
                    continue
                method, receiver = call.args[:2]
                if (method.reg, receiver.reg) != (first.reg, second.reg):
                    continue
                if not self._single_use(prev, method.reg, method) or not self._single_use(
                    saved or prev, receiver.reg, receiver
                ):
                    return False
                sequence = Expr("list", args=s.rhs)
                if not self.delayed_method and not _before(sequence, call, self.captured, False):
                    cfg = self.ssa.cfg
                    lookup = cfg.code[prev.pc]
                    if (
                        self.stack_version
                        or not (
                            (self.jit is None and lookup.name == "SELF")
                            or (
                                self.jit is not None
                                and saved is not None
                                and lookup.name == "GETTABLE"
                                and saved.pc + 1 == lookup.pc
                                and cfg.code[saved.pc].name == "MOVE"
                                and cfg.owner[saved.pc] == cfg.owner[lookup.pc]
                            )
                        )
                        or lookup.version != "5.1"
                        or not call.expand
                        or not prev.pc < call.pc == s.pc - 1
                        or cfg.code[call.pc].name != "CALL"
                        or cfg.code[call.pc].c != 0
                        or cfg.code[s.pc].name not in ("CALL", "TAILCALL")
                        or cfg.code[s.pc].b != 0
                        or cfg.owner[prev.pc] != cfg.owner[s.last]
                    ):
                        return False
                    # The enclosing call's saved slots can be reused for later
                    # captures. Ignore those names only until their first capture
                    # and leave the ordinary evaluation-order checks in place.
                    live = {
                        node.text
                        for node in sequence.walk()
                        if node.kind == "reg" and s.last >= self.first_capture.get(node.reg, 0)
                    }
                    if not _before(sequence, call, self.captured & live, False):
                        return False
                field = prev.rhs[0]
                if field.kind == "index" and not field.text and field.args[1].kind == "literal":
                    key = field.args[1].text
                    if self.stack_version or not key.startswith('"'):
                        return False
                    # Escaped string bytes and reserved words remain indexed.
                    name = identifier(key[1:-1].encode())
                    if (
                        key == '"goto"'
                        and self.ssa.cfg.code[prev.pc].version == "5.1"
                        and not self.delayed_method
                    ):
                        name = "goto"
                    if not name:
                        return False
                elif field.kind == "field":
                    name = field.text
                else:
                    return False
                converted = replace(
                    call, kind="method", text=name, args=(field.args[0], *call.args[2:])
                )
                s.rhs = tuple(e.substitute(call, converted) for e in s.rhs)
                return True
        return False

    def complete_table(self, pc: int, table: Expr) -> Expr:
        table = self._place_table(pc, table)
        if not self.jit or (hint := self.jit.jit_tables.get(pc)) is None:
            return table
        reg = self.ssa.cfg.code[pc].a
        owner = self.ssa.writes[pc].get(reg)
        # A pending TSETM fixes the number of list positions. A later
        # ordinary mutation cannot supply a missing template constant.
        complete = owner is not None and not any(
            (use, reg) not in self.consumed
            and self.ssa.cfg.code[use].name == "SETLIST"
            and self.ssa.cfg.code[use].a == reg
            for use in self.ssa.uses.get(owner, ())
        )
        if complete and pc not in self.jit.templates:
            return mixed_tnew(table, hint.capacity, hint.hash_bits)
        return template_layout(self.jit, pc, table, complete=complete)

    def _place_table(self, pc: int, table: Expr) -> Expr:
        if self.jit and (hint := self.jit.jit_tables.get(pc)):
            # Unmerged TDUP reservations affect the hash capacity even
            # though looking up a reserved name returns nil. Retain them
            # after the other fields but before an open list expression.
            if pending := self.reserved_keys.get(pc):
                nil = Expr("literal", "nil")
                fields = []
                present = {_key(item) for item in table.args if item.kind == "pair" and item.pc < 0}
                for text, key in pending.items():
                    if text in present:
                        continue
                    if name := identifier(key):
                        fields.append(Expr("pair", name, (nil,)))
                    else:
                        fields.append(Expr("pair", args=(Expr("literal", text), nil)))
                end = len(table.args) - int(bool(table.args and table.args[-1].expand))
                table = replace(table, args=(*table.args[:end], *fields, *table.args[end:]))
            if not (table.args and table.args[-1].expand):
                table = place_constants(self.jit, pc, table)
                if self.legacy_order is not None:
                    table = self.legacy_order.arrange(pc, table)
                if hint.capacity:
                    # The serialized TDUP array includes slot zero. Retain
                    # leading holes and the original array storage when a
                    # sparse table can have several valid length boundaries.
                    if pc in self.jit.templates:
                        if len(table.args) >= hint.capacity:
                            dense = positional(table, capacity=hint.capacity, template=True)
                            if dense is not None:
                                return dense
                        return (
                            positional(table, offset=hint.capacity - 1, capacity=hint.capacity)
                            or table
                        )
                    if not hint.hash_bits:
                        return positional(table, capacity=hint.capacity) or table
        return table

    def _table(self, prev: Statement, s: Statement) -> bool:
        if s.kind not in ("store", "setlist", "setmap"):
            return False
        reg = prev.lhs[0].reg
        if self.observed(prev.lhs[0], s.pc):
            # A closed upvalue belongs to an earlier lifetime. A fresh
            # TDUP and its private closure field can occupy that slot.
            if (
                not self.jit
                or not self.visible
                or reg < 0
                or prev.pc not in self.string_templates
                or s.kind != "store"
                or s.rhs[0].kind != "function"
                or prev.last + 1 != s.start
                or self.ssa.cfg.code[s.start].name != "CLOSURE"
                or self.jit.native_pcs[s.start] + 1 != self.jit.native_pcs[s.pc]
                or self.ssa.cfg.owner[prev.pc] != self.ssa.cfg.owner[s.pc]
                or (self.visible[prev.pc] | self.visible[s.pc]) & (1 << reg)
            ):
                return False
        base = s.lhs[0]
        table = prev.rhs[0]
        if self.register_windows and table.pc >= 0 and table.pc != prev.pc:
            # A MOVE has already published the table to its destination.
            # Preserve separate mutations made through that binding.
            return False
        # Constructors may flush pending list entries after keyed fields, and
        # LuaJIT hoists constants into a template before dynamic stores. Preserve
        # ordered writes whenever they could alias an existing template field.
        if prev.pc not in self.table_keys:
            # Counting the entire accumulated list at each 50-entry flush
            # would make large constant-pool fixtures quadratic.
            self.list_sizes[prev.pc] = sum(item.kind != "pair" for item in table.args)
            keys = {_key(item) for item in table.args if item.kind == "pair"}
            if self.list_sizes[prev.pc]:
                if self.jit:
                    keys.update(str(j) for j in range(1, self.list_sizes[prev.pc] + 1))
                else:
                    keys.add(None)
            self.table_keys[prev.pc] = keys
            if self.register_windows and not self.jit and not (keys - {None}):
                self.computed_key_prefixes.add(prev.pc)
        keys = self.table_keys[prev.pc]
        # Both a list flush and an unknown key stop subsequent field folding.
        key = basic_key = None
        fields: tuple[Expr, ...]
        if s.kind == "setmap":
            if base.reg != reg:
                return False
            fields = s.rhs
        elif s.kind == "store":
            if self.stack_version:
                return False
            # A nil field followed by non-nil fields can vanish completely
            # when LuaJIT 2.0 compiles the resulting template.
            if (
                len(s.rhs) == 1
                and s.rhs[0].kind == "literal"
                and s.rhs[0].text == "nil"
                and not self._hash_record(prev, s)
                and (
                    self.jit
                    or not self.register_windows
                    or base.kind != "field"
                    or self.ssa.cfg.code[prev.pc].name != "NEWTABLE"
                )
            ):
                return False
            if base.kind not in ("field", "index") or base.args[0].reg != reg:
                return False
            basic_key = key = _key(base)
            if key is None and self.register_windows and not self.jit:
                key = _record_key(base)
            if self.register_windows:
                owner = self.ssa.reads[s.pc].get(reg)
                if (owner is None and self.jit) or (
                    owner is not None and self.local_starts.get(owner, s.pc + 1) <= s.pc
                ):
                    return False
            if self.register_windows and not self.jit:
                # No keyed field can belong to an allocation without
                # hash storage. Additional writes remain separate.
                alloc = self.ssa.cfg.code[prev.pc]
                _, capacity = _table_sizes(alloc)
                count = len(table.args) if not self.list_sizes[prev.pc] else len(keys)
                if alloc.name == "NEWTABLE" and capacity is not None and count >= capacity:
                    return False
            if self.jit:
                # Do not absorb writes after a local enters scope. Even
                # stripped dumps distinguish reserved hash keys from later
                # writes. Literal array entries would already be in TDUP.
                if key is None and self.reserved_keys.get(prev.pc):
                    # Even an uninitialized reserved name can overlap an
                    # unknown index. Keep the ordered assignment explicit.
                    return False
                if key is not None and key.startswith('"'):
                    if (
                        key not in self.reserved_keys.get(prev.pc, {})
                        and (
                            (
                                prev.pc not in self.private_arguments
                                and s.pc not in self.record_fields
                            )
                            or s.rhs[0].kind == "literal"
                        )
                        and not self._unreserved_field(prev, s)
                    ):
                        return False
                elif key is not None and s.rhs[0].kind == "literal":
                    return False
                elif prev.pc not in self.jit.templates and (
                    (hint := self.jit.jit_tables.get(prev.pc))
                    and not hint.capacity
                    and not hint.hash_bits
                ):
                    return False
            if keys and (key is None or None in keys or key in keys):
                repeated_name = (
                    self.register_windows
                    and not self.jit
                    and key is not None
                    and key.startswith('"')
                    and key in keys
                    and None not in keys
                    and prev.last + 1 == s.start
                    and (alloc := self.ssa.cfg.code[prev.pc]).name == "NEWTABLE"
                    and _table_sizes(alloc)[0] == 0
                    and len(table.args) < _record_minimum(alloc)
                )
                if self.jit and key in keys and key and key.startswith('"'):
                    # Both dynamic stores are explicit in the VM. The
                    # later one is permitted only after the unreserved
                    # field check above established constructor order.
                    repeated_name = (
                        (prev.pc in self.string_templates or s.pc in self.record_fields)
                        and s.rhs[0].kind != "literal"
                        and any(
                            field.kind == "pair" and field.pc > prev.pc and _key(field) == key
                            for field in table.args
                        )
                    )
                # Only an unfilled record allocation proves a repeated
                # name is still a constructor field. Preserve both writes
                # in order, never coalesce them or cross a list flush.
                if (
                    not repeated_name
                    and not self._hash_record(prev, s)
                    and not (
                        s.pc in self.mixed_child_fields
                        and s.rhs[0].kind == "table"
                        and prev.last + 1 == s.start
                        and all(field.kind == "pair" and field.pc > prev.pc for field in table.args)
                    )
                    and not (
                        (
                            keys == {None}
                            # Signed and fractional keys used to share the
                            # computed-key path for mixed constructors.
                            or (key is None and prev.pc in self.computed_key_prefixes)
                            or (
                                self.paired_tests
                                and not self.jit
                                and (
                                    (base.kind == "field" and None in keys)
                                    # After a named store, require a key
                                    # that is still in a local slot. A
                                    # second computed call can have effects.
                                    or (
                                        base.kind == "index"
                                        and key is None
                                        and base.args[1].kind == "reg"
                                    )
                                )
                            )
                        )
                        and (key is None or (not self.jit and base.kind == "field"))
                        and not self.list_sizes[prev.pc]
                        and self._computed_record(prev, s)
                    )
                ):
                    return False
            fields = (Expr("pair", base.text, (*base.args[1:], *s.rhs), pc=s.pc),)
        else:
            if base.reg != reg:
                return False
            if self.jit and s.dest is not None:
                table = place_constants(self.jit, prev.pc, table, s.dest)
                hint = self.jit.jit_tables.get(prev.pc)
                capacity = hint.capacity if hint and prev.pc in self.jit.templates else 0
                positioned = positional(table, offset=s.dest, capacity=capacity)
                if positioned is None:
                    return False
                table = positioned
            elif self.list_sizes[prev.pc] != s.dest:
                return False
            fields = s.rhs
        if any(e.reg == reg for field in fields for e in field.walk()):
            return False
        # A final open field can never be moved away from the end of a constructor.
        if table.args and table.args[-1].expand:
            return False
        if s.kind == "setlist":
            self.list_sizes[prev.pc] += len(fields)
        if key is not None and self.jit and prev.pc in self.reserved_keys:
            self.reserved_keys[prev.pc].pop(key, None)
        keys.add(key)
        if basic_key is not None:
            self.computed_key_prefixes.discard(prev.pc)
        self.consumed.add((s.pc, reg))
        s.kind, s.lhs, s.rhs, s.dest = (
            "assign",
            prev.lhs,
            (replace(table, args=table.args + fields),),
            None,
        )
        s.pc = prev.pc
        return True

    def _hash_record(self, init: Statement, store: Statement) -> bool:
        """A pure TNEW hash can contain mixed runtime keys in store order."""
        if not self.jit or init.last + 1 != store.start or store.lhs[0].kind != "index":
            return False
        hint = self.jit.jit_tables.get(init.pc)
        return bool(
            hint
            and hint.hash_bits
            and not hint.capacity
            and len(init.rhs[0].args) < 1 << hint.hash_bits
            and self.ssa.cfg.code[store.pc].name == "SETTABLE"
            and (store.lhs[0].args[1].kind != "literal" or store.rhs[0].kind != "literal")
        )

    def _embedded_record(self, init: Statement, store: Statement) -> bool:
        """Was this template interned while parsing an enclosing field?"""
        jit = self.jit
        if not jit:
            return False
        # An empty child table may introduce no new constant. Look for
        # the outer name immediately before this template in the pool,
        # or an outer template first interned after this child.
        cfg = self.ssa.cfg
        reg = init.lhs[0].reg
        hint = jit.jit_tables[init.pc]
        for pc in range(store.pc + 1, min(store.pc + 65, len(cfg.code))):
            op = cfg.code[pc]
            if reg in self.ssa.writes[pc] or op.target is not None:
                break
            if reg not in self.ssa.reads[pc]:
                continue
            if op.name != "SETTABLE" or op.b < op.rk_base:
                break
            if op.a == reg and op.c != reg:
                continue
            if op.c != reg or op.a >= reg:
                break
            if hint.dump_nil_keys:
                if self.legacy_order and self._late_parent_template(init, pc):
                    self.legacy_order.nested_sites.add(init.pc)
                    return not self.legacy_order.live
                return False
            if (
                hint.previous_object_pc == jit.native_pcs[pc]
                or self._constant_order(replace(init, last=pc - 1), pc) == "key"
            ):
                return True
            parent = self.ssa.reads[pc].get(op.a)
            if parent and parent[1]:
                start = self.ssa.lifetimes[parent][0]
                if start < init.pc and start in jit.templates:
                    return (
                        jit.native_pcs[init.pc]
                        <= jit.jit_tables[start].previous_object_pc
                        < jit.native_pcs[pc]
                    )
            break
        return False

    def _late_parent_template(self, init: Statement, store: int) -> bool:
        """A v2.0 parent template can be interned only after parsing its child."""
        jit = self.jit
        if jit is None:
            return False
        ssa = self.ssa
        op = ssa.cfg.code[store]
        child = ssa.writes[init.pc].get(op.c)
        parent = ssa.reads[store].get(op.a)
        if (
            op.c != op.a + 1
            or child is None
            or ssa.reads[store].get(op.c) != child
            or ssa.uses.get(child, [])[-1:] != [store]
            or not parent
            or not parent[1]
        ):
            return False
        start = ssa.lifetimes[parent][0]
        fields = jit.templates.get(start)
        if (
            start >= init.pc
            or fields is None
            or any(not isinstance(key, bytes) or value is None for key, value in fields)
            or ssa.cfg.owner[start] != ssa.cfg.owner[store]
        ):
            return False
        hint = jit.jit_tables[start]
        if (
            hint.capacity
            or not jit.native_pcs[init.pc] <= hint.previous_object_pc < jit.native_pcs[store]
            or hint.next_object_pc != jit.native_pcs[store]
        ):
            return False
        uses = ssa.uses.get(parent, ())
        if len(uses) != 2 or uses[0] != store:
            return False
        escape = ssa.cfg.code[uses[1]]
        if escape.name == "RETURN":
            return True
        # Also allow the parent as one field of a later return value.
        # Any alias, intervening lookup or observation keeps the child
        # writes explicit, including local iteration of the nested table.
        if escape.name != "SETTABLE" or escape.c != op.a or escape.a == op.a:
            return False
        result = ssa.reads[escape.pc].get(escape.a)
        if not result or not result[1]:
            return False
        alloc = ssa.lifetimes[result][0]
        if not store < alloc < escape.pc or ssa.cfg.code[alloc].name != "NEWTABLE":
            return False
        result_uses = ssa.uses[result]
        return ssa.cfg.code[result_uses[-1]].name == "RETURN" and all(
            ssa.cfg.code[use].name == "SETTABLE"
            and ssa.cfg.code[use].a == escape.a
            and ssa.cfg.code[use].c != escape.a
            and ssa.cfg.owner[use] == ssa.cfg.owner[alloc]
            for use in result_uses[:-1]
        )

    def _moved_record(self, init: Statement, store: Statement) -> bool:
        """A private TDUP can be copied to a local or upvalue after its last store."""
        jit = self.jit
        if (
            not jit
            or (self.legacy_order is not None and self.legacy_order.live)
            or jit.templates[init.pc]
        ):
            return False
        reg = init.lhs[0].reg
        owner = self.ssa.writes[init.pc].get(reg)
        if not owner:
            return False
        users = self.ssa.uses.get(owner, ())
        if not 2 <= len(users) <= 32 or users[-1] + 1 >= len(self.ssa.cfg.code):
            return False
        cfg = self.ssa.cfg
        put = cfg.code[users[-1]]
        after = put.pc + 1
        if (
            not (
                (put.name == "MOVE" and put.b == reg and put.a < reg)
                or (put.name == "SETUPVAL" and put.a == reg and self._literal_return(reg, after))
            )
            or put.pc != users[-2] + 1
            or self.local_starts.get(owner, after) < after
            or cfg.owner[init.pc] != cfg.owner[put.pc]
            or not (
                self.method_base(after) == reg
                or self.reclaimed(reg, after)
                or (
                    cfg.code[after].name == "JMP"
                    and jit.jit_jump_bases.get(jit.native_pcs[after]) == reg
                )
            )
        ):
            return False
        keys = set()
        start = init.pc + 1
        for pc in users[:-1]:
            op = cfg.code[pc]
            if (
                op.name != "SETTABLE"
                or op.a != reg
                or op.b < op.rk_base
                or op.c != reg + 1
                or op.b in keys
                or pc <= start
                or self.ssa.reads[pc].get(reg) != owner
                or cfg.code[start].a != op.c
                or self._constant_order(replace(store, start=start, last=pc - 1), pc) == "key"
            ):
                return False
            keys.add(op.b)
            start = pc + 1
        return True

    def _unreserved_field(self, init: Statement, store: Statement) -> bool:
        """Some LuaJIT writers omit nil reservations for named fields."""
        if (
            not self.jit
            or init.pc not in self.string_templates
            or init.last + 1 != store.start
            or store.start > store.pc
            or store.rhs[0].kind == "literal"
            or self.jit.jit_tables[init.pc].capacity
            or store.pc > self.template_run_ends.get(init.pc, store.pc)
        ):
            return False
        missing = self.legacy_order is not None and store.pc in self.legacy_order.stores
        if store.start == store.pc:
            return store.rhs[0].kind == "reg" and (missing or self._embedded_record(init, store))
        # Wide string keys use KSTR and TSETV in place of TSETS. An
        # adjacent table or closure precedes a newly interned key in a
        # constructor. A direct assignment materializes that key first.
        if store.start + 1 < store.pc and store.lhs[0].kind == "index":
            ssa = self.ssa
            cfg = ssa.cfg
            value = cfg.code[store.start]
            key, op = cfg.code[store.pc - 1 : store.pc + 1]
            native = self.jit.native_pcs
            if (
                op.name == "SETTABLE"
                and store.lhs[0].args[1].kind == "literal"
                and (
                    (store.rhs[0].kind == "table" and value.pc in self.jit.templates)
                    or (store.rhs[0].kind == "function" and value.name == "CLOSURE")
                )
                and key.name == "LOADK"
                and op.c == value.a == op.a + 1
                and op.b == key.a == op.a + 2
                and cfg.owner[init.pc] == cfg.owner[value.pc] == cfg.owner[op.pc]
                and native[value.pc] + 1 == native[key.pc] == native[op.pc] - 1
                and all(pc in cfg.bindings for pc in range(value.pc + 1, key.pc))
                and all(reg < op.a for reg in cfg.effects[value.pc].reads)
                and self.jit.jit_gc_slots.get(native[key.pc], -1) > 255
                and (value_def := ssa.writes[value.pc].get(op.c)) is not None
                and (key_def := ssa.writes[key.pc].get(op.b)) is not None
                and ssa.reads[op.pc].get(op.c) == value_def
                and ssa.reads[op.pc].get(op.b) == key_def
                and ssa.uses.get(value_def) == [op.pc]
                and ssa.uses.get(key_def) == [op.pc]
                and self._constant_order(replace(store, last=value.pc), key.pc) == "value"
            ):
                return True
        # In a constructor, the parser first evaluates the value, then
        # interns the field name. A later assignment interns its key first.
        order = self._field_order(replace(store, last=store.pc - 1), store)
        if order is not None:
            return order == "value"
        if missing or self._embedded_record(init, store) or self._moved_record(init, store):
            return True
        if (
            not init.rhs[0].args
            or (
                self.legacy_order is not None
                and not self.legacy_order.live
                and len(init.rhs[0].args) == 1
                and self.jit.jit_tables[init.pc].dump_nil_keys
                and all(
                    field.kind == "pair" and field.pc < 0 and field.args[-1].kind == "literal"
                    for field in init.rhs[0].args
                )
            )
        ) and self.jit.native_pcs[store.start] <= self.jit.jit_tables[
            init.pc
        ].previous_object_pc < self.jit.native_pcs[store.pc]:
            # An existing key has no new slot, but its value can
            # introduce an object before the outer template itself.
            return True
        # An already interned key has no new pool slot. An otherwise
        # contiguous run of constructor writes can continue through
        # it if the next fresh key still follows its value.
        if not init.rhs[0].args or init.rhs[0].args[-1].pc < 0:
            return False
        base = init.lhs[0].reg
        cfg = self.ssa.cfg
        hint = self.jit.jit_tables[init.pc]
        # This empty TDUP was interned after its first private child.
        # An older writer omitted the named placeholders for these stores.
        table_run = (
            store.rhs[0].kind == "table"
            and hint.dump_nil_keys
            and self.legacy_order is not None
            and not self.legacy_order.live
            and not self.jit.templates[init.pc]
            and init.rhs[0].args[0].pc == init.pc + 2
            and hint.previous_object_pc == self.jit.native_pcs[init.pc + 1]
            and self.private_template_field(init.pc, store.start, store.pc)
        )
        first = store.pc + 1
        for pc in range(store.pc + 1, min(len(cfg.code), store.pc + 65)):
            if cfg.owner[pc] != cfg.owner[store.pc] or base in self.ssa.writes[pc]:
                break
            if base in self.ssa.reads[pc]:
                op = cfg.code[pc]
                if (
                    op.name != "SETTABLE"
                    or op.a != base
                    or op.b < op.rk_base
                    or not base < op.c < op.rk_base
                ):
                    return False
                if table_run and not self.private_template_field(init.pc, first, pc):
                    return False
                order = self._constant_order(replace(store, start=first, last=pc - 1), pc)
                if order is not None:
                    if (
                        order == "value"
                        and table_run
                        and first > store.pc + 1
                        and not self.jit.lines
                    ):
                        # A later TDUP and TSETS can also come from an
                        # explicit child local whose debug scope is gone.
                        self.template_run_ends[init.pc] = pc
                    return order == "value"
                if table_run:
                    first = pc + 1
                    continue
                # Several closure names can have been interned by an
                # earlier record. Only bridge consecutive private fields.
                if (
                    store.rhs[0].kind != "function"
                    or self.jit.native_pcs[pc] != self.jit.native_pcs[first] + 1
                    or cfg.code[first].name != "CLOSURE"
                    or cfg.code[first].a != op.c
                    or op.c != base + 1
                ):
                    return False
                first = pc + 1
        return False

    def private_template_field(self, alloc: int, start: int, pc: int) -> bool:
        """Match a single-use TDUP value immediately before its TSETS."""
        jit = self.jit
        if jit is None or start + 1 != pc or start not in jit.templates:
            return False
        ssa = self.ssa
        cfg = ssa.cfg
        base = cfg.code[alloc].a
        op = cfg.code[pc]
        owner = ssa.writes[alloc].get(base)
        child = ssa.writes[start].get(base + 1)
        return (
            op.name == "SETTABLE"
            and op.a == base
            and op.b >= op.rk_base
            and op.c == base + 1
            and cfg.owner[alloc] == cfg.owner[start] == cfg.owner[pc]
            and jit.native_pcs[start] + 1 == jit.native_pcs[pc]
            and owner is not None
            and ssa.reads[pc].get(base) == owner
            and self.local_starts.get(owner, pc + 1) > pc
            and child is not None
            and ssa.reads[pc].get(op.c) == child
            and ssa.uses.get(child) == [pc]
            and child not in self.local_starts
        )

    def _computed_record(self, init: Statement, store: Statement) -> bool:
        """Match sequential runtime key lookups in an allocated hash part."""
        if not self.register_windows or init.last + 1 != store.start:
            return False
        code = self.ssa.cfg.code
        alloc = code[init.pc]
        table = init.rhs[0]

        def runtime_key(key: Expr) -> bool:
            if key.kind == "reg":
                return "[" not in key.text and (
                    not self.observed(key, key.pc)
                    or (
                        self.paired_tests
                        and not self.jit
                        and key.pc >= 0
                        and code[key.pc].name == "SETTABLE"
                        and code[key.pc].a == alloc.a
                        and code[key.pc].b == key.reg < alloc.a
                    )
                )
            return key.kind in ("field", "index", "name", "concat", "call", "method")

        if (
            alloc.name != "NEWTABLE"
            or alloc.a != init.lhs[0].reg
            or table.pc != alloc.pc
            or not table.args
        ):
            return False
        left = store.lhs[0]
        if left.kind == "field":
            # A runtime key may equal this name. Keep both writes in
            # order, and require space for the second record in every
            # constructor matching the original allocation operand.
            if self.jit or len(table.args) >= _record_minimum(alloc):
                return False
        elif left.kind != "index" or not runtime_key(left.args[1]):
            return False
        if self.jit:
            hint = self.jit.jit_tables.get(alloc.pc)
            if not hint or not hint.hash_bits or len(table.args) >= 1 << hint.hash_bits:
                return False
        else:
            size, capacity = _table_sizes(alloc)
            if size != 0 or capacity is None or len(table.args) >= capacity:
                return False
        # A dynamic key cannot be hoisted into a template. Each write
        # must stay in order, even if two lookups return the same key.
        first = table.args[0]
        if (
            self.paired_tests
            and not self.jit
            and len(table.args) < _record_minimum(alloc)
            and first.kind == "pair"
            and first.pc > init.pc
        ):
            # A non-list constructor can mix computed and fixed keys.
            # Preserve the entire store sequence even if keys coincide.
            return True
        return (
            first.kind == "pair"
            and not first.text
            and runtime_key(first.args[0])
            and first.pc > init.pc
        )

    def _record_children(self, parts: list[Statement], reg: int) -> list[Statement]:
        """Reattach private child constructors before matching a whole list batch."""

        def private(tmp: Statement, ref: Expr, store: Statement) -> bool:
            return (
                tmp.kind == "assign"
                and tmp.pc >= 0
                and ref.pc == store.pc
                and not tmp.local
                and len(tmp.lhs) == len(tmp.rhs) == 1
                and tmp.lhs[0].kind == ref.kind == "reg"
                and tmp.lhs[0].reg == ref.reg > reg
                and tmp.lhs[0].text == ref.text
                and ref.text not in self.captured
                and ref.text not in self.local_names
                and (tmp.pc, store.pc) not in self.guidance.retain
                and self._single_use(tmp, ref.reg, ref)
            )

        result: list[Statement] = []
        for store in parts:
            left, source = store.lhs[0], store.rhs[0]
            if (
                not result
                or left.kind not in ("field", "index")
                or left.args[0].reg != reg
                or store.local
                or store.start in self.targets
            ):
                result.append(store)
                continue
            child = result[-1]
            if (
                child.rhs[0].kind != "table"
                or child.last + 1 != store.start
                or not private(child, source, store)
                or self._field_order(child, store) == "value"
            ):
                result.append(store)
                continue
            first = child.start
            if _key(left) is None:
                # A computed key must have its own producer just before
                # the child. Keep the key, value and store in that order.
                key = left.args[1]
                if (
                    len(result) < 2
                    or result[-2].last + 1 != first
                    or key.reg >= source.reg
                    or not private(result[-2], key, store)
                ):
                    result.append(store)
                    continue
                producer = result.pop(-2)
                first = producer.start
                left = replace(left, args=(left.args[0], _single_value(producer)))
            result.pop()
            # Keep the store PC. The caller still proves ownership, the
            # complete batch offset and the order before the list flush.
            result.append(replace(store, start=first, lhs=(left,), rhs=(_single_value(child),)))
        return result

    def _mixed_list(self, flush: Statement, output: list[Statement] | None = None) -> bool:
        """Recover list values evaluated before intervening record fields.

        PUC-Lua keeps unfinished list values in temporaries while it writes
        keyed fields immediately. Only consume a run when the flush reads
        exactly those definitions, in the original order, from a fresh table.
        """
        base = flush.lhs[0]
        reg = base.reg
        if self.jit or self.stack_version or reg < 0 or self.observed(base, flush.pc):
            return False
        owner = self.ssa.reads[flush.pc].get(reg)
        if owner is None:
            return False
        recovered = output is not None
        if output is None:
            output = self.output
        start = len(output)
        while start:
            start -= 1
            part = output[start]
            if not part.lhs or len(part.rhs) != 1:
                return False
            if len(part.lhs) != 1 and (
                part.kind != "assign" or part.pc < 0 or self.ssa.cfg.code[part.pc].name != "LOADNIL"
            ):
                return False
            if part.kind == "assign" and part.lhs[0].reg == reg:
                break
            if part.kind not in ("assign", "store") or part.start in self.targets:
                return False
        else:
            return False
        table = part.rhs[0]
        if (
            table.kind != "table"
            or (table.args and table.args[-1].expand)
            or self.ssa.writes[part.pc].get(reg) != owner
            or sum(e.kind != "pair" for e in table.args) != flush.dest
        ):
            return False
        fields: list[Expr] = []
        pending = 0
        used = {(flush.pc, reg)}
        computed = False
        cursor = part.last + 1
        contiguous = True
        parts = output[start + 1 :]
        if recovered:
            parts = self._record_children(parts, reg)
        for stmt in parts:
            left, value = stmt.lhs[0], stmt.rhs[0]
            contiguous &= stmt.start == cursor
            cursor = stmt.last + 1
            if len(stmt.lhs) > 1:
                nils = self._nil_fields(stmt, flush, pending)
                if not nils:
                    return False
                fields.extend(nils)
                pending += len(nils)
                continue
            if any(e.reg == reg for e in value.walk()) or stmt.local:
                return False
            if stmt.kind == "store" or (recovered and left.kind in ("field", "index")):
                if (
                    left.kind not in ("field", "index")
                    or left.args[0].reg != reg
                    or self.ssa.reads[stmt.pc].get(reg) != owner
                    or (
                        recovered
                        and self.ssa.cfg.code[stmt.pc].name not in ("SETTABLE", "SETI", "SETFIELD")
                    )
                    or any(e.reg == reg for k in left.args[1:] for e in k.walk())
                ):
                    return False
                computed |= not (_key(left) or "").startswith('"')
                fields.append(Expr("pair", left.text, (*left.args[1:], value), pc=stmt.pc))
                used.add((stmt.pc, reg))
            else:
                if (
                    pending >= len(flush.rhs)
                    or left.reg < 0
                    or left.text in self.captured
                    or left.text in self.local_names
                    or left.reg != flush.rhs[pending].reg
                    or not self._single_use(stmt, left.reg, flush.rhs[pending])
                    or (stmt.pc, flush.pc) in self.guidance.retain
                ):
                    return False
                fields.append(_single_value(stmt))
                pending += 1
        rest = flush.rhs[pending:]
        if any(e.reg == reg for expr in rest for e in expr.walk()):
            return False
        if computed or recovered:
            # A computed index could equal an implicit list index. Keep
            # each eager write in place, and the entire pending list in
            # the same native SETLIST batch, including the open tail.
            if (
                not contiguous
                or cursor != flush.start
                or not self.register_windows
                or len(used) < 2
                or self.local_starts.get(owner, flush.pc + 1) <= flush.pc
                or not self._batch_layout(part, flush)
                or any(
                    pc < flush.pc and (pc, reg) not in used and (pc, reg) not in self.consumed
                    for pc in self.ssa.uses[owner]
                )
                or not self._private_fill(part.pc, flush.pc, reg)
            ):
                return False
        # Commit only after every field has been checked. Mark a list flush
        # so subsequent indexed assignments stay separate from the literal.
        self.consumed.update(used)
        self.table_keys[part.pc] = {None}
        self.list_sizes[part.pc] = (flush.dest or 0) + len(flush.rhs)
        flush.kind, flush.pc, flush.start, flush.dest = "assign", part.pc, part.start, None
        flush.lhs = part.lhs
        flush.rhs = (replace(table, args=(*table.args, *fields, *rest)),)
        del output[start:]
        return True

    def _batch_layout(self, init: Statement, flush: Statement) -> bool:
        """Check the allocation against an original PUC list boundary."""
        code = self.ssa.cfg.code
        alloc = code[init.pc]
        if (
            alloc.name != "NEWTABLE"
            or init.rhs[0].pc != init.pc
            or code[flush.pc].name != "SETLIST"
            or flush.dest is None
            or not flush.rhs
            or not (alloc.b if alloc.modern else alloc.c)
        ):
            return False
        final = flush.rhs[-1].expand
        count = flush.dest + len(flush.rhs) - int(final)
        width = 50
        if alloc.version == "5.5":
            width = list_width_55(alloc.a)
        if flush.dest % width or len(flush.rhs) > width:
            return False
        if alloc.modern:
            size = alloc.c
            if alloc.k:
                size += code[init.pc + 1].ax << (10 if alloc.version == "5.5" else 8)
        else:
            # Compare in the same rounded domain as luaO_int2fb.
            size = alloc.b
            shift = 0
            while count >= 16:
                count = (count + 1) >> 1
                shift += 1
            count += shift << 3
        return size == count if final else size >= count

    def mixed_batch(self, output: list[Statement], stmt: Statement) -> bool:
        """Restore a batch split by a branch, then continue at its native offset."""
        if self.jit or not output:
            return False
        if stmt.kind == "call":
            offset = self.open_offsets.get(stmt.pc)
            args = stmt.rhs[0].args
            if offset is None or len(args) < 4 or not args[-1].expand:
                return False
            base, values = args[1], args[3:]
        else:
            offset = self.fixed_offsets.get(stmt.pc)
            if (
                offset is None
                or not stmt.lhs
                or len(stmt.lhs) != len(stmt.rhs)
                or any(v.kind != "index" for v in stmt.lhs)
            ):
                return False
            base, values = stmt.lhs[0].args[0], stmt.rhs
        if base.kind != "reg" or base.reg < 0:
            return False
        flush = replace(stmt, kind="setlist", lhs=(base,), rhs=values, dest=offset)
        init = output[-1]
        if (
            offset > 0
            and init.kind == "assign"
            and len(init.lhs) == len(init.rhs) == 1
            and init.rhs[0].kind == "table"
            and init.lhs[0].reg == base.reg
        ):
            owner = self.ssa.reads[stmt.pc].get(base.reg)
            if (
                owner is None
                or self.ssa.writes[init.pc].get(base.reg) != owner
                or self.local_starts.get(owner, stmt.pc + 1) <= stmt.pc
                or init.last + 1 != stmt.start
                or self.list_sizes.get(init.pc) != offset
                or not self._batch_layout(init, flush)
                or not self._private_fill(init.last, flush.pc, base.reg)
                or not self._table(init, flush)
            ):
                return False
            flush.start = output.pop().start
        elif not self._mixed_list(flush, output):
            return False
        stmt.kind, stmt.lhs, stmt.rhs = flush.kind, flush.lhs, flush.rhs
        stmt.pc, stmt.start = flush.pc, flush.start
        return True

    def _private_prefix(self, init: Statement, owner: Value, stop: int) -> bool:
        """Before the flush, only stores folded into this allocation may use it."""
        reg = init.lhs[0].reg
        return all(
            pc >= stop or (pc <= init.last and (pc, reg) in self.consumed)
            for pc in self.ssa.uses[owner]
        )

    def delayed_constructors(self) -> None:
        """Join a private allocation and its first list flush.

        A short circuit while computing a field can prevent local folding.
        Leave the computations and any effects in place. Only the fresh,
        private table itself can move to the final constructor expression.
        """
        if self.stack_version:
            return
        if not any(s.kind == "setlist" and s.rhs for s in self.output):
            return
        cfg = self.ssa.cfg
        fresh: dict[int, int] = {}
        for at, stmt in enumerate(self.output):
            if (
                stmt.kind == "assign"
                and len(stmt.lhs) == len(stmt.rhs) == 1
                and stmt.rhs[0].kind == "table"
                and (
                    not stmt.rhs[0].args
                    or (
                        not self.jit
                        and not self.delayed_method
                        and all(v.kind == "pair" and v.text for v in stmt.rhs[0].args)
                    )
                )
                and cfg.code[stmt.pc].name == "NEWTABLE"
                and (not self.jit or stmt.pc not in self.jit.templates)
            ):
                fresh[stmt.lhs[0].reg] = at
                continue
            if stmt.kind != "setlist" or stmt.dest != 0 or not stmt.rhs:
                continue
            base = stmt.lhs[0]
            reg = base.reg
            start = fresh.pop(reg, None)
            if start is None:
                continue
            init = self.output[start]
            if init.lhs[0].text != base.text or self.observed(base, stmt.pc):
                continue
            value = self.ssa.reads[stmt.pc].get(reg)
            if (
                value is None
                or self.ssa.writes[init.pc].get(reg) != value
                or not self._private_prefix(init, value, stmt.pc)
                or any(node.reg == reg for item in stmt.rhs for node in item.walk())
            ):
                continue
            # Every path must reach the fill. No intervening write, loop,
            # escaping branch or independent entry may cross the region.
            if not self._private_fill(init.pc, stmt.pc, reg):
                continue
            if (
                not self.jit
                and not self.delayed_method
                and self._ordered_fields(init, self.output[start + 1 : at], stmt)
            ):
                continue
            if init.rhs[0].args:
                # Named fields can have effects. Keep the original allocation
                # and those effects in place unless all fields joined in order.
                continue
            stmt.kind, stmt.dest = "assign", None
            stmt.lhs, stmt.rhs = init.lhs, (replace(init.rhs[0], args=stmt.rhs),)
            self.delayed_tables[init.pc] = tuple(range(init.pc, init.last + 1))
            init.kind, init.lhs, init.rhs = "nop", (), ()

    def _ordered_fields(self, init: Statement, pending: list[Statement], flush: Statement) -> bool:
        """Recover consecutive producers in the same order as their list slots."""
        if not pending or len(pending) > len(flush.rhs) or flush.start in self.targets:
            return False
        entries: list[Expr] = []
        next_pc = init.last + 1
        for item in pending:
            index = len(entries)
            if index >= len(flush.rhs) or item.start != next_pc or item.start in self.targets:
                return False
            if len(item.lhs) > 1:
                nils = self._nil_fields(item, flush, index)
                if not nils:
                    return False
                entries.extend(nils)
                next_pc = item.last + 1
                continue
            ref = flush.rhs[index]
            if (
                item.kind != "assign"
                or len(item.lhs) != 1
                or len(item.rhs) != 1
                or item.lhs[0].reg < 0
                or item.lhs[0].reg != ref.reg
                or item.lhs[0].text != ref.text
                or ref.text in self.local_names
                or (item.pc, flush.pc) in self.guidance.retain
                or not self._single_use(item, ref.reg, ref)
            ):
                return False
            entries.append(_single_value(item))
            next_pc = item.last + 1
        if next_pc != flush.start:
            return False
        entries.extend(flush.rhs[len(entries) :])
        table = init.rhs[0]
        init.rhs = (replace(table, args=(*table.args, *entries)),)
        init.last = flush.last
        for item in [*pending, flush]:
            item.kind, item.dest, item.lhs, item.rhs = "nop", None, (), ()
        return True

    def _private_fill(self, start: int, stop: int, reg: int | None = None) -> bool:
        """Check the forward window and preserve a destination when supplied."""
        cfg = self.ssa.cfg
        for pc in range(start + 1, stop + 1):
            if pc != stop and (reg in self.ssa.writes[pc] or cfg.code[pc].name in ("TBC", "CLOSE")):
                return False
            if cfg.owner[pc] == pc:
                block = cfg.blocks[pc]
                if any(pred < cfg.owner[start] or pred >= pc for pred in block.predecessors):
                    return False
            if pc == stop:
                break
            current = cfg.blocks[cfg.owner[pc]]
            if pc == current.stop - 1 and (
                not current.successors or any(dst <= pc or dst > stop for dst in current.successors)
            ):
                return False
        return True

    def _literal_argument(
        self, arm: Statement, *, else_start: int | None = None
    ) -> Statement | None:
        """Recognize condition and a or b only when the first literal is truthy."""
        if arm.kind != "if" or len(arm.body) != 1 or len(arm.other) != 1:
            return None
        yes, no = arm.body[0], arm.other[0]
        if (
            any(
                s.kind != "assign" or len(s.lhs) != 1 or len(s.rhs) != 1 or s.lhs[0].kind != "reg"
                for s in (yes, no)
            )
            or yes.lhs[0].text != no.lhs[0].text
            or yes.lhs[0].reg != no.lhs[0].reg
            or yes.rhs[0].kind != "literal"
            or yes.rhs[0].text in ("nil", "false")
        ):
            return None
        if else_start is not None:
            if not self._threaded_literal_choice(arm, else_start):
                return None
        elif no.rhs[0].kind != "literal" and not (
            self._choice_slot(arm)
            and (
                no.rhs[0].kind in ("call", "method")
                or (
                    no.rhs[0].kind == "reg"
                    and no.start == no.pc == no.last
                    and self.ssa.cfg.code[no.pc].name == "MOVE"
                )
                or (no.rhs[0].kind == "bin" and no.rhs[0].text == "or")
                or self._fallback_choice(arm)
            )
        ):
            return None
        first = Expr("bin", "and", (arm.rhs[0], _single_value(yes)))
        value = Expr("bin", "or", (first, _single_value(no)))
        return replace(no, rhs=(value,), start=arm.start, last=max(yes.last, no.last))

    def _fallback_choice(self, arm: Statement) -> bool:
        """Check that both arms supply the joined result in their own frame."""
        yes, no = arm.body[0], arm.other[0]
        value = no.rhs[0]
        reg = no.lhs[0].reg
        join = no.last + 1
        cfg = self.ssa.cfg
        if not 0 <= no.start <= no.pc == no.last < join < len(cfg.code):
            return False
        op = cfg.code[no.pc]
        if (
            not (
                (value.kind == "bin" and BINARY.get(op.semantic) == value.text)
                or (value.kind in ("field", "index") and op.name == "GETTABLE")
                or (value.kind == "name" and op.name in ("GETGLOBAL", "GETUPVAL"))
            )
            or op.a != reg
            or not arm.last + 1 == yes.start == yes.pc == yes.last
            or (cfg.code[yes.pc].name, cfg.code[yes.pc].a) != ("LOADK", reg)
            or cfg.code[arm.last].target != no.start
            or cfg.code[yes.last + 1].target != join
            or cfg.owner[yes.start] != yes.start
            or cfg.owner[no.start] != no.start
            or cfg.blocks[no.start].stop != join
            or any(
                not arm.start < cfg.blocks[pred].stop <= yes.start
                for entry in (yes.start, no.start)
                for pred in cfg.blocks[entry].predecessors
            )
            or (self.visible and any(row & (1 << reg) for row in self.visible[arm.start : join]))
        ):
            return False
        # Keep the entire fallback expression on its own path. The join
        # must carry exactly the definitions produced by the two arms.
        first = self.ssa.writes[yes.pc].get(reg)
        fallback = self.ssa.writes[no.pc].get(reg)
        phi = self.ssa.phis.get(join, {}).get(reg)
        return bool(
            first is not None
            and fallback is not None
            and phi
            and phi.incoming == {cfg.owner[yes.pc]: first, no.start: fallback}
        )

    def _choice_slot(self, arm: Statement) -> bool:
        """Did the two jumps allocate a new result for a literal choice?"""
        if not self.jit:
            return False
        yes, no = arm.body[0], arm.other[0]
        dest = yes.lhs[0]
        incoming, outgoing = yes.start - 1, yes.last + 1
        if incoming < arm.start or outgoing + 1 != no.start or self.observed(dest, no.last):
            return False
        bases = self.jit.jit_jump_bases
        before = bases.get(self.jit.native_pcs[incoming])
        after = bases.get(self.jit.native_pcs[outgoing])
        reg = dest.reg
        if after != reg + 1:
            return False
        # An evaluated condition can already occupy the result slot.
        return before == reg or (
            before == reg + 1 and any(reg in row for row in self.ssa.writes[arm.start : incoming])
        )

    def _threaded_literal_choice(self, arm: Statement, else_start: int) -> bool:
        """The expression joins at the enclosing arm's jump over its else."""
        jit = self.jit
        assert jit is not None
        cfg = self.ssa.cfg
        code = cfg.code
        yes, no = arm.body[0], arm.other[0]
        dst = yes.lhs[0].reg
        skip, separator = yes.last + 1, else_start - 1
        if (
            not 0 <= arm.last < skip < separator < len(code)
            or not (
                arm.last + 1 == yes.start == yes.pc == yes.last
                and skip + 1 == no.start <= no.pc <= no.last == separator - 1
            )
            or (code[yes.pc].name, code[yes.pc].a) != ("LOADK", dst)
            or code[arm.last].target != no.start
            or code[skip].name != "JMP"
            or code[skip].target != separator
            or code[separator].name != "JMP"
            or (after_else := code[separator].target) is None
            or after_else <= else_start
            or cfg.owner[separator] != separator
        ):
            return False
        predecessors = set(cfg.blocks[separator].predecessors)
        direct = {cfg.owner[skip], cfg.owner[no.last]}
        if no.rhs[0].kind == "literal":
            if (
                not no.start == no.pc == no.last
                or (code[no.pc].name, code[no.pc].a) != ("LOADK", dst)
                or predecessors != direct
            ):
                return False
        elif not direct <= predecessors or not self._threaded_fallback(
            arm, no, separator, dst, predecessors - direct
        ):
            return False
        # LuaJIT threads a statement's if/else skip through the enclosing
        # arm's jump. An expression's earlier JMP still enters that jump.
        # Its frame contains the result, even if that slot goes out of scope
        # when the arm exits.
        bases = jit.jit_jump_bases
        inside = bases.get(jit.native_pcs[skip])
        outside = bases.get(jit.native_pcs[separator])
        return (
            inside is not None and outside is not None and 0 <= dst < inside and outside <= inside
        )

    def _threaded_fallback(
        self, arm: Statement, no: Statement, separator: int, dst: int, copied: set[int]
    ) -> bool:
        """The fallback can publish its result only on an edge out of its arm."""
        ssa = self.ssa
        cfg = ssa.cfg
        code = cfg.code
        if (
            no.local
            or no.rhs[0].kind in ("function", "wrapped", "raw")
            or dst not in ssa.writes[no.last]
            or cfg.owner[no.start] != no.start
            or set(cfg.blocks[no.start].predecessors) != {cfg.owner[arm.last]}
        ):
            return False
        writes = set()
        for pred in copied:
            edge = cfg.blocks[pred].stop - 1
            if (
                not no.start < edge < no.last
                or code[edge].name != "JMP"
                or code[edge].target != separator
                or code[edge - 1].name != "TESTSET"
                or code[edge - 1].a != dst
                or dst not in ssa.writes[edge]
            ):
                return False
            writes.add(edge)
        # The ordinary path publishes the result at the final write.
        # Internal tests can publish it only when they jump to the separator.
        for pc in range(no.start, no.last + 1):
            if pc < no.last and pc not in writes and dst in ssa.writes[pc]:
                return False
            if (block := cfg.blocks.get(pc)) is not None and (
                (pc > no.start and any(not no.start <= pred < pc for pred in block.predecessors))
                or any(not pc < successor <= separator for successor in block.successors)
            ):
                return False
        return True

    def _threaded_self_choice(self, arm: Statement, else_start: int) -> Statement | None:
        """A self-copy tests the destination and skips only the fallback."""
        if arm.kind != "if" or arm.other or len(arm.body) != 1 or len(arm.rhs) != 1:
            return None
        test = arm.rhs[0]
        if test.kind == "bin" and test.text == "or":
            left, right = test.args
        elif (
            test.kind == "un"
            and test.text == "not "
            and test.args[0].kind == "bin"
            and test.args[0].text == "and"
        ):
            a, b = test.args[0].args
            left, right = invert(a), invert(b)
        else:
            return None
        stmt = arm.body[0]
        if (
            stmt.kind != "assign"
            or stmt.local
            or len(stmt.lhs) != 1
            or len(stmt.rhs) != 1
            or stmt.lhs[0].kind != "reg"
            or stmt.rhs[0].kind not in ("literal", "call", "method", "reg")
            or not 0 <= arm.start <= arm.last - 3
            or else_start >= len(self.ssa.cfg.code)
            or not arm.last + 1 == stmt.start <= stmt.pc == stmt.last == else_start - 2
        ):
            return None
        dest = stmt.lhs[0]
        negated = right.kind == "un" and right.text == "not "
        read = right.args[0] if negated else right
        if (
            read.kind != "reg"
            or read.text != dest.text
            or read.reg != dest.reg
            or read.pc != arm.last - 1
            or read.reg < 0
            or "[" in read.text
            or self.observed(read, read.pc)
        ):
            return None
        cfg = self.ssa.cfg
        prev, check, skip = cfg.code[arm.last - 2 : arm.last + 1]
        store, end = cfg.code[else_start - 2 : else_start]
        if (
            prev.name != "JMP"
            or prev.target != stmt.start
            or (check.name, check.a, check.c) != ("TEST", read.reg, int(negated))
            or skip.name != "JMP"
            or skip.target != end.pc
            or store.name not in ("LOADK", "MOVE")
            or store.a != read.reg
            or cfg.owner[stmt.start] != cfg.owner[store.pc]
            or end.name != "JMP"
            or end.target is None
            or end.target <= else_start
            or cfg.owner[end.pc] != end.pc
            or set(cfg.blocks[end.pc].predecessors) != {cfg.owner[skip.pc], cfg.owner[store.pc]}
        ):
            return None
        # A statement guard would jump directly past the enclosing
        # else. Here the result reuses an existing register on one arm.
        op = "and" if negated else "or"
        first = Expr("bin", op, (invert(left) if negated else left, read))
        value = Expr("bin", "or" if negated else "and", (first, _single_value(stmt)))
        return replace(stmt, start=arm.start, rhs=(value,))

    def _upvalue_field_value(self, tmp: Statement, store: Statement) -> Expr | None:
        """Recover a private RHS when the parser resolved the field first."""
        if store.kind != "assign" or len(store.lhs) != 1 or len(store.rhs) != 1 or store.pc < 0:
            return None
        cfg = self.ssa.cfg
        op = cfg.code[store.pc]
        left, value = store.lhs[0], store.rhs[0]
        if (
            op.version not in ("5.4", "5.5")
            or op.name != "SETTABUP"
            or op.k
            or value.kind != "reg"
            or op.c != value.reg
            or left.kind not in ("field", "index")
            or left.args[0].kind != "name"
            or "[" in left.args[0].text
            or (tmp.pc, store.pc) in self.retained_slots
        ):
            return None
        order = self._field_order(tmp, store)
        if order != "key" or op.version != "5.4":
            if (
                order == "value"
                or not self.infer_order
                or not self.register_windows
                or tmp.local
                or len(tmp.rhs) != 1
                or tmp.rhs[0].kind != "call"
                or tmp.start < 0
                or not tmp.start + 1 == tmp.pc == tmp.last == store.pc - 1
                or cfg.owner[tmp.start] != cfg.owner[store.pc]
            ):
                return None
            callee, call = cfg.code[tmp.start], cfg.code[tmp.pc]
            if (
                callee.name not in ("GETUPVAL", "GETTABUP")
                or callee.a != value.reg
                or (call.name, call.a, call.b, call.c) != ("CALL", value.reg, 1, 2)
            ):
                return None
            if store.pc + 1 < len(cfg.code):
                following = cfg.code[store.pc + 1]
                if following.name in (
                    "SETUPVAL",
                    "SETTABUP",
                    "SETTABLE",
                    "SETFIELD",
                    "SETI",
                    "MOVE",
                ) and any(reg < value.reg for reg in cfg.effects[following.pc].reads):
                    # A neighboring store can belong to the same parallel assignment.
                    return None
            if order != "key":
                first = self.first_upvalue_uses()
                # A new receiver has a lower descriptor only if the compiler
                # resolved the target before reading the new callee.
                if not (
                    op.a < callee.b
                    and first.get(op.a) == store.pc
                    and first.get(callee.b) == tmp.start
                ):
                    return None
        # SETTABUP reads the upvalue after evaluation of the RHS.
        return self.inline_temporary(tmp, store, value)

    def _guarded_compare_operand(self, stmt: Statement, test: Expr) -> Expr:
        """Find a single-result call at the start of a comparison."""
        code = self.ssa.cfg.code
        if (
            test.kind != "bin"
            or test.text not in ("==", "~=", "<", "<=", ">", ">=")
            or stmt.pc < 0
            or code[stmt.pc].semantic not in COMPARE
        ):
            return test
        left, right = test.args
        call = left if left.kind == "call" else right
        if (
            call.kind != "call"
            or call.expand
            or not 0 <= call.pc < stmt.pc
            or stmt.start != (call.span[0] if call.span else call.pc)
            or code[call.pc].name != "CALL"
            or code[call.pc].c != 2
        ):
            return test
        # A register read on the left may be observable. A materialized
        # literal on the left can also have been loaded after a reversed
        # comparison's call, so leave its register order alone.
        if call is right and (
            (left.kind == "literal" and left.span)
            or not _before(test, call, self.captured, self.delayed_method)
        ):
            return test
        return call

    def _guarded_puc_compare(self, output: list[Statement], stmt: Statement, test: Expr) -> None:
        """Recover a short-circuit argument in the first comparison of a Lua 5.1 guard."""
        call = self._guarded_compare_operand(stmt, test)
        if call is test or len(call.args) < 2 or not output:
            return
        ssa = self.ssa
        cfg = ssa.cfg
        op = cfg.code[call.pc]
        if (
            op.b != len(call.args)
            or (result := ssa.writes[call.pc].get(op.a)) is None
            or ssa.uses.get(result) != [stmt.pc]
        ):
            return

        # Try the existing argument join without consuming any statements
        # until the entire evaluation prefix has a single entry.
        parts = output[-len(call.args) :]
        width = len(parts)
        use = replace(stmt, rhs=(call,))
        self._guarded_arguments(parts, use)
        if len(parts) == width:
            return
        start = use.start
        at = len(output) - (width - len(parts))
        if any(
            part.local or (part.pc, call.pc) in self.retained_slots for part in output[at:]
        ) or any(
            pred < 0 or not start <= cfg.blocks[pred].stop - 1 < stmt.pc
            for pc in range(start + 1, stmt.pc + 1)
            if (block := cfg.blocks.get(pc)) is not None
            for pred in block.predecessors
        ):
            return

        value = test.substitute(call, use.rhs[0])
        if at and start not in self.targets:
            previous = output[at - 1]
            # The other operand may occupy the slot below the callee.
            # Retry the ordinary comparison fold with the restored call
            # span so > and >= can preserve the native evaluation order.
            if (
                previous.kind == "assign"
                and not previous.local
                and len(previous.lhs) == 1
                and previous.lhs[0].reg == op.a - 1
                and previous.last + 1 == start
            ):
                branch = replace(
                    stmt,
                    kind="branch",
                    start=start,
                    last=stmt.pc + 1,
                    rhs=(value,),
                    body=[],
                    other=[],
                )
                if self._fold(previous, branch):
                    at -= 1
                    start = previous.start
                    value = branch.rhs[0]
        stmt.rhs = (stmt.rhs[0].substitute(test, value),)
        stmt.start = start
        del output[at:]

    def _numeric_for_inputs(self, output: list[Statement], loop: Statement) -> None:
        """Restore a private short-circuit initializer to a numeric-for header."""
        ssa = self.ssa
        cfg = ssa.cfg
        prep = cfg.code[loop.pc]
        if prep.name != "FORPREP" or not prep.modern or len(loop.rhs) != 3:
            return

        # The first lift can fold a straight-line suffix of the control
        # expressions. A conditional join leaves the earlier inputs as
        # separate statements until the structured diamond is simplified.
        pending: list[Expr] = []
        for offset, ref in enumerate(loop.rhs):
            if ref.kind == "reg" and (ref.reg, ref.pc) == (prep.a + offset, prep.pc):
                if offset != len(pending):
                    return
                pending.append(ref)
        if not pending or len(output) < len(pending):
            return

        parts = output[-len(pending) :]
        end = loop.start
        merged = False
        for part, ref in zip(reversed(parts), reversed(pending), strict=True):
            if (
                part.kind != "assign"
                or part.local
                or len(part.lhs) != 1
                or len(part.rhs) != 1
                or not 0 <= part.start <= part.pc <= part.last == end - 1
                or (part.lhs[0].kind, part.lhs[0].reg, part.lhs[0].text)
                != ("reg", ref.reg, ref.text)
                or ref.text in self.local_names
                or "[" in ref.text
                or self.observed(ref, part.last)
                or (part.pc, prep.pc) in self.retained_slots
                or (part.pc, prep.pc) in self.guidance.retain
                or any(
                    node.reg >= prep.a or node.kind in ("wrapped", "function")
                    for node in part.rhs[0].walk()
                )
            ):
                return
            phi = ssa.phis.get(end, {}).get(ref.reg)
            if phi is not None:
                value = part.rhs[0]
                if (
                    value.kind != "bin"
                    or value.text not in ("and", "or")
                    or ssa.reads[prep.pc].get(ref.reg) != phi.value
                    or ssa.uses.get(phi.value) != [prep.pc]
                    or not ssa.private_join(phi, part.start, end)
                ):
                    return
                merged = True
            elif not self._single_use(part, ref.reg, ref):
                return
            end = part.start

        # Every path into the recovered header must evaluate its prefix.
        # A lower slot write or a scope operation would be a separate
        # statement, even if the visible tail produced a private value.
        if (
            not merged
            or any(
                any(
                    pred < 0 or not end < cfg.blocks[pred].stop <= prep.pc
                    for pred in cfg.blocks[pc].predecessors
                )
                for pc in range(end + 1, prep.pc + 1)
                if pc in cfg.blocks
            )
            or any(
                cfg.code[pc].name in ("CLOSE", "TBC")
                or any(reg < prep.a for reg in cfg.effects[pc].writes)
                or (self.visible and self.visible[pc] >> prep.a)
                for pc in range(end, prep.pc)
            )
        ):
            return

        loop.rhs = (*map(_single_value, parts), *loop.rhs[len(parts) :])
        loop.start = end
        del output[-len(parts) :]

    def guarded_calls(self, items: list[Statement], *, else_start: int | None = None) -> None:
        """Recover short-circuit expressions in structured statement lists."""
        if self.stack_version or self.delayed_method:
            return
        output: list[Statement] = []
        for stmt in items:
            if stmt.body:
                before_else = stmt.other[0].start if stmt.kind == "if" and stmt.other else None
                self.guarded_calls(stmt.body, else_start=before_else)
            if stmt.other:
                self.guarded_calls(stmt.other)
            if (
                stmt.kind == "repeat"
                and stmt.latch
                and stmt.rhs[0].kind == "call"
                and self.ssa.cfg.code[stmt.pc].modern
            ):
                # The repeat condition shares its body's locals. A
                # comparison materialized immediately before the last
                # call belongs in that condition, before any CLOSE.
                latch = replace(stmt.latch, rhs=stmt.rhs)
                self._guarded_arguments(stmt.body, latch)
                stmt.rhs = latch.rhs
                stmt.latch = latch
            arm = output[-1] if self.jit and output else None
            choice = self._literal_argument(arm) if arm else None
            if choice:
                output[-1] = choice
            if len(stmt.rhs) == 1 and (
                stmt.kind in ("return", "call", "assign", "forin")
                or (
                    stmt.kind == "if"
                    and (
                        self.register_windows
                        or (stmt.pc >= 0 and self.ssa.cfg.code[stmt.pc].modern)
                    )
                )
            ):
                root = call = stmt.rhs[0]
                logical_value = (
                    not self.jit
                    and stmt.kind in ("assign", "return")
                    and root.kind == "bin"
                    and root.text in ("and", "or")
                    and stmt.start >= 0
                    and self.ssa.cfg.code[stmt.start].version == "5.1"
                )
                jit_lazy = (
                    self.jit is not None
                    and stmt.kind in ("assign", "return")
                    and root.kind == "bin"
                    and root.text in ("and", "or")
                )
                if jit_lazy:
                    # Recover a call already folded into the always evaluated
                    # prefix of a lazy value.
                    while call.kind == "bin" and call.text in ("and", "or"):
                        call = call.args[0]
                if stmt.kind == "if" or logical_value:
                    # The first operand is always evaluated. Later operands
                    # can be conditional or observe changes made by this call.
                    while (call.kind == "un" and call.text == "not ") or (
                        call.kind == "bin" and call.text in ("and", "or")
                    ):
                        call = call.args[0]
                    if stmt.kind == "if":
                        if self.jit:
                            call = self._guarded_compare_operand(stmt, call)
                        elif self.paired_tests:
                            self._guarded_puc_compare(output, stmt, call)
                if (
                    call.kind == "call"
                    and len(call.args) > 1
                    and (not logical_value or call.pc == stmt.start)
                ):
                    use = stmt if root is call else replace(stmt, rhs=(call,))
                    if (
                        stmt.kind != "forin"
                        and len(output) >= (3 if self.jit else 2)
                        and len(call.args) >= 3
                    ):
                        if self.jit:
                            self._guarded_jit_method(output, use, nested=root is not call)
                        if use.rhs[0].kind == "call" and not jit_lazy:
                            self._guarded_method(output, use)
                    if use.rhs[0].kind == "call" and not (logical_value or jit_lazy):
                        self._guarded_arguments(output, use)
                    if root is not call and use.rhs[0] is not call:
                        stmt.rhs = (root.substitute(call, use.rhs[0]),)
                        stmt.start = use.start
            if stmt.kind == "for" and stmt.pc >= 0:
                self._numeric_for_inputs(output, stmt)
            # A private result can also feed another operation or become
            # a local initializer. Keep explicit arms for an older binding.
            if arm and choice and output and output[-1] is choice and not self._choice_slot(arm):
                output[-1] = arm
            if output and (value := self._upvalue_field_value(output[-1], stmt)) is not None:
                stmt.start = output.pop().start
                stmt.rhs = (value,)
            if self.jit and self.reserved_keys and self._reserved_field(output, stmt):
                continue
            saved = self._saved_conditional_store(output, stmt)
            if saved:
                del output[-saved:]
            elif output and self._conditional_store(output[-1], stmt):
                output.pop()
            output.append(stmt)
        # The last choice in an arm has no following consumer. A fresh
        # result slot or a jump into the enclosing arm's skip can prove
        # that the two writes came from a single expression.
        if (
            self.jit
            and output
            and (choice := self._literal_argument(output[-1]))
            and (
                self._choice_slot(output[-1])
                or (
                    else_start is not None and self._threaded_literal_choice(output[-1], else_start)
                )
            )
        ):
            output[-1] = choice
        elif self.jit and output and else_start is not None:
            output[-1] = self._threaded_self_choice(output[-1], else_start) or output[-1]
        items[:] = output

    def _first_puc_constant_uses(self) -> dict[int, int]:
        if self._constant_first_use is None:
            self._constant_first_use = {}
            for pc, effects in enumerate(self.ssa.cfg.effects):
                for slot in effects.constants:
                    self._constant_first_use.setdefault(slot, pc)
        return self._constant_first_use

    def _field_order(self, tmp: Statement, store: Statement) -> Literal["key", "value"] | None:
        """Which part of the field introduced the earlier constant?"""
        return self._constant_order(tmp, store.pc)

    def _constant_order(
        self, tmp: Statement, pc: int, constant: int | None = None
    ) -> Literal["key", "value"] | None:
        if tmp.start < 0 or pc < 0:
            return None
        if self.jit:
            # Normalized constants reflect instruction order. LuaJIT interns
            # strings, templates and closures in a separate native GC pool.
            slots = self.jit.jit_gc_slots
            start = self.jit.native_pcs[tmp.start]
            stop = self.jit.native_pcs[tmp.last]
            target = self.jit.native_pcs[pc]
            key = slots.get(target)
            if key is None:
                return None
            if self._constant_first_use is None:
                self._constant_first_use = {slot: pc for pc, slot in reversed(slots.items())}
            first = self._constant_first_use
            refs = (slots[pc] for pc in range(start, stop + 1) if pc in slots)
        else:
            cfg = self.ssa.cfg
            op = cfg.code[pc]
            if constant is not None:
                key = constant
            elif op.name == "SETGLOBAL":
                key = op.bx
            elif op.modern and op.name in ("SETFIELD", "SETTABUP"):
                key = op.b
            elif op.name in ("SETTABLE", "SETTABUP") and op.b >= op.rk_base:
                key = op.b - op.rk_base
            else:
                return None
            start, stop = tmp.start, tmp.last
            first = self._first_puc_constant_uses()
            refs = (slot for pc in range(start, stop + 1) for slot in cfg.effects[pc].constants)
        if first.get(key, -1) < start:
            return None
        # A producer can run before SETTABLE even if the parser interned
        # the key first. Only compare the indices of newly referenced slots.
        minimum = min((i for i in refs if i != key and first[i] >= start), default=None)
        if minimum is None:
            return None
        if minimum < key:
            return "value"
        # The RHS can introduce the key itself, for example a.kind
        # inside {kind = a.kind or fallback}. Its early position then
        # provides no reason to break up an existing constructor.
        return "key" if first[key] > stop else None

    def _conditional_operand(self, store: Statement, *, saved_index: bool = False) -> Expr | None:
        """Find the private input of a direct write or a single arithmetic operation."""
        left = store.lhs[0]
        code = self.ssa.cfg.code
        read = store.rhs[0]
        indexed = saved_index and left.kind == "index"
        if self.jit and read.kind == "bin" and (left.kind == "field" or indexed) and store.pc > 0:
            op = code[store.pc]
            if (
                op.name != "SETTABLE"
                or not op.a < op.c < op.rk_base
                or not (0 <= op.b < op.a if indexed else op.b >= op.rk_base)
            ):
                return None
            # The arithmetic updates the joined RHS slot before
            # the store reads the receiver and, for TSETV, the key.
            arithmetic = code[store.pc - 1]
            read, operand = read.args
            if (
                store.start != arithmetic.pc
                or store.pc in self.targets
                or read.pc != arithmetic.pc
                or arithmetic.semantic not in BINARY
                or not arithmetic.a == arithmetic.b == op.c
                or (
                    indexed
                    and not (
                        operand.kind == "reg"
                        and (operand.reg, operand.pc) == (arithmetic.c, arithmetic.pc)
                        and 0 <= operand.reg < op.a
                        and "[" not in operand.text
                    )
                )
                or (
                    not indexed and (operand.kind != "literal" or arithmetic.c < arithmetic.rk_base)
                )
                or (result := self.ssa.writes[arithmetic.pc].get(op.c)) is None
                or self.ssa.reads[op.pc].get(op.c) != result
                or self.ssa.uses.get(result) != [op.pc]
            ):
                return None
        if read.kind != "reg":
            return None
        return read

    def _jit_guarded_index_arithmetic(
        self, receiver: Statement, tmp: Statement, store: Statement, key: Expr
    ) -> bool:
        """Check the two distinct receiver evaluations and both in-place key reads."""
        jit = self.jit
        cfg = self.ssa.cfg
        put = cfg.code[store.pc]
        if (
            jit is None
            or key.kind != "reg"
            or not 0 <= receiver.start == receiver.pc - 1 == tmp.start - 2
            or receiver.last != receiver.pc
            or tmp.start + 5 != tmp.pc
            or tmp.last != tmp.pc
            or tmp.last + 1 != store.start
            or len(tmp.rhs) != 1
            or (choice := tmp.rhs[0]).kind != "bin"
            or choice.text != "or"
            or (lookup := choice.args[0]).kind != "index"
            or (index := lookup.args[1]).kind != "reg"
        ):
            return False
        dst_base, dst_field, src_base, src_field, get, test, jump, fallback = cfg.code[
            receiver.start : store.start
        ]
        # Keep both receiver chains as separate AST nodes. Even identical
        # operands can trigger different metamethod results on each read.
        # The key remains a register read at GETTABLE and again at SETTABLE.
        return (
            dst_base.name
            == dst_field.name
            == src_base.name
            == src_field.name
            == get.name
            == "GETTABLE"
            and dst_base.a == dst_field.a == dst_field.b == put.a
            and src_base.a == src_field.a == src_field.b == get.a == get.b == put.c
            and 0 <= dst_base.b < put.a
            and 0 <= dst_base.c < put.a
            and (src_base.b, src_base.c) == (dst_base.b, dst_base.c)
            and dst_field.c == src_field.c >= dst_field.rk_base
            and (index.reg, index.pc, index.text) == (put.b, get.pc, key.text)
            and get.c == put.b
            and (test.name, test.a, test.c) == ("TEST", put.c, 1)
            and (jump.name, jump.target) == ("JMP", store.start)
            and jit.jit_jump_bases.get(jit.native_pcs[jump.pc]) == put.c + 1
            and (fallback.name, fallback.a) == ("LOADK", put.c)
            and all(pc not in self.targets for pc in range(dst_field.pc, fallback.pc + 1))
        )

    def _saved_conditional_store(self, pending: list[Statement], store: Statement) -> int:
        """Consume an indexed assignment's address and lazy value together."""
        if (
            len(pending) < 2
            or store.kind != "assign"
            or len(store.lhs) != 1
            or len(store.rhs) != 1
            or store.pc < 0
            or store.lhs[0].kind not in ("field", "index")
        ):
            return 0
        code = self.ssa.cfg.code
        op = code[store.pc]
        left = store.lhs[0]
        read = self._conditional_operand(store, saved_index=True)
        if read is None or "[" in read.text:
            return 0
        base = left.args[0]
        key = left.args[1] if left.kind == "index" else None
        receiver, tmp = pending[-2:]
        # Lua 5.4 can save a field of an upvalue as the receiver. A
        # fresh GETTABUP in the same slot establishes its lifetime.
        modern = op.modern
        if not self.paired_tests and (
            not op.modern
            or not self.register_windows
            or op.k
            or op.name != "SETTABLE"
            or key is None
            or key.kind != "reg"
            or not 0 <= key.reg < op.a
            or not 0 <= receiver.start == receiver.pc == receiver.last
            or code[receiver.pc].name != "GETTABUP"
            or op.pc + 1 >= len(code)
            or op.pc + 1 in self.targets
            or code[op.pc + 1].name != "GETTABUP"
            or code[op.pc + 1].a != op.a
            or self.observed(key, op.pc)
        ):
            return 0
        key_init = None
        if (
            not self.jit
            and len(pending) >= 3
            and key is not None
            and key.kind == "reg"
            and op.b == op.a + 1
            and 0 <= receiver.pc < len(code)
            and code[receiver.pc].name in ("GETUPVAL", "GETGLOBAL", "GETTABLE")
        ):
            receiver, key_init = pending[-3:-1]
        width = 3 if key_init is not None else 2
        if (
            op.name != "SETTABLE"
            or len(receiver.lhs) != 1
            or receiver.lhs[0].reg != base.reg
            or base.kind != "reg"
            or "[" in base.text
            or base.pc != store.pc
            or op.a != base.reg
            or op.c != base.reg + width - 1
            or read.reg != op.c
            or op.c not in self.ssa.phis.get(store.start, {})
            or any(node.reg == op.c for expr in tmp.rhs for node in expr.walk())
            or receiver.pc < 0
            or (not modern and code[receiver.pc].name not in ("GETUPVAL", "GETGLOBAL", "GETTABLE"))
        ):
            return 0
        # A TSETB byte key adds no GC constant or extra evaluation.
        # A TSETS string key still needs the pool-order check below.
        byte_key = (
            self.jit is not None
            and key is not None
            and key.kind == "literal"
            and op.b >= op.rk_base
            and type(byte_index := self.jit.constants[op.b - op.rk_base]) is int
            and 0 <= byte_index <= 255
            and key.text == str(byte_index)
            and self.jit.native_pcs[store.pc] not in self.jit.jit_gc_slots
        )
        if key is not None and (
            key.kind != "literal" or (self.jit and not (key.text.startswith('"') or byte_key))
        ):
            if (
                key.kind != "reg"
                or key.pc != store.pc
                or "[" in key.text
                or key.reg != op.b
                or not (key_init is not None or 0 <= key.reg < op.a)
            ):
                return 0
        elif op.b < op.rk_base:
            return 0
        indexed_arithmetic = False
        if key is not None and read is not store.rhs[0]:
            if not self._jit_guarded_index_arithmetic(receiver, tmp, store, key):
                return 0
            indexed_arithmetic = True
        value = self.inline_temporary(tmp, store, store.rhs[0])
        if value is None:
            return 0
        order = self._field_order(tmp, store)
        if order == "value":
            return 0
        if not self.reclaimed(op.a, store.pc + 1) and not (
            store.pc + 2 == len(code)
            and code[-1].name == "RETURN"
            and (
                (
                    self.jit
                    and code[receiver.pc].name == "GETUPVAL"
                    and code[-1].b == 1
                    and order == "key"
                )
                or (
                    indexed_arithmetic
                    and code[-1].b in (1, 2)
                    and all(reg < op.a for reg in self.ssa.reads[-1])
                )
            )
        ):
            # Terminal evidence comes from constant order or the full
            # dynamic arithmetic window with no live address or result.
            return 0
        if key_init is None:
            address = self.inline_temporary(receiver, replace(store, start=tmp.start), left)
        else:
            assert key is not None
            index = self.inline_temporary(key_init, replace(store, start=tmp.start), key)
            table = self.inline_temporary(receiver, replace(store, start=key_init.start), base)
            address = None if index is None or table is None else replace(left, args=(table, index))
        if address is None:
            return 0
        store.lhs, store.rhs, store.start = (address,), (value,), receiver.start
        return width

    def _conditional_address_observed(self, ref: Expr, pc: int, register_key: bool) -> bool:
        if self.jit:
            return self.observed(ref, pc)
        if self.paired_tests and register_key and ref.reg >= 0 and self.visible:
            # A closure created after the store need not keep the RHS
            # bound. A loop can carry an earlier cell back to this PC.
            return self.observed(ref, pc) or bool(self.visible[pc] & (1 << ref.reg))
        return ref.text in self.captured

    def _boolean_field(self, tmp: Statement, store: Statement) -> bool:
        """LuaJIT materialized a truth value in a reclaimed field slot."""
        if (
            not self.jit
            or store.pc < 3
            or len(store.lhs) != 1
            or store.lhs[0].kind != "field"
            or (value := tmp.rhs[0]).kind != "un"
            or value.text != "not "
            or value.args[0].kind != "un"
            or value.args[0].text != "not "
        ):
            return False
        a, jump, b, write = self.ssa.cfg.code[store.pc - 3 : store.pc + 1]
        return (
            a.name == b.name == "LOADK"
            and jump.name == "JMP"
            and jump.target == write.pc
            and a.a == b.a == write.c
            and write.name == "SETTABLE"
            and write.b >= write.rk_base
            and write.a < write.c < write.rk_base
            and self.reclaimed(write.c, write.pc + 1)
        )

    def _conditional_resource_slot(self, tmp: Statement, store: Instruction, reg: int) -> bool:
        """A call bound to a resource can reclaim a conditional field result."""
        ssa = self.ssa
        cfg = ssa.cfg
        after = store.pc + 1
        if (
            not self.infer_order
            or not store.modern
            or store.name != "SETFIELD"
            or store.k
            or not store.a < store.c == reg
            or not 0 <= tmp.start < store.pc
            or tmp.local
            or tmp.rhs[0].text not in ("and", "or")
            or (tmp.pc, store.pc) in self.retained_slots
            or after >= len(cfg.code)
            or after in self.targets
            or cfg.owner[store.pc] != cfg.owner[after]
        ):
            return False
        read, load = cfg.code[tmp.start], cfg.code[after]
        if (
            (read.name, read.a, read.b, read.c) != ("GETFIELD", reg, store.a, store.b)
            or (load.name, load.a) != ("GETTABUP", reg)
            or (callee := ssa.writes[after].get(reg)) is None
            or len(uses := ssa.uses.get(callee, [])) != 1
        ):
            return False
        call = cfg.code[uses[0]]
        return (
            (call.name, call.a, call.c) == ("CALL", reg, 2)
            and call.pc + 1 < len(cfg.code)
            and cfg.owner[after] == cfg.owner[call.pc + 1]
            and (cfg.code[call.pc + 1].name, cfg.code[call.pc + 1].a) == ("TBC", reg)
        )

    def _conditional_store(self, tmp: Statement, store: Statement) -> bool:
        """Inline a private conditional result into a stable field or indexed write."""
        if (
            store.kind != "assign"
            or store.pc < 0
            or len(store.lhs) != 1
            or not (
                store.lhs[0].kind == "field"
                or (
                    store.lhs[0].kind == "index" and store.lhs[0].args[1].kind in ("reg", "literal")
                )
            )
            or len(store.rhs) != 1
            or (read := self._conditional_operand(store)) is None
            or len(tmp.rhs) != 1
            or (tmp.rhs[0].kind != "bin" and not self._boolean_field(tmp, store))
            or read.reg not in self.ssa.phis.get(store.start, {})
            or any(
                n.kind == "reg" and n.reg == read.reg and n.text == read.text
                for n in tmp.rhs[0].walk()
            )
        ):
            return False
        left = store.lhs[0]
        base = left.args[0]
        register_key = left.kind == "index" and left.args[1].kind == "reg"
        # Some assignments snapshot the receiver before the RHS. A native
        # TSETS or a PUC named-field store can instead read the captured
        # receiver directly after the RHS has run.
        op = self.ssa.cfg.code[store.pc]
        resource = not self.register_windows and self._conditional_resource_slot(tmp, op, read.reg)
        if not (self.register_windows or resource):
            return False
        # PUC field stores read their local receiver after evaluating
        # the RHS, even if that evaluation rebinds it through a closure.
        # An earlier field key distinguishes a store from a separate RHS local.
        late_field = (
            not self.jit
            and (
                (op.version == "5.4" and op.name == "SETFIELD" and not op.k)
                or (op.version == "5.1" and op.name == "SETTABLE" and op.b >= op.rk_base > op.c)
            )
            and base.kind == "reg"
            and base.pc == read.pc == op.pc
            and 0 <= base.reg == op.a < read.reg == op.c
            and tmp.rhs[0].text in ("and", "or")
            and (tmp.pc, store.pc) not in self.retained_slots
            and self._field_order(tmp, store) == "key"
        )
        if left.kind == "index":
            key = left.args[1]
            if register_key:
                # The VM reads the same two local slots at the store.
                # Do not replace an earlier snapshot or a volatile key.
                if (
                    op.name != "SETTABLE"
                    or base.pc != store.pc
                    or key.pc != store.pc
                    or (op.a, op.b, op.c) != (base.reg, key.reg, read.reg)
                    or not 0 <= key.reg < op.c
                    or not 0 <= base.reg < op.c
                    or self._conditional_address_observed(key, op.pc, register_key)
                    or "[" in key.text
                    or (
                        (index := self.ssa.reads[store.pc].get(op.b)) is not None
                        and index[1]
                        and key.text not in self.local_names
                        and self.ssa.uses.get(index) == [store.pc]
                    )
                    or not self.reclaimed(op.c, store.pc + 1)
                ):
                    return False
            elif self.jit:
                if not key.text.startswith('"') or tmp.start < 0:
                    return False
                first = self.ssa.cfg.code[tmp.start]
                # An interned key by itself says nothing about whether
                # the RHS had a separate local. Check for a read of
                # the same field or a TESTSET into a reused scratch slot.
                if self._field_order(tmp, store) != "key" and (
                    not (
                        (first.name, first.a, first.b, first.c) == ("GETTABLE", op.c, op.a, op.b)
                        or (first.name == "TESTSET" and first.b < first.a == op.c)
                    )
                    or not self.reclaimed(op.c, store.pc + 1)
                ):
                    return False
        if (
            base.kind != "reg"
            or (
                read is not store.rhs[0]
                and (
                    not self.reclaimed(read.reg, op.pc + 1)
                    or base.pc != op.pc
                    or base.reg != op.a
                    or op.c != read.reg
                    or self.observed(base, op.pc)
                )
            )
            or base.reg == read.reg
            or (
                self._conditional_address_observed(base, op.pc, register_key)
                and not (late_field or resource)
                and not (
                    op.name == "SETTABLE"
                    and op.b >= op.rk_base
                    and op.a == base.reg < op.c == read.reg
                    and base.pc == store.pc
                    and (
                        self.jit
                        or (
                            self.paired_tests
                            and left.kind == "field"
                            and op.c < op.rk_base
                            and (
                                self.reclaimed(op.c, op.pc + 1)
                                or (
                                    op.pc + 1 not in self.targets
                                    and self._testset_reclaims(op.c, op.pc + 1)
                                )
                            )
                        )
                    )
                )
            )
            or "[" in base.text
        ):
            return False
        value = self.inline_temporary(tmp, store, store.rhs[0])
        if value is None or self._field_order(tmp, store) == "value":
            return False
        store.start, store.rhs = tmp.start, (value,)
        return True

    def _reservation_after_indices(
        self, output: list[Statement], store: Statement, key: str, owner: Value, start: int
    ) -> bool:
        """Keep runtime index writes in order before a reserved named field."""
        if not self.jit or output[-1].pc == start or store.rhs[0].kind == "literal":
            return False
        hint = self.jit.jit_tables[start]
        template = self.jit.templates[start]
        stop = len(output)
        late = (
            len(template) == 1
            and not hint.capacity
            and self.jit.native_pcs[start] < hint.previous_object_pc < self.jit.native_pcs[store.pc]
        )
        if late:
            # The sole reservation entered the object pool *after*
            # parsing part of its initializer. An earlier {p=nil}
            # followed by t[k]=... and t.p=... would have allocated
            # the template before those objects.
            if store.rhs[0].kind == "reg":
                child = output[-1]
                if len(child.rhs) != 1 or child.rhs[0].kind != "table":
                    return False
                value = self.inline_temporary(child, store, store.rhs[0])
                if value is None:
                    return False
                store = replace(store, rhs=(value,), start=child.start)
                stop -= 1
            if (
                stop == 0
                or output[stop - 1].pc == start
                or hint.previous_object_pc < self.jit.native_pcs[store.start]
            ):
                return False
        elif (
            not hint.dump_nil_keys
            or (not hint.capacity and all(isinstance(k, bytes) for k, _ in template))
            or store.rhs[0].kind == "reg"
        ):
            # A LuaJIT 2.0 reservation can also survive a resize via
            # a runtime hash field.
            return False
        base = store.lhs[0].args[0]
        first = stop - 1
        while first >= 0 and output[first].pc > start:
            item = output[first]
            if (
                len(output) - first > 64
                or item.kind != "assign"
                or len(item.lhs) != 1
                or item.lhs[0].kind != "index"
                or item.lhs[0].args[0].text != base.text
            ):
                return False
            first -= 1
        if first < 0:
            return False
        init = output[first]
        if (
            init.kind != "assign"
            or init.pc != start
            or len(init.lhs) != 1
            or init.lhs[0].text != base.text
            or len(init.rhs) != 1
            or init.rhs[0].kind != "table"
            or (late and len(init.rhs[0].args) != 1)
            or any(v.expand for v in init.rhs[0].args)
        ):
            return False
        fields = list(init.rhs[0].args)
        matches = [
            i
            for i, f in enumerate(fields)
            if f.kind == "pair" and f.pc < 0 and _key(f) == key and f.args[-1].text == "nil"
        ]
        if len(matches) != 1:
            return False
        del fields[matches[0]]
        used = set()
        cursor = init.last + 1
        for item in [*output[first + 1 : stop], store]:
            if (
                item.kind != "assign"
                or item.start != cursor
                or len(item.lhs) != 1
                or len(item.rhs) != 1
                or self.ssa.cfg.code[item.pc].name != "SETTABLE"
                or self.ssa.cfg.code[item.pc].a != base.reg
                or self.ssa.reads[item.pc].get(base.reg) != owner
            ):
                return False
            left, value = item.lhs[0], item.rhs[0]
            if (
                (item is not store and left.kind != "index")
                or left.args[0].text != base.text
                or left.args[0].reg != base.reg
                or (value.kind == "literal" and left.args[1].kind == "literal")
                or any(n.reg == base.reg for e in (*left.args[1:], value) for n in e.walk())
            ):
                return False
            fields.append(
                Expr(
                    "pair",
                    left.text,
                    (*left.args[1:], value.single()),
                    pc=item.pc,
                    span=(item.start, item.last),
                )
            )
            cursor = item.last + 1
            used.add(item.pc)
        if any(
            pc < store.pc and pc not in used and (pc, base.reg) not in self.consumed
            for pc in self.ssa.uses[owner]
        ) or not self._private_fill(start, store.pc, base.reg):
            return False
        self.reserved_keys[start].pop(key)
        self.consumed.update((pc, base.reg) for pc in used)
        joined = replace(init.rhs[0], args=tuple(fields))
        init.rhs = (template_layout(self.jit, start, joined, complete=False),)
        init.last = store.last
        del output[first + 1 :]
        return True

    def _reserved_field(self, output: list[Statement], store: Statement) -> bool:
        """Join a deferred LuaJIT field only while its template remains private."""
        if not output or store.kind != "assign" or len(store.lhs) != 1 or len(store.rhs) != 1:
            return False
        left = store.lhs[0]
        if left.kind not in ("field", "index") or self.ssa.cfg.code[store.pc].name != "SETTABLE":
            return False
        key = _key(left)
        base = left.args[0]
        reg = base.reg
        if (
            not key
            or not key.startswith('"')
            or reg < 0
            or self.observed(base, store.pc)
            or "[" in base.text
        ):
            return False
        owner = self.ssa.reads[store.pc].get(reg)
        if owner is None or self.local_starts.get(owner, store.pc + 1) <= store.pc:
            return False
        start = self.ssa.lifetimes[owner][0]
        if key not in self.reserved_keys.get(start, {}):
            return False
        if self._reservation_after_indices(output, store, key, owner, start):
            return True
        after = output[-1]
        tmp = None if after.pc == start else after
        if tmp and len(output) < 2:
            return False
        init = output[-2] if tmp else after
        if (
            init.kind != "assign"
            or init.pc != start
            or len(init.lhs) != 1
            or init.lhs[0].text != base.text
            or len(init.rhs) != 1
            or init.rhs[0].kind != "table"
            or self.ssa.writes[start].get(reg) != owner
        ):
            return False
        table = init.rhs[0]
        if any(f.expand for f in table.args):
            return False
        value = store.rhs[0].single()
        if tmp:
            inlined = self.inline_temporary(tmp, store, value)
            if inlined is None:
                return False
            value = inlined
        # A direct assignment interns its name before the RHS. LuaJIT
        # fills a constructor reservation after parsing the value. Keep
        # this check when a retry has already inlined the temporary.
        if (
            left.kind == "field"
            and value.kind == "bin"
            and (tmp or store.start < store.pc)
            and self._field_order(tmp or replace(store, last=store.pc - 1), store) == "key"
        ):
            return False
        if any(e.reg == reg for e in value.walk()):
            return False
        # A TDUP can contain a nil reservation with no later initializer.
        # Replace only this specific key, keeping all other placeholders.
        fields = []
        placeholders = []
        writes = set()
        removed = False
        for f in table.args:
            if f.kind == "pair":
                current = _key(f)
                if f.pc >= 0 and current is None:
                    # A computed key can alias the reservation. Moving a
                    # later literal into TDUP would put it before that store.
                    return False
                if current == key:
                    if removed or f.pc >= 0 or f.args[-1] != Expr("literal", "nil"):
                        return False
                    removed = True
                    continue
                if f.pc >= 0:
                    writes.add(f.pc)
                elif current in self.reserved_keys[start] and f.args[-1] == Expr("literal", "nil"):
                    # LuaJIT 2.0 can discard a nil reservation on a
                    # later hash resize. Emit these after dynamic fields.
                    placeholders.append(f)
                    continue
            fields.append(f)
        if not removed or any(pc < store.pc and pc not in writes for pc in self.ssa.uses[owner]):
            return False
        if not self._private_fill(start, store.pc, reg):
            return False
        pair = Expr(
            "pair",
            left.text,
            (*left.args[1:], value),
            pc=store.pc,
            span=(tmp.start if tmp else store.start, store.last),
        )
        self.reserved_keys[start].pop(key)
        result = replace(table, args=(*fields, pair, *placeholders))
        if self.jit:
            result = place_constants(self.jit, start, result)
            if self.legacy_order is not None and not self.reserved_keys[start]:
                result = self.legacy_order.arrange(start, result, delayed=True)
        init.rhs = (result,)
        init.last = store.last
        self.consumed.add((store.pc, reg))
        if tmp:
            output.pop()
        return True

    def inline_temporary(self, tmp: Statement, store: Statement, value: Expr) -> Expr | None:
        """Consume a single-use producer or the closed phi of one lazy value."""
        if (
            tmp.kind != "assign"
            or len(tmp.lhs) != 1
            or len(tmp.rhs) != 1
            or tmp.last + 1 != store.start
            or tmp.lhs[0].kind != "reg"
            or tmp.lhs[0].text in self.local_names
        ):
            return None
        dest = tmp.lhs[0]
        refs = [v for v in value.walk() if v.reg == dest.reg]
        if len(refs) != 1 or refs[0].text != dest.text or refs[0].kind != "reg":
            return None
        ref = refs[0]
        producer = tmp.rhs[0]
        if producer.kind == "name" or (producer.kind == "reg" and producer.text in self.captured):
            # A temporary can snapshot a mutable binding before evaluating
            # a key or the opposite operand. Retain that read order.
            if any(
                e.kind in ("index", "bin", "pair")
                and len(e.args) == 2
                and e.args[0] is ref
                and e.args[1].kind not in ("reg", "literal")
                for e in value.walk()
            ):
                return None
        if (
            ref.pc < 0
            or self.observed(ref, ref.pc)
            or (tmp.pc, ref.pc) in self.guidance.retain
            or not _before(value, ref, self.captured, self.delayed_method)
        ):
            return None
        phi = self.ssa.phis.get(store.start, {}).get(ref.reg)
        if phi:
            op = self.ssa.cfg.code[store.pc]
            comparison = producer.kind == "bin" and producer.text in (
                "==",
                "~=",
                "<",
                "<=",
                ">",
                ">=",
            )
            # A materialized comparison can be the store's scratch
            # result when the return immediately reclaims that slot.
            reused = (
                comparison
                and op.name == "SETUPVAL"
                and self.jit is None
                and self.return_reuses_slot(op.a, op.pc + 1)
                and self._upvalue_write_order(tmp, op) is not False
            )
            upvalue_comparison = (
                comparison
                and (self.paired_tests or reused)
                and op.name == "SETUPVAL"
                and op.a == ref.reg
                and store.start == store.pc == ref.pc
                and store.rhs == (ref,)
                and not tmp.local
                and not producer.expand
                and (tmp.pc, ref.pc) not in self.retained_slots
                and (not self.visible or not (self.visible[ref.pc] & (1 << ref.reg)))
                and (
                    reused
                    or (not self.jit and self._upvalue_write_order(tmp, op) is True)
                    or (self.jit is not None and self.reclaimed(op.a, op.pc + 1))
                    or (
                        self.jit is None
                        and op.pc + 2 < len(self.ssa.cfg.code)
                        and (reload := self.ssa.cfg.code[op.pc + 1]).name == "GETUPVAL"
                        and (reload.a, reload.b) == (op.a, op.b)
                        and (test := self.ssa.cfg.code[op.pc + 2]).name == "TEST"
                        and test.a == op.a
                        and self.ssa.cfg.owner[op.pc] == self.ssa.cfg.owner[test.pc]
                    )
                )
            )
            if (
                not (
                    self._boolean_field(tmp, store)
                    or (producer.kind == "bin" and producer.text in ("and", "or"))
                    or (comparison and op.name in ("SETTABLE", "SETFIELD", "SETI"))
                    or upvalue_comparison
                )
                or self.ssa.reads[ref.pc].get(ref.reg) != phi.value
                or self.ssa.uses.get(phi.value) != [ref.pc]
                or not self.ssa.private_join(phi, tmp.start, store.start)
            ):
                return None
        elif store.start in self.targets or not self._single_use(tmp, ref.reg, ref):
            return None
        return value.substitute(ref, _single_value(tmp))

    def _list_fields(self, pending: list[Statement], base: Expr, owner: Value) -> list[Expr] | None:
        """Read consecutive stores, optionally preceded by one private producer."""
        if self.jit:
            # Resolving an inner constructor can expose the complete call
            # that produced a TSETB value. Only consume its private argument
            # sequence on this copy, in case another store fails to join.
            ordered: list[Statement] = []
            for stmt in pending:
                if (
                    stmt.kind == "assign"
                    and len(stmt.lhs) == len(stmt.rhs) == 1
                    and stmt.lhs[0].kind == "index"
                    and stmt.lhs[0].args[0].reg == base.reg
                    and stmt.lhs[0].args[1].kind == "literal"
                    and stmt.lhs[0].args[1].text.isdecimal()
                    and stmt.rhs[0].kind == "call"
                    and self.ssa.reads[stmt.pc].get(base.reg) == owner
                ):
                    stmt = replace(stmt)
                    self._guarded_arguments(ordered, stmt, constructor=True)
                ordered.append(stmt)
            pending = ordered
        fields = []
        tmp = None
        for store in pending:
            if store.kind != "assign" or len(store.lhs) != 1 or len(store.rhs) != 1:
                return None
            left = store.lhs[0]
            if left.kind == "reg" and tmp is None:
                tmp = store
                continue
            if (
                left.kind not in ("field", "index")
                or left.args[0].text != base.text
                or left.args[0].reg != base.reg
                or self.ssa.reads[store.pc].get(base.reg) != owner
                or self.ssa.cfg.code[store.pc].name != "SETTABLE"
                or self.ssa.cfg.code[store.pc].a != base.reg
            ):
                return None
            value = store.rhs[0]
            if tmp is not None:
                if value.kind != "reg":
                    return None
                inlined = self.inline_temporary(tmp, store, value)
                if inlined is None:
                    return None
                value, tmp = inlined, None
            fields.append(Expr("pair", left.text, (*left.args[1:], value.single()), pc=store.pc))
        return fields if tmp is None else None

    def _open_tail(self, pending: list[Statement], tail_call: Statement) -> None:
        """Fold the producer without closing the final result list."""
        tail = tail_call.rhs[0]
        if tail.kind == "call":
            self._guarded_arguments(pending, tail_call, constructor=True)
            tail = tail_call.rhs[0]
            if pending and tail.args[0].kind == "reg":
                prev = pending[-1]
                ref = tail.args[0]
                if (
                    prev.kind == "assign"
                    and len(prev.lhs) == len(prev.rhs) == 1
                    and prev.lhs[0].text == ref.text
                    and prev.lhs[0].reg == ref.reg
                    and prev.last + 1 == tail_call.start
                    and ref.text not in self.local_names
                    and (prev.pc, ref.pc) not in self.guidance.retain
                    and self._single_use(prev, ref.reg, ref)
                ):
                    tail = replace(tail, args=(_single_value(prev), *tail.args[1:]))
                    tail_call.start = pending.pop().start
                    tail_call.rhs = (tail,)

    def _open_table(self, output: list[Statement], stmt: Statement) -> bool:
        args = stmt.rhs[0].args
        offset = self.open_offsets.get(stmt.pc)
        if offset is None or len(args) < 4 or not args[-1].expand:
            return False
        base = args[1]
        if (self.jit and len(args) != 4) or (not self.jit and offset):
            return False
        reg = base.reg
        if base.kind != "reg" or reg < 0 or self.observed(base, stmt.pc) or "[" in base.text:
            return False
        owner = self.ssa.reads[stmt.pc].get(reg)
        if not owner or not owner[1]:
            return False
        start = self.ssa.lifetimes[owner][0]
        if self.ssa.cfg.code[start].name != "NEWTABLE" or start >= stmt.pc:
            return False
        at = len(output) - 1
        while at >= 0 and output[at].pc > start:
            at -= 1
        if at < 0:
            return False
        init = output[at]
        if (
            init.pc != start
            or init.kind != "assign"
            or len(init.lhs) != 1
            or len(init.rhs) != 1
            or init.lhs[0].kind != "reg"
            or init.lhs[0].reg != reg
            or init.lhs[0].text != base.text
            or init.rhs[0].kind != "table"
            or self.ssa.writes[start].get(reg) != owner
            or not self._private_fill(start, stmt.pc, reg)
        ):
            return False

        if self._direct_open_table(output, stmt, at, owner, offset):
            return True
        return stage_fields(self, output, at, stmt, owner, offset)

    def _direct_open_table(
        self, output: list[Statement], stmt: Statement, at: int, owner: Value, offset: int
    ) -> bool:
        args = stmt.rhs[0].args
        base, fixed, tail = args[1], args[3:-1], args[-1]
        reg = base.reg
        init = output[at]
        start = init.pc
        table = init.rhs[0]
        if (
            fixed
            and at + 1 < len(output)
            and self._private_prefix(init, owner, stmt.pc)
            and all(
                field.kind == "pair" and field.text and field.args[-1].kind == "literal"
                for field in table.args
            )
            and not any(node.reg == reg for arg in args[3:] for node in arg.walk())
        ):
            # Leave fixed-result computations in place. Only a private
            # allocation and constant named fields may move past them.
            stmt.kind, stmt.lhs = "assign", init.lhs
            stmt.rhs = (replace(table, args=(*table.args, *args[3:])),)
            self.delayed_tables[init.pc] = tuple(range(init.pc, init.last + 1))
            del output[at]
            return True

        # Work on a private prefix. No actual statement is removed on a failed match.
        pending = [self._literal_argument(op) or op for op in output[at + 1 :]]
        tail_call = replace(stmt, rhs=(tail,))
        if not fixed:
            # A prefix evaluated before a fixed expression cannot move
            # across it to become part of the final call.
            self._open_tail(pending, tail_call)
            tail = tail_call.rhs[0]
        fields = list(table.args)
        writes = {v.pc for v in fields if v.kind == "pair" and v.pc >= 0}
        # Converting TSETB pairs to positional fields discards their key
        # nodes. Count only stores already absorbed by this allocation.
        writes.update(
            pc
            for pc in self.ssa.uses[owner]
            if start < pc <= init.last
            and (pc, reg) in self.consumed
            and self.ssa.cfg.code[pc].name == "SETTABLE"
            and self.ssa.cfg.code[pc].a == reg
        )
        delayed: Statement | None = None
        if self.jit and pending and pending[0].kind == "if":
            # A conditional may compute one later element. Moving an
            # earlier *read* is only safe for an invariant uncaptured slot
            # or literal. Never move an effect across the test.
            branch = pending.pop(0)
            if any(t.kind not in ("if", "assign") for t in branch.walk()):
                return False
            for field in fields:
                for part in field.walk():
                    if part.kind == "pair" or part.kind == "literal":
                        continue
                    if (
                        part.kind != "reg"
                        or part.text in self.captured
                        or "[" in part.text
                        or any(part.reg in row for row in self.ssa.writes[start + 1 : stmt.pc])
                    ):
                        return False
            delayed = branch
        stores = self._list_fields(pending, base, owner)
        if stores is None:
            return False
        fields.extend(stores)
        writes.update(field.pc for field in stores)
        # Every use before the final open store must be one of these
        # writes. An alias, capture, or a computed key requires the helper.
        if any(pc < stmt.pc and pc not in writes for pc in self.ssa.uses[owner]) or any(
            part.reg == reg for x in (*fields, *fixed, tail) for part in x.walk()
        ):
            return False
        if not self.jit:
            # A PUC SETLIST offset counts earlier batches, not prior
            # indexed writes. A record-only prefix cannot collide with
            # a positional result. Never turn an indexed write into one.
            if not all(
                field.kind == "pair" and (_key(field) or "").startswith('"') for field in fields
            ):
                return False
            fields.extend(fixed)
            offset = len(fixed)
        first = tail.span[0] if tail.span else tail.pc
        if 0 <= first <= stmt.pc:
            tail = replace(tail, span=(first, stmt.last))
        result = open_constructor(table, fields, tail, offset, computed=self.jit is not None)
        if result is None and self.jit and delayed is None:
            result = ordered_tail(
                table,
                fields,
                tail,
                offset,
                template=start in self.jit.templates,
                trimmed=self.jit.templates.get(start) == []
                and not self.jit.jit_tables[start].capacity,
            )
        if result is None:
            return False
        if self.jit:
            result = template_layout(self.jit, start, result, complete=True)
        stmt.kind, stmt.lhs, stmt.rhs = "assign", init.lhs, (result,)
        if delayed is not None:
            stmt.start = pending[0].start if pending else tail_call.start
            self.delayed_tables[init.pc] = tuple(range(init.pc, init.last + 1))
            output[at:] = [delayed]
        else:
            # The allocation owns the SSA definition. Make a nested table
            # eligible for substitution only after proving all its stores.
            self.consumed.update((pc, reg) for pc in writes | {stmt.pc})
            stmt.pc, stmt.start = init.pc, init.start
            del output[at:]
        return True

    def _guarded_comparison_call(self, stmt: Statement) -> None:
        """Join a fixed argument window before its call is folded into an equality test."""
        if not self.register_windows or stmt.kind != "assign" or len(stmt.rhs) != 1:
            return
        ssa = self.ssa
        cfg = ssa.cfg
        op = cfg.code[stmt.pc]
        call = stmt.rhs[0]
        if (
            not op.modern
            or op.name != "CALL"
            or op.b < 2
            or op.c != 2
            or stmt.start != stmt.pc
            or call.kind != "call"
            or len(call.args) != op.b
            or any(
                arg.kind != "reg" or arg.pc != op.pc or arg.reg != op.a + i
                for i, arg in enumerate(call.args)
            )
            or (result := ssa.writes[op.pc].get(op.a)) is None
            or len(uses := ssa.uses.get(result, [])) != 1
        ):
            return
        compare = cfg.code[uses[0]]
        if compare.name != "EQ" or compare.b != compare.a + 1 or op.a not in (compare.a, compare.b):
            return
        other = compare.b if op.a == compare.a else compare.a
        value = ssa.reads[compare.pc].get(other)
        if value is None or (source := ssa.lifetimes[value][0]) < 0:
            return
        producer = cfg.code[source]
        if (
            producer.name != "CALL"
            or producer.a != other
            or producer.c != 2
            or ssa.writes[producer.pc].get(other) != value
        ):
            return

        parts = []
        at = len(self.output)
        after = op.pc
        for arg in reversed(call.args):
            if not at:
                return
            at -= 1
            part = self.output[at]
            if (
                part.kind != "assign"
                or part.local
                or len(part.lhs) != 1
                or len(part.rhs) != 1
                or part.lhs[0].kind != "reg"
                or part.last + 1 != after
                or (part.lhs[0].reg, part.lhs[0].text) != (arg.reg, arg.text)
                or "[" in arg.text
                or (part.pc, op.pc) in self.retained_slots
            ):
                return
            if at and (choice := self._tested_copy_argument(self.output[at - 1], part, op.pc)):
                at -= 1
                part = choice
            parts.append(part)
            after = part.start

        # The entire setup is one expression. A jump into the middle can
        # skip a callee lookup or one of its argument evaluations.
        if (
            any(
                pred < 0 or not after <= cfg.blocks[pred].stop - 1 < op.pc
                for pc in range(after + 1, op.pc + 1)
                if (block := cfg.blocks.get(pc)) is not None
                for pred in block.predecessors
            )
            or any(
                (self.visible and self.visible[pc] >> op.a)
                or any(reg < op.a for reg in cfg.effects[pc].writes)
                for pc in range(after, op.pc)
            )
            or any(node.reg >= op.a for part in parts for node in part.rhs[0].walk())
        ):
            return
        parts.reverse()
        self._guarded_arguments(parts, stmt)
        if not parts:
            del self.output[at:]

    def _tested_copy_argument(
        self, guard: Statement, fallback: Statement, consumer: int
    ) -> Statement | None:
        """Turn a private TESTSET and fall-through value into a candidate argument."""
        if (
            guard.kind != "branch"
            or guard.start != guard.pc
            or guard.last + 1 != fallback.start
            or guard.dest != fallback.last + 1
            or len(guard.body) != 1
        ):
            return None
        test = self.ssa.cfg.code[guard.pc]
        slot = fallback.lhs[0]
        copy = guard.body[0]
        if (
            test.name != "TESTSET"
            or not test.b < test.a == slot.reg
            or copy.kind != "assign"
            or len(copy.lhs) != 1
            or len(copy.rhs) != 1
            or copy.lhs[0].text != slot.text
            or copy.rhs[0].kind != "reg"
            or any(
                (pc, consumer) in self.retained_slots or (pc, consumer) in self.guidance.retain
                for pc in (guard.pc, fallback.pc)
            )
        ):
            return None
        positive = test.k if test.modern else test.c
        value = Expr("bin", "or" if positive else "and", (copy.rhs[0], fallback.rhs[0].single()))
        return replace(fallback, pc=guard.pc, start=guard.start, rhs=(value,))

    def _guarded_arguments(
        self, output: list[Statement], stmt: Statement, *, constructor: bool = False
    ) -> None:
        """Inline the ordered prefix of one call, including merged arguments."""
        call = stmt.rhs[0]
        pc = call.args[0].pc
        cfg = self.ssa.cfg
        if pc < 0 or cfg.code[pc].name not in ("CALL", "TAILCALL"):
            return
        width = 0
        for arg in call.args:
            if arg.pc != pc or arg.kind != "reg":
                break
            width += 1
        if not width or width > len(output):
            return
        # The only remaining prefix may be a selected callee. Argument
        # recovery has already folded the values evaluated after the join.
        if width == 1 and (
            constructor
            or output[-1].local
            or (output[-1].pc, pc) in self.retained_slots
            or len(output[-1].rhs) != 1
            or output[-1].rhs[0].kind != "bin"
            or output[-1].rhs[0].text not in ("and", "or")
        ):
            return
        parts = output[-width:]
        window = self.register_windows or (
            cfg.code[pc].modern
            and 0 <= parts[0].start < pc
            and not any(op.name in ("TBC", "CLOSE") for op in cfg.code[parts[0].start : pc])
        )
        merged = False
        values = []
        for i, part in enumerate(parts):
            arg = call.args[i]
            after = parts[i + 1].start if i + 1 < width else stmt.start
            if (
                part.kind != "assign"
                or len(part.lhs) != 1
                or len(part.rhs) != 1
                or (part.lhs[0].reg, part.lhs[0].text) != (arg.reg, arg.text)
                or part.last + 1 != after
                or arg.text in self.local_names
                or self.observed(arg, pc)
                or (part.pc, pc) in self.guidance.retain
            ):
                return
            value = part.rhs[0]
            if value.kind == "bin" and (
                value.text in ("and", "or")
                or (
                    window
                    and value.text in ("==", "~=", "<", "<=", ">", ">=")
                    and arg.reg in self.ssa.phis.get(after, {})
                )
            ):
                # No external control path enters this merge. Its value
                # must feed this argument and no later read or phi input.
                phi = self.ssa.phis.get(after, {}).get(arg.reg)
                if (
                    not phi
                    or self.ssa.reads[pc].get(arg.reg) != phi.value
                    or self.ssa.uses.get(phi.value) != [pc]
                    or not self.ssa.private_join(phi, part.start, after)
                ):
                    return
                merged = True
            elif after in self.targets or not self._single_use(part, arg.reg, arg):
                return
            values.append(_single_value(part))
        # A private constructor can depend on the whole contiguous
        # call prefix, even when every argument has a single definition.
        if not merged and not constructor:
            return
        stmt.start = parts[0].start
        stmt.rhs = (replace(call, args=(*values, *call.args[width:])),)
        del output[-width:]

    def _conditional_record_argument(
        self, init: Statement, store: Statement, ref: Expr, call: Instruction
    ) -> Statement | None:
        """Match a private one-field TNEW with a lazy value in the next slot."""
        assert self.jit is not None
        if (
            init.kind != "assign"
            or init.local
            or len(init.lhs) != 1
            or len(init.rhs) != 1
            or init.rhs[0].kind != "table"
            or init.rhs[0].args
            or not 0 <= init.start == init.pc == init.last == store.start - 1
            or store.kind != "assign"
            or len(store.lhs) != 1
            or len(store.rhs) != 1
            or not store.start < store.pc == store.last
        ):
            return None
        left, value = store.lhs[0], store.rhs[0]
        ssa = self.ssa
        op = ssa.cfg.code[store.pc]
        reg = ref.reg
        hint = self.jit.jit_tables.get(init.pc)
        if (
            hint is None
            or hint.capacity
            or hint.hash_bits != 1
            or init.pc in self.jit.templates
            or op.name != "SETTABLE"
            or op.a != reg
            or not 0 <= op.b < call.a
            or op.c != reg + 1
            or left.kind != "index"
            or left.args[0].kind != "reg"
            or left.args[0].text != ref.text
            or (left.args[0].reg, left.args[0].pc) != (reg, store.pc)
            or left.args[1].kind != "reg"
            or (left.args[1].reg, left.args[1].pc) != (op.b, store.pc)
            or self.observed(left.args[1], store.pc)
            or value.kind != "bin"
            or value.text not in ("and", "or")
            or any(node.kind == "reg" and node.reg >= call.a for node in value.walk())
            or (phi := ssa.phis.get(store.pc, {}).get(op.c)) is None
            or ssa.reads[store.pc].get(op.c) != phi.value
            or ssa.uses.get(phi.value) != [store.pc]
            or not ssa.private_join(phi, store.start, store.pc)
            or (owner := ssa.writes[init.pc].get(reg)) is None
            or ssa.reads[store.pc].get(reg) != owner
            or ssa.reads[call.pc].get(reg) != owner
            or ssa.uses.get(owner) != [store.pc, call.pc]
            or (init.pc, store.pc) in self.guidance.retain
            or (init.pc, store.pc) in self.retained_slots
            or not self._private_fill(init.pc, store.pc, reg)
        ):
            return None
        # Keep the original field write before later arguments that can
        # call back into Lua or rebind an input.
        pair = Expr("pair", args=(left.args[1], value), pc=store.pc, span=(store.start, store.pc))
        return replace(init, rhs=(replace(init.rhs[0], args=(pair,)),), last=store.last)

    def _guarded_jit_method(
        self,
        output: list[Statement],
        stmt: Statement,
        *,
        nested: bool,
        constructor: bool = False,
    ) -> None:
        """Recover the ordered argument prefix of a fixed LuaJIT method call."""
        call = stmt.rhs[0]
        pc = call.pc
        ssa = self.ssa
        cfg = ssa.cfg
        if self.jit is None or not 0 <= stmt.start <= pc < len(cfg.code):
            return
        op = cfg.code[pc]
        # The lifter also marks calls that discard every result as expandable.
        if (
            op.name != "CALL"
            or op.b != len(call.args)
            or op.c == 0
            or (call.expand and not (op.c == 1 and stmt.kind == "call"))
            or (nested and stmt.start != pc and (not call.span or call.span[0] != stmt.start))
        ):
            return
        width = 0
        for arg in call.args:
            if arg.kind != "reg" or arg.pc != pc:
                break
            if arg.reg != op.a + width + (self.jit.call_gap if width else 0):
                return
            width += 1
        if not 3 <= width <= len(output):
            return
        stop = len(output)
        parts: list[tuple[Statement, int | None]] = []
        # An argument normally occupies one statement. A delayed record
        # occupies two until the complete method window has been verified.
        for i in range(width - 1, 1, -1):
            part = output[stop - 1]
            record = None
            if i < len(call.args) - 1 and stop > i + 1:
                record = self._conditional_record_argument(output[stop - 2], part, call.args[i], op)
            parts.append((record, part.pc) if record else (part, None))
            stop -= 2 if record else 1
        parts.reverse()
        saved, lookup = output[stop - 2 : stop]
        receiver, callee = call.args[1], call.args[0]
        if (
            any(
                part.kind != "assign"
                or part.local
                or len(part.lhs) != 1
                or len(part.rhs) != 1
                or part.lhs[0].kind != "reg"
                or (part.lhs[0].text, part.lhs[0].reg) != (ref.text, ref.reg)
                or (part.pc, pc) in self.guidance.retain
                or (part.pc, pc) in self.retained_slots
                for part, ref in ((saved, receiver), (lookup, callee))
            )
            or not 0 <= saved.start == saved.pc == saved.last == lookup.start - 1
            or not lookup.pc == lookup.last == parts[0][0].start - 1
        ):
            return
        values: list[Expr] = []
        record_stores: list[tuple[int, int]] = []
        merged = False
        for i, ((part, store_pc), ref) in enumerate(zip(parts, call.args[2:width], strict=True)):
            after = parts[i + 1][0].start if i + 1 < len(parts) else stmt.start
            if (
                part.kind != "assign"
                or part.local
                or len(part.lhs) != 1
                or len(part.rhs) != 1
                or part.lhs[0].kind != "reg"
                or (part.lhs[0].text, part.lhs[0].reg) != (ref.text, ref.reg)
                or part.last + 1 != after
                or ref.text in self.local_names
                or self.observed(ref, pc)
                or (part.pc, pc) in self.guidance.retain
                or (part.pc, pc) in self.retained_slots
            ):
                return
            phi = ssa.phis.get(after, {}).get(ref.reg)
            if phi is not None:
                value = part.rhs[0]
                if (
                    value.kind != "bin"
                    or value.text not in ("and", "or")
                    or ssa.reads[pc].get(ref.reg) != phi.value
                    or ssa.uses.get(phi.value) != [pc]
                    or not ssa.private_join(phi, part.start, after)
                ):
                    return
                merged = True
            elif after in self.targets:
                return
            elif store_pc is not None:
                merged = True
                record_stores.append((store_pc, ref.reg))
            elif not self._single_use(part, ref.reg, ref):
                return
            values.append(_single_value(part))
        # Every intervening path must stay inside the argument window
        # until the call. The saved receiver must remain untouched.
        if not (merged or constructor) or not self._private_fill(saved.start, pc, receiver.reg):
            return
        fused = replace(call, args=(*call.args[:2], *values, *call.args[width:]))
        use = replace(stmt, rhs=(fused,), start=saved.start)
        if not self._saved_method(output, stop, use):
            return
        self.consumed.update(record_stores)
        stmt.start, stmt.rhs = use.start, use.rhs
        del output[stop - 2 :]
        base = use.rhs[0].args[0]
        if (
            output
            and stmt.start not in self.targets
            and output[-1].last + 1 == stmt.start
            and output[-1].kind == "assign"
            and len(output[-1].lhs) == 1
            and output[-1].lhs[0].reg == base.reg
            and self._fold(output[-1], stmt)
        ):
            stmt.start = output.pop().start

    def _guarded_method(self, output: list[Statement], stmt: Statement) -> None:
        guard = output[-1]
        args = stmt.rhs[0].args
        if (
            guard.kind != "assign"
            or len(guard.lhs) != 1
            or len(guard.rhs) != 1
            or guard.rhs[0].kind != "bin"
            or guard.rhs[0].text not in ("and", "or")
            or guard.start in self.targets
            or guard.last + 1 != stmt.start
        ):
            return
        dest = guard.lhs[0]
        position = next((i for i in range(2, len(args)) if args[i].reg == dest.reg), -1)
        if position < 2:
            return
        target = args[position]
        stop = len(output) - (position - 1)
        if (
            stop < 1
            or target.kind != "reg"
            or target.pc < 0
            or any(arg.pc != target.pc or arg.kind != "reg" for arg in args[:position])
            or target.text != dest.text
            or self.observed(target, target.pc)
            or target.text in self.local_names
            or (guard.pc, target.pc) in self.guidance.retain
        ):
            return
        # The compiler can also set up fixed arguments *between* the
        # receiver lookup and the short circuit. Keep every argument in
        # order and require its own unshared, successive definition.
        lookup = output[stop - 1]
        if lookup.kind != "assign" or not lookup.lhs:
            return
        # Only the outer call owns the slot sequence assembled here.
        # A later argument can itself contain another call.
        if len(lookup.lhs) == 2:
            function, receiver = lookup.lhs[1], lookup.lhs[0]
        elif stop > 1 and len(output[stop - 2].lhs) == 1:
            function, receiver = lookup.lhs[0], output[stop - 2].lhs[0]
        else:
            return
        if (args[0].reg, args[1].reg) != (function.reg, receiver.reg):
            return
        prefix: list[Expr] = []
        after = lookup.last + 1
        for part, ref in zip(output[stop:-1], args[2:position], strict=True):
            if (
                part.start != after
                or part.start in self.targets
                or part.kind != "assign"
                or len(part.lhs) != 1
                or len(part.rhs) != 1
                or part.lhs[0].reg != ref.reg
                or part.lhs[0].text != ref.text
                or ref.text in self.local_names
                or (part.pc, ref.pc) in self.guidance.retain
                or not self._single_use(part, ref.reg, ref)
            ):
                return
            prefix.append(_single_value(part))
            after = part.last + 1
        if after != guard.start:
            return
        # Only consume a local diamond. An outside edge into the merge, a
        # surviving use of the merged result or a capture needs explicit slots.
        cfg = self.ssa.cfg
        phi = self.ssa.phis.get(stmt.start, {}).get(target.reg)
        if (
            not phi
            or self.ssa.reads[target.pc].get(target.reg) != phi.value
            or self.ssa.uses.get(phi.value) != [target.pc]
            or not self.ssa.private_join(phi, guard.start, stmt.start)
        ):
            return
        if count := self._saved_method(output, stop, stmt):
            start = output[stop - count].start
            del output[stop - count :]
        else:
            if (
                lookup.kind != "assign"
                or len(lookup.lhs) != 2
                or cfg.code[lookup.pc].name != "SELF"
            ):
                return
            # Unfolded SELF statements were reversed for parallel assignment.
            saved = replace(lookup, lhs=lookup.lhs[::-1], rhs=lookup.rhs[::-1])
            if not self._method(saved, stmt):
                return
            start = lookup.start
            del output[stop - 1 :]
        call = stmt.rhs[0]
        stmt.start = start
        stmt.rhs = (
            replace(
                call, args=(call.args[0], *prefix, _single_value(guard), *call.args[position:])
            ),
        )
        if (
            output
            and start not in self.targets
            and output[-1].last + 1 == start
            and output[-1].kind == "assign"
            and len(output[-1].lhs) == 1
            and output[-1].lhs[0].reg == call.args[0].reg
            and self._fold(output[-1], stmt)
        ):
            stmt.start = output.pop().start

    def _tested_field(self, stmt: Statement) -> bool:
        """Recover a field whose falsy alternative left a zero-distance jump.

        The compiler can give 'x and nil or y' and 'x and false or y' the
        same instructions. Keep the test, and document the choice of nil.
        """
        if (
            self.jit
            or self.delayed_method
            or self.stack_version
            or len(self.output) < 2
            or stmt.kind != "store"
            or len(stmt.rhs) != 1
            or stmt.lhs[0].kind != "field"
        ):
            return False
        init, gate = self.output[-2:]
        if (
            gate.kind != "branch"
            or gate.body
            or gate.start != gate.pc
            or gate.pc in self.targets
            or gate.dest != gate.pc + 2
            or stmt.start != gate.dest
            or init.kind != "assign"
            or len(init.lhs) != 1
            or len(init.rhs) != 1
            or init.rhs[0].kind != "table"
            or init.rhs[0].args
        ):
            return False
        cfg = self.ssa.cfg
        op = cfg.code[gate.pc]
        jump = cfg.code[gate.pc + 1]
        if (
            op.name != "TEST"
            or op.version < "5.1"
            or (op.version in ("5.2", "5.3") and jump.a != 0)
            or gate.pc + 1 in self.targets
            or set(cfg.blocks[cfg.owner[stmt.start]].predecessors)
            != {cfg.owner[gate.pc], cfg.owner[gate.pc + 1]}
            or cfg.code[init.pc].name != "NEWTABLE"
            or not (cfg.code[init.pc].b or cfg.code[init.pc].c)
        ):
            return False
        # Only a simple register test and a named key can move here.
        # Preserve evaluation order and never skip an edge assignment.
        test = invert(gate.rhs[0])
        if test.kind != "reg":
            return False
        left = Expr("bin", "and", (test, Expr("literal", "nil")))
        old = stmt.rhs
        stmt.rhs = (Expr("bin", "or", (left, old[0].single())),)
        if not self._table(init, stmt):
            stmt.rhs = old
            return False
        self.falsy_tests.append(gate.pc)
        stmt.start = init.start
        del self.output[-2:]
        return True

    def _private_iterator_result(self, prev: Statement, loop: Statement, reg: int) -> bool:
        """A later capture can reuse a consumed generic-for control slot."""
        ssa = self.ssa
        code = ssa.cfg.code
        latch = loop.dest
        if (
            latch is None
            or not 0 <= prev.pc == prev.last == loop.pc - 1
            or not loop.pc < latch < len(code) - 1
            or reg < 0
            or self.stack_version
            or self.delayed_method
            or not self.visible
            or code[latch].name != "TFORCALL"
            or code[latch + 1].name != "TFORLOOP"
            or (call := code[prev.pc]).name != "CALL"
            or call.a != code[latch].a
            or call.c != len(loop.rhs) + 1
            or (self.visible[prev.pc] | self.visible[loop.pc] | self.visible[latch + 1])
            & (1 << reg)
            or (value := ssa.writes[prev.pc].get(reg)) is None
            or value in self.local_starts
        ):
            return False
        # 5.5 reuses the fourth incoming slot for the first loop
        # variable. Only the input to TFORPREP can belong to the
        # initializer, even when the body captures this variable.
        return ssa.uses.get(value) in ([loop.pc], [latch])

    def _iterator_self_capture(self, latch: int, reg: int) -> int | None:
        """A recursive closure at a loop exit captures its new value."""
        exit_pc = latch + 2
        ssa = self.ssa
        cfg = ssa.cfg
        if (
            not self.register_windows
            or (block := cfg.blocks.get(exit_pc)) is None
            or (self.visible and self.visible[latch + 1] & (1 << reg))
        ):
            return None
        for pc in range(exit_pc, block.stop):
            if reg in ssa.reads[pc] or reg in ssa.writes[pc]:
                op = cfg.code[pc]
                if op.name == "CLOSURE" and op.a == reg and reg in ssa.reads[pc]:
                    return pc
                break
        return None

    def _iterator_inputs(self, loop: Statement) -> bool:
        """Recover the generator, state, initial key and optional closing value."""
        cfg = self.ssa.cfg
        size = len(loop.rhs)
        if (
            self.stack_version
            or self.delayed_method
            or loop.dest is None
            or cfg.code[loop.pc].version == "5.0"
            or size != (4 if cfg.code[loop.pc].modern else 3)
            or loop.start in self.targets
        ):
            return False
        # A single multi-result initializer already has its own folding
        # rule. Here each expression must fill a distinct, consecutive
        # part of the same control tuple in evaluation order.
        end = loop.start
        remaining = size
        pieces: list[Statement] = []
        for part in reversed(self.output):
            count = len(part.lhs)
            if (
                part.kind != "assign"
                or part.local
                or len(part.rhs) != 1
                or not 0 < count <= remaining
                or count == size
                or part.last + 1 != end
                or part.start < 0
                or cfg.owner[part.start] != cfg.owner[loop.pc]
                or (part.pc, loop.pc) in self.guidance.retain
                or part.rhs[0].kind in ("wrapped", "function")
                or any(v.reg >= loop.rhs[0].reg for v in part.rhs[0].walk())
            ):
                return False
            remaining -= count
            for i, slot in enumerate(part.lhs, remaining):
                ref = loop.rhs[i]
                value = self.ssa.writes[part.pc].get(slot.reg)
                if value is None:
                    return False
                uses = self.ssa.uses.get(value, [])
                if (capture := self._iterator_self_capture(loop.dest, slot.reg)) in uses:
                    # The closure takes its own slot, not the previous generator.
                    uses = [pc for pc in uses if pc != capture]
                if part.rhs[0].kind == "table" and cfg.code[part.pc].name == "NEWTABLE":
                    # The constructor owns its private list and record
                    # stores. A publication or a capture is still a
                    # separate user, even if it falls inside the span.
                    uses = [
                        pc
                        for pc in uses
                        if not (
                            part.pc < pc <= part.last
                            and (pc, slot.reg) in self.consumed
                            and cfg.code[pc].name in ("SETTABLE", "SETI", "SETFIELD", "SETLIST")
                            and cfg.code[pc].a == slot.reg
                        )
                    ]
                # The iterator reads the first two values. The changing
                # control variable enters its phi at the preceding jump,
                # and 5.4+ reads the closing value at TFORPREP.
                if (
                    slot.kind != "reg"
                    or ref.kind != "reg"
                    or (slot.reg, slot.text) != (ref.reg, ref.text)
                    or slot.text in self.local_names
                    or self.observed(slot, loop.pc)
                    or uses not in ([loop.pc], [loop.dest])
                ):
                    return False
            pieces.append(part)
            end = part.start
            if not remaining:
                break
        if remaining:
            return False

        values: list[Expr] = []
        for part in reversed(pieces):
            op = cfg.code[part.pc]
            if op.name == "LOADNIL":
                values.extend(Expr("literal", "nil", pc=part.pc) for _ in part.lhs)
            elif len(part.lhs) == 1:
                arg = _single_value(part)
                if self.jit and arg.kind == "table":
                    arg = self.complete_table(part.pc, arg)
                values.append(arg)
            elif part is pieces[0] and part.rhs[0].kind in ("call", "method", "vararg"):
                # Only the last expression can fill multiple slots.
                values.append(replace(_single_value(part), expand=True))
            else:
                return False
        # No explicit nil is needed for the unfilled suffix. A preceding
        # single-result call retains parentheses to prevent expansion.
        while len(values) > 1 and values[-1].kind == "literal" and values[-1].text == "nil":
            values.pop()
        loop.rhs = tuple(values)
        loop.start = end
        del self.output[-len(pieces) :]
        return True

    def add(self, stmt: Statement) -> None:
        if stmt.kind == "forin" and self._iterator_inputs(stmt):
            self.output.append(stmt)
            return
        self._guarded_comparison_call(stmt)
        depth = 0
        # Wide returns and calls have many siblings but need not be deeply
        # nested. Leaving half their constants as locals exhausts the frame.
        width = sum(
            len(node.args) for e in stmt.rhs for node in e.walk() if node.kind in ("call", "method")
        )
        limit = max(100, width + len(stmt.rhs) + 1)
        while self.output and depth < limit:
            if stmt.start in self.targets:
                if self._tested_field(stmt):
                    depth += 1
                    continue
                break
            prev = self.output[-1]
            if (self.jit or self.ssa.cfg.code[prev.pc].version == "5.5") and (
                count := self._saved_method(self.output, len(self.output), stmt)
            ):
                del self.output[1 - count :]
                prev = self.output[-1]
            elif stmt.kind == "setlist" and prev.kind == "store" and self._mixed_list(stmt):
                depth += 1
                continue
            elif not self._fold(prev, stmt):
                break
            stmt.start = min(stmt.start, prev.start)
            self.output.pop()
            depth += 1
        self.output.append(stmt)
