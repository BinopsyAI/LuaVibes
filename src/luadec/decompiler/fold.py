"""Local expression reconstruction constrained by SSA uses and evaluation order."""

from __future__ import annotations

from dataclasses import replace

from ..analysis import SSA
from ..chunk.prototype import Prototype
from ..literals import global_identifier, identifier, literal
from ..patterns.policy import Guidance
from .ast import Expr, Statement, invert
from .jit_tables import empty_arguments, place_constants, positional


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


def _key(expr: Expr) -> str | None:
    """Comparable string or integer key. Computed keys and numeric aliases may overlap."""
    if expr.text:
        return f'"{expr.text}"'
    key = expr.args[0] if expr.kind == "pair" else expr.args[1]
    if key.kind == "literal" and (key.text.startswith('"') or key.text.isdecimal()):
        return key.text
    return None


class Folder:
    def __init__(
        self,
        ssa: SSA,
        captured: set[str],
        local_names: set[str],
        targets: set[int],
        *,
        guidance: Guidance,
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
        self.stack_version = stack_version
        self.jit = jit
        self.empty_arguments = empty_arguments(jit, ssa) if jit else set()
        self.jit_starts = {v: pc for (pc, _), v in ssa.entries.items()} if jit else {}
        self.reserved_keys = (
            {
                pc: {literal(k, "5.1"): k for k, v in fields if isinstance(k, bytes) and v is None}
                for pc, fields in jit.templates.items()
            }
            if jit
            else {}
        )
        self.ssa = ssa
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
        self.delayed_tables: dict[int, tuple[int, ...]] = {}
        self.list_sizes: dict[int, int] = {}
        self.falsy_tests: list[int] = []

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

    def _fold(self, prev: Statement, s: Statement) -> bool:
        if prev.kind == "self" and s.rhs:
            return self._method(prev, s)
        if prev.kind != "assign" or len(prev.rhs) != 1 or not prev.lhs:
            return False
        if len(prev.lhs) > 1:
            if (
                self.ssa.cfg.code[prev.pc].name == "LOADNIL"
                and not self.stack_version
                and self._nil_arguments(prev, s)
            ):
                return True
            # A generic for consumes exactly three or four iterator results.
            if (
                s.kind == "forin"
                and len(prev.lhs) == len(s.rhs)
                and all(
                    a.kind == b.kind == "reg" and a.reg == b.reg and a.text not in self.captured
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
        if value.kind == "function" and s.kind == "store" and s.lhs[0].kind == "name":
            # A global store ends the folding window. Only earlier
            # assignments still present here can reserve a local slot.
            # Count the finished prefix once, excluding this closure.
            while self.global_prefix < len(self.output) - 1:
                item = self.output[self.global_prefix]
                if item.kind == "assign":
                    self.earlier_locals.update(v.text for v in item.lhs if v.kind == "reg")
                self.global_prefix += 1
        if (
            edge in self.guidance.declarations
            and value.kind == "function"
            and s.kind == "store"
            and s.lhs[0].kind == "name"
            and s.rhs == (target,)
        ):
            # A global function declaration assigns once, after creation.
            # The slot is neither captured as a local nor subsequently read.
            s.kind = "definition"
            s.rhs = prev.rhs
            self.guidance.record(target.pc, "function-declaration")
            return True
        if edge in self.guidance.retain:
            self.guidance.record(self.guidance.retain[edge], "retain-binding")
            return False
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
            # Folding a constant across a test or into a constant-only
            # operation lets the next compiler delete that entire operation.
            # Keep the original register in these cases, especially for
            # floating-point and version-dependent arithmetic.
            if s.kind == "branch" and s.rhs[0] is target:
                return False
            for expr in exprs:
                for part in expr.walk():
                    if part.kind == "un" and part.args[0] is target:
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
        # A paired compiler example can establish eager evaluation of a
        # global lookup. Never generalize this to a local or upvalue read,
        # which can be deferred across a call in the right operand.
        eager_global = False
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
                        if (
                            part.kind in ("bin", "index")
                            and value.kind == "name"
                            and part.args[1].kind in ("name", "call")
                            and edge in self.guidance.ordered
                        ):
                            eager_global = True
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
                exprs = s.rhs if direct_closure else (*address, *s.rhs)
            elif (
                s.kind == "store"
                and s.lhs[0].kind == "name"
                and s.rhs == (target,)
                and target.text not in self.captured
                and target.text not in self.earlier_locals
                and self.ssa.cfg.code[s.pc].name == "SETGLOBAL"
                and self.ssa.cfg.code[s.pc].version == "5.1"
                and not self.jit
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
            elif self.stack_version and s.kind == "store" and s.lhs[0].kind == "name":
                exprs = s.rhs
            if not _before(Expr("list", args=exprs), target, self.captured, self.delayed_method):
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
                    and not self.jit
                    and not self.delayed_method
                    and s.lhs[0].kind == "field"
                    and s.lhs[0].args[0] is target
                )
                if mutable and not (direct_method or global_prefix):
                    return False
            s.lhs = tuple(e.substitute(target, value) for e in s.lhs)
        if self.jit and value.kind == "table":
            value = self.complete_table(prev.pc, value)
        s.rhs = tuple(e.substitute(target, value) for e in s.rhs)
        if literal_operation:
            self.guidance.record(target.pc, "literal-operation")
        if eager_global:
            self.guidance.record(target.pc, "inline-global")
        return True

    def _nil_arguments(self, prev: Statement, s: Statement) -> bool:
        """A single LOADNIL can supply many fixed slots of one argument list."""
        if any(x.text in self.captured or x.text in self.local_names for x in prev.lhs):
            return False
        first, width = prev.lhs[0].reg, len(prev.lhs)
        for expr in s.rhs:
            for call in expr.walk():
                if call.kind not in ("call", "method"):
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
                if not self.delayed_method and not _before(
                    Expr("list", args=s.rhs), call, self.captured, self.delayed_method
                ):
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
                converted = Expr(
                    "method", name, (field.args[0], *call.args[2:]), expand=call.expand
                )
                s.rhs = tuple(e.substitute(call, converted) for e in s.rhs)
                return True
        return False

    def complete_table(self, pc: int, table: Expr) -> Expr:
        if self.jit and (hint := self.jit.jit_tables.get(pc)):
            # Unmerged TDUP reservations affect the hash capacity even
            # though looking up a reserved name returns nil. Retain them
            # after the other fields but before an open list expression.
            if pending := self.reserved_keys.get(pc):
                nil = Expr("literal", "nil")
                fields = []
                for text, key in pending.items():
                    if name := identifier(key):
                        fields.append(Expr("pair", name, (nil,)))
                    else:
                        fields.append(Expr("pair", args=(Expr("literal", text), nil)))
                end = len(table.args) - int(bool(table.args and table.args[-1].expand))
                table = replace(table, args=(*table.args[:end], *fields, *table.args[end:]))
            if not (table.args and table.args[-1].expand):
                table = place_constants(self.jit, pc, table)
                if hint.capacity:
                    # The serialized TDUP array includes slot zero. Retain
                    # leading holes and the original array storage when a
                    # sparse table can have several valid length boundaries.
                    if pc in self.jit.templates:
                        return positional(table, offset=hint.capacity - 1) or table
                    return positional(table, capacity=hint.capacity) or table
        return table

    def _table(self, prev: Statement, s: Statement) -> bool:
        if s.kind not in ("store", "setlist", "setmap"):
            return False
        reg = prev.lhs[0].reg
        if self.observed(prev.lhs[0], s.pc):
            return False
        base = s.lhs[0]
        table = prev.rhs[0]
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
        keys = self.table_keys[prev.pc]
        # Both a list flush and an unknown key stop subsequent field folding.
        key = None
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
            if len(s.rhs) == 1 and s.rhs[0].kind == "literal" and s.rhs[0].text == "nil":
                return False
            if base.kind not in ("field", "index") or base.args[0].reg != reg:
                return False
            key = _key(base)
            if self.jit:
                # Do not absorb writes after a local enters scope. Even
                # stripped dumps distinguish reserved hash keys from later
                # writes. Literal array entries would already be in TDUP.
                owner = self.ssa.reads[s.pc].get(reg)
                if owner is None or self.jit_starts.get(owner, s.pc + 1) <= s.pc:
                    return False
                if key is not None and key.startswith('"'):
                    if key not in self.reserved_keys.get(prev.pc, {}) and (
                        prev.pc not in self.empty_arguments or s.rhs[0].kind == "literal"
                    ):
                        return False
                elif key is not None and s.rhs[0].kind == "literal":
                    return False
                elif prev.pc not in self.jit.templates and (
                    (hint := self.jit.jit_tables.get(prev.pc)) and not hint.capacity
                ):
                    return False
            if keys and (key is None or None in keys or key in keys):
                return False
            fields = (Expr("pair", base.text, (*base.args[1:], *s.rhs), pc=s.pc),)
        else:
            if base.reg != reg:
                return False
            if self.jit and s.dest is not None:
                table = place_constants(self.jit, prev.pc, table, s.dest)
                positioned = positional(table, offset=s.dest)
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
        self.consumed.add((s.pc, reg))
        s.kind, s.lhs, s.rhs, s.dest = (
            "assign",
            prev.lhs,
            (replace(table, args=table.args + fields),),
            None,
        )
        s.pc = prev.pc
        return True

    def _mixed_list(self, flush: Statement) -> bool:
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
        start = len(self.output)
        while start:
            start -= 1
            part = self.output[start]
            if len(part.lhs) != 1 or len(part.rhs) != 1:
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
        for stmt in self.output[start + 1 :]:
            left, value = stmt.lhs[0], stmt.rhs[0]
            if any(e.reg == reg for e in value.walk()):
                return False
            if stmt.kind == "store":
                # A named field cannot alias an implicit integer list index.
                key = _key(left) if left.kind in ("field", "index") else None
                if (
                    not key
                    or not key.startswith('"')
                    or left.args[0].reg != reg
                    or self.ssa.reads[stmt.pc].get(reg) != owner
                ):
                    return False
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
        # Commit only after every field has been checked. Mark a list flush
        # so subsequent indexed assignments stay separate from the literal.
        self.consumed.update(used)
        self.table_keys[part.pc] = {None}
        self.list_sizes[part.pc] = (flush.dest or 0) + len(flush.rhs)
        flush.kind, flush.pc, flush.start, flush.dest = "assign", part.pc, part.start, None
        flush.lhs = part.lhs
        flush.rhs = (replace(table, args=(*table.args, *fields, *rest)),)
        del self.output[start:]
        return True

    def delayed_constructors(self) -> None:
        """Join an unobserved empty allocation and its first list flush.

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
                and not stmt.rhs[0].args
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
                or any(at < stmt.pc for at in self.ssa.uses[value])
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
            stmt.kind, stmt.dest = "assign", None
            stmt.lhs, stmt.rhs = init.lhs, (replace(init.rhs[0], args=stmt.rhs),)
            self.delayed_tables[init.pc] = tuple(range(init.pc, init.last + 1))
            init.kind, init.lhs, init.rhs = "nop", (), ()

    def _ordered_fields(self, init: Statement, pending: list[Statement], flush: Statement) -> bool:
        """Recover consecutive producers in the same order as their list slots."""
        if not pending or len(pending) > len(flush.rhs) or flush.start in self.targets:
            return False
        entries = []
        next_pc = init.last + 1
        for index, item in enumerate(pending):
            ref = flush.rhs[index]
            if (
                item.kind != "assign"
                or len(item.lhs) != 1
                or len(item.rhs) != 1
                or item.start != next_pc
                or item.start in self.targets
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
        entries.extend(flush.rhs[len(pending) :])
        init.rhs = (replace(init.rhs[0], args=tuple(entries)),)
        init.last = flush.last
        for item in [*pending, flush]:
            item.kind, item.dest, item.lhs, item.rhs = "nop", None, (), ()
        return True

    def _private_fill(self, start: int, stop: int, reg: int) -> bool:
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

    def guarded_calls(self, items: list[Statement]) -> None:
        """Retry calls after their short-circuit arguments have been structured."""
        if self.stack_version or self.delayed_method:
            return
        output: list[Statement] = []
        for stmt in items:
            if stmt.body:
                self.guarded_calls(stmt.body)
            if stmt.other:
                self.guarded_calls(stmt.other)
            if (
                len(output) >= (3 if self.jit else 2)
                and stmt.kind in ("return", "call", "assign")
                and len(stmt.rhs) == 1
                and stmt.rhs[0].kind == "call"
                and len(stmt.rhs[0].args) >= 3
            ):
                self._guarded_method(output, stmt)
            if (
                stmt.kind in ("return", "call", "assign", "forin")
                and len(stmt.rhs) == 1
                and stmt.rhs[0].kind == "call"
                and len(stmt.rhs[0].args) > 1
            ):
                self._guarded_arguments(output, stmt)
            output.append(stmt)
        items[:] = output

    def _guarded_arguments(self, output: list[Statement], stmt: Statement) -> None:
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
        if width < 2 or width > len(output):
            return
        parts = output[-width:]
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
            if value.kind == "bin" and value.text in ("and", "or"):
                # No external control path enters this merge. Its value
                # must feed this argument and no later read or phi input.
                phi = self.ssa.phis.get(after, {}).get(arg.reg)
                if (
                    not phi
                    or self.ssa.reads[pc].get(arg.reg) != phi.value
                    or self.ssa.uses.get(phi.value) != [pc]
                    or not all(part.start < cfg.blocks[src].stop <= after for src in phi.incoming)
                ):
                    return
                merged = True
            elif after in self.targets or not self._single_use(part, arg.reg, arg):
                return
            values.append(_single_value(part))
        if not merged:
            return
        stmt.start = parts[0].start
        stmt.rhs = (replace(call, args=(*values, *call.args[width:])),)
        del output[-width:]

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
            or not all(guard.start < cfg.blocks[pred].stop <= stmt.start for pred in phi.incoming)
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

    def add(self, stmt: Statement) -> None:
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
