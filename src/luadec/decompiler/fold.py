"""Local expression reconstruction constrained by SSA uses and evaluation order."""

from __future__ import annotations

from dataclasses import replace

from ..analysis import SSA
from ..patterns.policy import Guidance
from .ast import Expr, Statement


def _before(expr: Expr, target: Expr, volatile: set[str]) -> bool:
    """True if no earlier sibling of target can call Lua or observe a mutable value."""
    for part in expr.args:
        if any(node is target for node in part.walk()):
            return _before(part, target, volatile)
        if part.kind == "pair" and all(
            x.kind == "literal" or (x.kind == "reg" and x.text not in volatile) for x in part.args
        ):
            continue
        if part.kind != "literal" and not (part.kind == "reg" and part.text not in volatile):
            return False
    return True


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
    ):
        self.guidance = guidance
        self.stack_version = stack_version
        self.ssa = ssa
        self.captured = captured
        self.local_names = local_names
        self.targets = targets
        self.output: list[Statement] = []
        self.consumed: set[tuple[int, int]] = set()
        self.table_keys: dict[int, set[str | None]] = {}
        self.list_sizes: dict[int, int] = {}

    def _single_use(self, prev: Statement, reg: int, target: Expr) -> bool:
        value = self.ssa.writes[prev.pc].get(reg)
        # A capture is a binding, not a replaceable expression in the child.
        # Its displayed name can differ from the slot name after spilling.
        if target.kind != "reg" or value is None or target.text in self.captured or target.pc < 0:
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
                exprs = (*s.lhs[0].args, *s.rhs)
            elif self.stack_version and s.kind == "store" and s.lhs[0].kind == "name":
                exprs = s.rhs
            if not _before(Expr("list", args=exprs), target, self.captured):
                return False
        if len(prev.lhs) == 1 and value.expand:
            value = value.single()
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
                if mutable and not direct_method:
                    return False
            s.lhs = tuple(e.substitute(target, value) for e in s.lhs)
        s.rhs = tuple(e.substitute(target, value) for e in s.rhs)
        if literal_operation:
            self.guidance.record(target.pc, "literal-operation")
        if eager_global:
            self.guidance.record(target.pc, "inline-global")
        return True

    def _method(self, prev: Statement, s: Statement) -> bool:
        for expr in s.rhs:
            for call in expr.walk():
                if call.kind != "call" or len(call.args) < 2:
                    continue
                method, receiver = call.args[:2]
                if (method.reg, receiver.reg) != tuple(a.reg for a in prev.lhs):
                    continue
                if any(a.text in self.captured for a in prev.lhs):
                    return False
                if not all(self._single_use(prev, arg.reg, arg) for arg in (method, receiver)):
                    return False
                field = prev.rhs[0]
                if field.kind != "field":
                    return False
                converted = Expr(
                    "method", field.text, (field.args[0], *call.args[2:]), expand=call.expand
                )
                s.rhs = tuple(e.substitute(call, converted) for e in s.rhs)
                return True
        return False

    def _table(self, prev: Statement, s: Statement) -> bool:
        if s.kind not in ("store", "setlist", "setmap"):
            return False
        reg = prev.lhs[0].reg
        if prev.lhs[0].text in self.captured:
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
            self.table_keys[prev.pc] = {
                _key(item) if item.kind == "pair" else None for item in table.args
            }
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
            if keys and (key is None or None in keys or key in keys):
                return False
            fields = (Expr("pair", base.text, (*base.args[1:], *s.rhs), pc=s.pc),)
        else:
            if base.reg != reg or self.list_sizes[prev.pc] != s.dest:
                return False
            fields = s.rhs
        if any(e.reg == reg for field in fields for e in field.walk()):
            return False
        # A final open field can never be moved away from the end of a constructor.
        if table.args and table.args[-1].expand:
            return False
        if s.kind == "setlist":
            self.list_sizes[prev.pc] += len(fields)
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

    def add(self, stmt: Statement) -> None:
        depth = 0
        # Wide returns and calls have many siblings but need not be deeply
        # nested. Leaving half their constants as locals exhausts the frame.
        width = max((len(e.args) for e in stmt.rhs if e.kind in ("call", "method")), default=0)
        limit = max(100, width + 1, len(stmt.rhs) + 1)
        while self.output and stmt.start not in self.targets and depth < limit:
            prev = self.output[-1]
            if not self._fold(prev, stmt):
                break
            stmt.start = prev.start
            self.output.pop()
            depth += 1
        self.output.append(stmt)
