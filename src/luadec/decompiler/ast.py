"""Small Lua syntax tree. Results expand only at explicitly open call sites."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace

from ..errors import ReconstructionError

# Members of a row parse left-to-right at the same precedence. Exponentiation
# and concatenation are right-associative and must retain their grouping.
_LEFT_GROUP = {
    op: group
    for group in ("or", "and", "== ~= < > <= >=", "|", "~", "&", "<< >> ~>>", "+ -", "* / // %")
    for op in group.split()
}


@dataclass(frozen=True, slots=True)
class Expr:
    kind: str
    text: str = ""
    args: tuple[Expr, ...] = ()
    reg: int = -1
    pc: int = -1
    expand: bool = False

    def walk(self) -> Iterator[Expr]:
        pending = [self]
        while pending:
            item = pending.pop()
            yield item
            pending.extend(reversed(item.args))

    def substitute(self, old: Expr, new: Expr) -> Expr:
        if self is old:
            return new
        if not self.args:
            return self
        # Visit children before their parents and rebuild only affected paths.
        # Match by identity: equal register references can denote different uses.
        changed = {id(old): new}
        for node in reversed(list(self.walk())):
            if node is old or not node.args:
                continue
            if any(id(arg) in changed for arg in node.args):
                args = tuple(changed.get(id(arg), arg) for arg in node.args)
                changed[id(node)] = replace(node, args=args)
        return changed.get(id(self), self)

    def single(self) -> Expr:
        return replace(self, expand=False) if self.expand else self

    def prefix(self) -> str:
        # Lua parses a chain of suffixes in a loop. Do the same for deeply
        # nested field accesses, indexes and calls.
        node = self
        suffixes = []
        while node.kind in ("field", "index", "call", "method"):
            if node.kind == "field":
                suffixes.append("." + node.text)
            elif node.kind == "index":
                suffixes.append("[" + node.args[1].lua() + "]")
            else:
                method = ":" + node.text if node.kind == "method" else ""
                suffixes.append(f"{method}({expr_list(node.args[1:])})")
            node = node.args[0]
        base = node.lua()
        if node.kind not in ("reg", "name"):
            base = "(" + base + ")"
        return base + "".join(reversed(suffixes))

    def lua(self, *, last: bool = False) -> str:
        args, op = self.args, self.text
        if self.kind == "bin" and op == "^":
            left = args[0].lua()
            # Exponentiation binds more tightly than unary minus, including
            # for a literal substituted after lifting a register operand.
            if left.startswith("-"):
                left = f"({left})"
            return f"({left} ^ {_unary_operand(args[1])})"
        if self.kind == "bin":
            # Avoid one pair of parentheses (and a parser stack frame) per
            # operation in e.g. a-b+c-d. Keep every right subtree grouped.
            first = args[0]
            rest = [(op, args[1])]
            group = _LEFT_GROUP.get(op)
            while first.kind == "bin" and group and _LEFT_GROUP.get(first.text) == group:
                rest.append((first.text, first.args[1]))
                first = first.args[0]
            left = first.lua()
            suffix = "".join(f" {operator} {rhs.lua()}" for operator, rhs in reversed(rest))
            return f"({left}{suffix})"
        if self.kind == "un":
            operand = _unary_operand(args[0])
            if op == "-" and operand.startswith("-"):
                operand = " " + operand  # Keep two minus signs distinct from a comment.
            return f"({op}{operand})"
        if self.kind == "concat":
            return "(" + " .. ".join(a.lua() for a in args) + ")"
        if self.kind in ("field", "index"):
            return self.prefix()
        if self.kind in ("call", "method", "vararg"):
            text = "..." if self.kind == "vararg" else self.prefix()
            return f"({text})" if last and not self.expand else text
        if self.kind == "wrapped":
            # The synthetic closure factory produces one function even as
            # the last argument or returned value. Keep its arity fixed.
            return f"({op})" if last else op
        if self.kind == "table":
            if op == "stack":
                # Before 5.0 a constructor has at most one list and one
                # record part, delimited with a semicolon.
                fields = []
                for j, arg in enumerate(args):
                    if j:
                        changed = (arg.kind == "pair") != (args[j - 1].kind == "pair")
                        fields.append("; " if changed else ", ")
                    fields.append(bare(arg, last=True))
                return "{" + "".join(fields) + "}"
            return "{" + expr_list(args) + "}"
        if self.kind == "pair":
            key = op if op else "[" + args[0].lua() + "]"
            return f"{key} = {args[-1].lua()}"
        return op


def _unary_operand(expr: Expr) -> str:
    # A power or unary expression groups to the right after either operator.
    if expr.kind == "un" or (expr.kind == "bin" and expr.text == "^"):
        return bare(expr)
    return expr.lua()


def bare(expr: Expr, *, last: bool = False) -> str:
    text = expr.lua(last=last)
    if expr.kind in ("bin", "un", "concat"):
        return text[1:-1]
    return text


def expr_list(values: tuple[Expr, ...], *, adjust: bool = True) -> str:
    return ", ".join(bare(v, last=adjust and i == len(values) - 1) for i, v in enumerate(values))


def invert(test: Expr) -> Expr:
    if test.kind == "un" and test.text == "not ":
        return test.args[0]
    if test.kind == "bin" and test.text in ("==", "~="):
        return replace(test, text="~=" if test.text == "==" else "==")
    # Negating < as >= would change NaN and metamethod behavior.
    return Expr("un", "not ", (test,))


def truth(test: Expr) -> Expr:
    if (test.kind == "un" and test.text == "not ") or (
        test.kind == "bin" and test.text in ("==", "~=", "<", ">", ">=", "<=")
    ):
        return test
    return Expr("un", "not ", (Expr("un", "not ", (test,)),))


@dataclass(slots=True)
class Statement:
    kind: str
    pc: int
    lhs: tuple[Expr, ...] = ()
    rhs: tuple[Expr, ...] = ()
    dest: int | None = None
    body: list[Statement] = field(default_factory=list)
    other: list[Statement] = field(default_factory=list)
    local: bool = False
    locals: set[str] = field(default_factory=set)
    # Inlining extends the covered PC range backward, without changing pc's definition.
    start: int = -1
    # The end can outlive the anchor, e.g. stores folded into NEWTABLE.
    last: int = -1
    # The closing line can contain its own folded expression (repeat ... until).
    latch: Statement | None = None

    def __post_init__(self) -> None:
        if self.start < 0:
            self.start = self.pc
        if self.last < 0:
            self.last = self.pc

    def walk(self) -> Iterator[Statement]:
        yield self
        for sub in self.body:
            yield from sub.walk()
        for sub in self.other:
            yield from sub.walk()

    def regs(self) -> set[int]:
        return {
            item.reg for expr in (*self.lhs, *self.rhs) for item in expr.walk() if item.reg >= 0
        }


def _line(s: Statement) -> str:
    lhs = ", ".join(v.lua() for v in s.lhs)
    if s.kind == "definition":
        return "function " + lhs + s.rhs[0].text[len("function") :]
    if s.kind == "function-value":
        return "local " + lhs + " = " + s.rhs[0].text
    if s.kind == "assign":
        prefix = "local " if s.local else ""
        if s.local and len(s.lhs) == len(s.rhs) == 1 and s.rhs[0].kind == "function":
            return "local function " + lhs + s.rhs[0].text[len("function") :]
        return prefix + lhs + " = " + expr_list(s.rhs, adjust=len(s.lhs) > len(s.rhs))
    if s.kind == "return":
        return "return" + (" " + expr_list(s.rhs) if s.rhs else "")
    if s.kind == "call":
        return s.rhs[0].lua()
    if s.kind == "break":
        return "break"
    if s.kind == "goto":
        return f"goto L{s.dest}"
    if s.kind == "label":
        return f"::L{s.dest}::"
    if s.kind == "close":
        return f"local {lhs} <close> = {s.rhs[0].lua()}"
    if s.kind == "raw":
        return s.rhs[0].text
    raise ReconstructionError(f"pc {s.pc + 1}: unresolved {s.kind}")


Record = Callable[[Statement, str, str], None]


def render(stmts: list[Statement], indent: int = 0, record: Record | None = None) -> list[str]:
    result: list[str] = []

    def emit(text: str, stmt: Statement, role: str, *, split: bool = False) -> None:
        if record:
            record(stmt, text, role)
        if split:
            result.extend(pad + row for row in text.split("\n"))
        else:
            result.append(pad + text)

    pad = "  " * indent
    if indent > 150:
        raise ReconstructionError("nested Lua statements exceed the emission limit")
    for index, s in enumerate(stmts):
        if s.kind == "if":
            prefix = "if"
            while True:
                emit(f"{prefix} {bare(s.rhs[0])} then", s, "if")
                result.extend(render(s.body, indent + 1, record))
                if len(s.other) == 1 and s.other[0].kind == "if":
                    prefix, s = "elseif", s.other[0]
                    continue
                if s.other:
                    emit("else", s, "delimiter")
                    result.extend(render(s.other, indent + 1, record))
                emit("end", s, "delimiter")
                break
        elif s.kind in ("for", "forin", "while", "repeat", "do"):
            if s.kind in ("for", "forin"):
                lhs = ", ".join(v.lua() for v in s.lhs)
                sep = " = " if s.kind == "for" else " in "
                opener = f"for {lhs}{sep}{expr_list(s.rhs)} do"
            elif s.kind == "while":
                opener = f"while {bare(s.rhs[0])} do"
            else:
                opener = s.kind
            emit(opener, s, s.kind)
            result.extend(render(s.body, indent + 1, record))
            if s.kind == "repeat":
                emit("until " + bare(s.rhs[0]), s, "until")
            else:
                emit("end", s, "end")
        else:
            text = _line(s)
            # A leading parenthesis can continue the preceding statement in Lua.
            if (s.kind in ("assign", "call") and text.startswith("(")) or (
                s.kind in ("return", "break") and index + 1 < len(stmts)
            ):
                text = "do " + text + " end"
            emit(text, s, s.kind, split=True)
    return result
