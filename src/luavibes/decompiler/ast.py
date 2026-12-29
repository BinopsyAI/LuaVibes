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
    # A wrapped argument can absorb a complete short-circuit diamond.
    # Origin metadata does not affect expression equality or rendering.
    span: tuple[int, int] | None = field(default=None, compare=False, repr=False)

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
            # Logical chains select the same operand in the same order
            # with either grouping. Avoid a right-nested parenthesis ladder.
            suffix = "".join(
                f" {operator} "
                + (
                    bare(rhs)
                    if operator in ("and", "or") and rhs.kind == "bin" and rhs.text == operator
                    else rhs.lua()
                )
                for operator, rhs in reversed(rest)
            )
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
    # A short circuit returns an operand. It can replace a materialized
    # boolean only when every possible result is already a boolean.
    todo = [test]
    while todo:
        part = todo.pop()
        if part.kind == "bin" and part.text in ("and", "or"):
            todo.extend(part.args)
        elif not (
            (part.kind == "un" and part.text == "not ")
            or (part.kind == "bin" and part.text in ("==", "~=", "<", ">", ">=", "<="))
            or (part.kind == "literal" and part.text in ("true", "false"))
        ):
            return Expr("un", "not ", (Expr("un", "not ", (test,)),))
    return test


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
    readonly: frozenset[int] = frozenset()
    close_index: int = 0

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
    if s.readonly or s.kind == "close":
        names = [v.lua() for v in s.lhs]
        for index in s.readonly:
            names[index] += " <const>"
        if s.kind == "close":
            names[s.close_index] += " <close>"
        lhs = ", ".join(names)
    else:
        lhs = ", ".join(v.lua() for v in s.lhs)
    if s.kind == "definition":
        return "function " + lhs + s.rhs[0].text[len("function") :]
    if s.kind == "function-value":
        return "local " + lhs + " = " + s.rhs[0].text
    if s.kind == "assign":
        prefix = "local " if s.local else ""
        if (
            not s.readonly
            and s.local
            and len(s.lhs) == len(s.rhs) == 1
            and s.rhs[0].kind == "function"
        ):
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
        return f"local {lhs} = " + expr_list(s.rhs, adjust=len(s.lhs) > len(s.rhs))
    if s.kind == "raw":
        return s.rhs[0].text
    if s.kind == "empty":
        return "-- Empty branch"
    raise ReconstructionError(f"pc {s.pc + 1}: unresolved {s.kind}")


Record = Callable[[Statement, str, str], None]


def continues_expression(text: str) -> bool:
    """Detect work on a closing line, such as a field read or another argument."""
    return text.removeprefix("end").lstrip(" \t)]},;") not in ("", "end", "do", "then")


def _fields(stmt: Statement, text: str) -> tuple[str, tuple[Expr, ...], str, str, Expr] | None:
    """Locate an entire constructor, argument list or long concatenation."""
    if "\n" not in text and (len(text) <= 112 or not any(t in text for t in ("{", "(", " .. "))):
        return None
    for root in (*stmt.lhs, *stmt.rhs):
        for expr in root.walk():
            if expr.kind == "concat" and len(expr.args) >= 3 and len(text) > 140:
                body = " .. ".join(a.lua() for a in expr.args)
                if len(body) < 120:
                    continue
                before, found, after = text.partition(body)
                if found and body not in after and "\n" not in before and "\n" not in after:
                    if not (before.endswith("(") and after.startswith(")")):
                        before, after = before + "(", ")" + after
                    return before, expr.args, after, "operand", expr
                continue
            if expr.kind == "table" and expr.text != "stack":
                args, left, right, kind = expr.args, "{", "}", "field"
            elif expr.kind in ("call", "method") and (
                text.count("function(") > 1
                or len(text) > 140
                or (
                    "\n" in text
                    and any(
                        node.kind in ("function", "wrapped")
                        for arg in expr.args[1:-1]
                        for node in arg.walk()
                    )
                )
            ):
                args, left, right, kind = expr.args[1:], "(", ")", "argument"
            else:
                continue
            if len(args) < 2:
                continue
            body = expr_list(args)
            if "\n" not in body and len(body) < (120 if kind == "argument" else 92):
                continue
            needle = left + body + right
            before, found, after = text.partition(needle)
            if found and needle not in after and "\n" not in before and "\n" not in after:
                return before + left, args, right + after, kind, expr
    return None


def _part_origin(group: list[Expr], fallback: int, role: str) -> Statement:
    parts = [node for arg in group for node in arg.walk()]
    pcs = [part.pc for part in parts if part.pc >= 0]
    pcs.extend(pc for part in parts if part.span for pc in part.span)
    first = min(pcs, default=fallback)
    last_pc = max(pcs, default=first)
    if len(group) == 1 and group[0].kind in ("call", "method") and group[0].pc >= 0:
        pc = group[0].pc
    else:
        pc = next((node.pc for node in parts if node.kind in ("function", "wrapped")), first)
    return Statement(role, pc, rhs=tuple(group), start=first, last=last_pc)


def _logical_lines(stmt: Statement, text: str, role: str) -> Iterator[tuple[str, Statement, str]]:
    """Wrap like operators in order, without splitting strings or nested groups."""
    if len(text) <= 144 or "\n" in text or len(stmt.rhs) != 1:
        return
    expr = stmt.rhs[0]
    if expr.kind == "pair":
        expr = expr.args[-1]
    while expr.kind == "un" and expr.text == "not ":
        expr = expr.args[0]
    if expr.kind != "bin" or expr.text not in ("and", "or"):
        return
    terms = []
    pending = [expr]
    while pending:
        term = pending.pop()
        if term.kind == "bin" and term.text == expr.text:
            pending.extend(reversed(term.args))
        else:
            terms.append(term)
    values = [term.lua() for term in terms]
    body = (" " + expr.text + " ").join(values)
    first, visible, last = text.partition(body)
    if not visible or body in last or len(body) < 112:
        return
    # Retain the full statement span on the first line. Continuations
    # identify the instructions that produced each operand.
    yield first + values[0], stmt, role
    parent = stmt.latch if role == "until" and stmt.latch else stmt
    for i in range(1, len(terms)):
        line = expr.text + " " + values[i] + (last if i + 1 == len(terms) else "")
        yield line, _part_origin([terms[i]], parent.pc, "operand"), "operand"


def _field_lines(
    args: tuple[Expr, ...], fallback: int, role: str
) -> Iterator[tuple[str, Statement]]:
    """Group short scalar runs and give each callback its own parent origin."""
    group: list[Expr] = []
    line = ""
    for index, item in enumerate(args):
        last = index == len(args) - 1
        if role == "operand":
            # Render exactly the same grouping as Expr.lua for CONCAT.
            # Parentheses on a nested operand can change metamethod order.
            chunk = item.lua() + ("" if last else " ..")
        else:
            chunk = bare(item, last=last) + ("" if last else ",")
        group.append(item)
        line = (line + " " if line else "") + chunk
        if (
            not last
            and len(line) < 75
            and len(group) < 10
            and item.kind in ("literal", "reg", "name")
            and args[index + 1].kind in ("literal", "reg", "name")
            and len(line) + len(args[index + 1].text) < 95
        ):
            continue
        yield line, _part_origin(group, fallback, role)
        group, line = [], ""


def render(stmts: list[Statement], indent: int = 0, record: Record | None = None) -> list[str]:
    result: list[str] = []

    def write(text: str, stmt: Statement, role: str, padding: str) -> None:
        if record:
            record(stmt, text, role)
        # A condition or loop header may itself contain a multiline closure.
        result.extend(padding + row for row in text.split("\n"))

    pad = "  " * indent

    def emit(text: str, stmt: Statement, role: str, padding: str = pad) -> None:
        layout = _fields(stmt, text) if len(padding) < 300 else None
        if layout is None:
            lines = _logical_lines(stmt, text, role)
            first = next(lines, None)
            if first is None:
                write(text, stmt, role, padding)
            else:
                write(*first, padding)
                for rest in lines:
                    write(*rest, padding + "  ")
            return
        opener, args, closer, kind, expression = layout
        # Fields of a nested TDUP belong to the inner allocation.
        fallback = (
            expression.pc if kind in ("field", "operand") and expression.pc >= 0 else stmt.start
        )
        opening = stmt
        if (
            kind == "field"
            and role in ("argument", "field", "operand")
            and expression.pc >= 0
            and stmt.start <= expression.pc <= stmt.last
            and any(
                part.kind in ("function", "wrapped") and part.pc == stmt.pc
                for part in expression.walk()
            )
        ):
            # An inline callback normally anchors its enclosing expression.
            # Once it has a separate field row, the opening brace can point
            # to the allocation without losing the constructor's full span.
            opening = replace(stmt, pc=expression.pc)
        write(opener, opening, role, padding)
        for line, field_stmt in _field_lines(args, fallback, kind):
            emit(line, field_stmt, kind, padding + "  ")
        if continues_expression(closer):
            origin = stmt.latch if role == "until" and stmt.latch else stmt
            start = expression.pc if origin.start <= expression.pc <= origin.last else origin.start
            if expression.kind == "table":
                # The fields above already account for the constructor.
                # A LuaJIT template can occupy just the TDUP instruction.
                stop = expression.span[1] if expression.span else expression.pc
                if origin.start <= expression.pc <= stop < origin.last:
                    start = stop + 1
            # An argument opener can point at an embedded callback. A
            # later lookup or call belongs to the suffix on this line.
            pc = origin.pc if origin.pc >= start else origin.last
            write(closer, replace(origin, pc=pc, start=start), "continuation", padding)
        else:
            write(closer, stmt, "delimiter", padding)

    if indent > 150:
        raise ReconstructionError("nested Lua statements exceed the emission limit")
    for index, s in enumerate(stmts):
        if s.kind == "if":
            if (
                s.rhs[0].kind == "literal"
                and s.rhs[0].text == "false"
                and not s.other
                and len(s.body) == 2
                and s.body[0].kind == "raw"
                and s.body[0].rhs[0].text.startswith("-- Unreachable code")
                and s.body[1].kind == "assign"
                and len(s.body[1].rhs) == 1
                and s.body[1].rhs[0].kind == "literal"
                and s.body[1].rhs[0].text in ("true", "false")
            ):
                # Keep the compiler's dead boolean visible next to its
                # original jump without suggesting it is a live branch.
                note, value = s.body
                write(_line(note), note, "raw", pad)
                write(
                    f"if false then {_line(value)} end",
                    replace(value, start=s.start),
                    "assign",
                    pad,
                )
                continue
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
            emit(text, s, s.kind)
    return result
