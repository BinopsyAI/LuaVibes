"""Apply pre-5.0 source grammar to the shared structured statement tree."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from ..decompiler.ast import Expr, Statement
from ..errors import ReconstructionError
from ..literals import identifier


def early_string(value: bytes) -> str:
    """The 2.x/3.0 lexer has no decimal byte escapes."""
    if b"\0" in value:
        raise ReconstructionError("a null byte is not expressible in this early string format")
    try:
        text = value.decode("utf-8")
    except UnicodeError as exc:
        raise ReconstructionError("early byte string has no lossless UTF-8 source form") from exc
    return (
        '"'
        + text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
        + '"'
    )


def _expression(expr: Expr) -> Expr:
    changes: dict[int, Expr] = {}
    for node in reversed(list(expr.walk())):
        args = tuple(changes.get(id(part), part) for part in node.args)
        if node.kind == "literal" and node.text in ("true", "false"):
            changes[id(node)] = replace(node, text="1" if node.text == "true" else "nil")
        elif node.kind == "table":
            changes[id(node)] = replace(node, text="stack", args=args)
        elif (
            node.kind == "index"
            and args[1].kind == "literal"
            and args[1].text.startswith('"')
            and (key := identifier(args[1].text[1:-1].encode()))
        ):
            changes[id(node)] = replace(node, kind="field", text=key, args=(args[0],))
        elif (
            node.kind == "pair"
            and len(args) == 2
            and args[0].kind == "literal"
            and args[0].text.startswith('"')
            and (name := identifier(args[0].text[1:-1].encode()))
        ):
            changes[id(node)] = replace(node, text=name, args=args[1:])
        elif any(id(part) in changes for part in node.args):
            changes[id(node)] = replace(node, args=args)
    return changes.get(id(expr), expr)


def _early_loops(items: list[Statement], allocate: Callable[[str], str]) -> None:
    """Lua before 4.0 has no break statement. Keep every guard side effect."""

    def visit(body: list[Statement], owner: Statement | None, flag: list[Expr]) -> bool:
        output = []
        stopped = False
        for stmt in body:
            breaks = False
            if stmt.kind in ("while", "repeat"):
                inner: list[Expr] = []
                if visit(stmt.body, stmt, inner):
                    active = inner[0]
                    output.append(
                        Statement("assign", stmt.pc, (active,), (Expr("literal", "1"),), local=True)
                    )
                    guard = stmt.rhs[0]
                    if stmt.kind == "while":
                        stmt.rhs = (
                            active
                            if guard == Expr("literal", "true")
                            else Expr("bin", "and", (active, guard)),
                        )
                    else:
                        stmt.rhs = (Expr("bin", "or", (Expr("un", "not ", (active,)), guard)),)
            elif stmt.kind == "break":
                if owner is None:
                    raise ReconstructionError("historical break outside a loop")
                if not flag:
                    flag.append(Expr("name", allocate("loop_active")))
                stmt = Statement("assign", stmt.pc, (flag[0],), (Expr("literal", "nil"),))
                breaks = True
            else:
                yes = visit(stmt.body, owner, flag) if stmt.body else False
                no = visit(stmt.other, owner, flag) if stmt.other else False
                breaks = yes or no
            if stopped:
                stmt = Statement("if", stmt.pc, rhs=(flag[0],), body=[stmt])
            output.append(stmt)
            stopped |= breaks
        body[:] = output
        return stopped

    visit(items, None, [])


def prepare(items: list[Statement], version: str, allocate: Callable[[str], str]) -> None:
    if version < "4":
        _early_loops(items, allocate)
    for item in items:
        for s in item.walk():
            s.lhs = tuple(_expression(x) for x in s.lhs)
            s.rhs = tuple(_expression(x) for x in s.rhs)
            if s.kind == "assign" and len(s.rhs) == 1 and s.rhs[0].kind == "function":
                if version < "3.1":
                    if len(s.lhs) != 1 or s.lhs[0].kind not in ("name", "field"):
                        raise ReconstructionError("early Lua requires a named function declaration")
                    s.kind = "definition"
                elif s.local:
                    # Lua 3.1 through 4.0 allow function values but have
                    # no 'local function' syntax.
                    s.kind = "function-value"
