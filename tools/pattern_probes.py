"""Small, reviewed compiler inputs. Keep the evaluation order of each pair explicit."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Probe:
    name: str
    topic: str
    source: str
    # The first 'bound' operands in evaluation order have their own binding.
    # None denotes an observation only, never training data for a rewrite.
    bound: int | None = None
    operator: str = ""


def witnesses(
    prefix: str, operator: str, left: str, right: str = "", *, topic: str = "allocation"
) -> Iterator[Probe]:
    """Vary one allocation decision while keeping the input expressions fixed."""

    def apply(a: str, b: str) -> str:
        if operator == "[]":
            return f"{a}[{b}]"
        if operator == ".":
            return f"{a}.field"
        if right:
            return f"{a} {operator} {b}"
        return f"{operator}{a}"

    base = f"{prefix}.direct"
    yield Probe(base, topic, f"return {apply(left, right)}", 0, operator)
    yield Probe(
        f"{prefix}.first", topic, f"local a = {left}\nreturn {apply('a', right)}", 1, operator
    )
    if right:
        yield Probe(
            f"{prefix}.both",
            topic,
            f"local a, b = {left}, {right}\nreturn {apply('a', 'b')}",
            2,
            operator,
        )


def expressions(version: str, jit: bool, luau: int) -> Iterator[Probe]:
    """Calibrations used for straight-line operand and comparison reconstruction."""
    arithmetic = {"add": "+", "sub": "-", "mul": "*", "div": "/", "pow": "^"}
    if version >= "5.1" or jit or luau:
        arithmetic["mod"] = "%"
    if (not (jit or luau) and version >= "5.3") or luau >= 4:
        arithmetic["idiv"] = "//"
    if (not (jit or luau) and version >= "5.3") or (jit and version == "2.1"):
        arithmetic.update(band="&", bor="|", bxor="~", shl="<<", shr=">>")
    if jit and version == "2.1":
        arithmetic["sar"] = "~>>"
    comparisons = {"gt": ">", "ge": ">=", "lt": "<", "le": "<=", "eq": "==", "ne": "~="}
    for tag, op in (arithmetic | comparisons | {"index": "[]"}).items():
        topic = "comparison" if tag in comparisons else "access" if tag == "index" else "allocation"
        for kind, left, right in (
            ("names", "X", "Y"),
            ("calls", "F()", "G()"),
            ("effect", "X", "G()"),
            ("read", "F()", "Y"),
            ("small", "X", "3"),
            ("large", "X", "500"),
            ("negative", "X", "(-3)"),
        ):
            yield from witnesses(f"{tag}.{kind}", op, left, right, topic=topic)
        if tag in arithmetic:
            yield from witnesses(f"{tag}.numbers", op, "14", "5")
        if tag in ("add", "sub", "eq", "lt", "index"):
            for kind, expr in (("lookup", "T.field"), ("result", "F(X)")):
                yield from witnesses(f"{tag}.{kind}", op, expr, "7", topic=topic)
                if tag in ("eq", "index"):
                    yield from witnesses(f"{tag}.{kind}-key", op, expr, '"ready"', topic=topic)
        if tag in ("gt", "ge", "lt", "le", "eq", "ne"):
            opposite = {">": "<", ">=": "<=", "<": ">", "<=": ">=", "==": "==", "~=": "~="}[op]
            for kind, left, right in (
                ("calls", "F()", "G()"),
                ("names", "X", "Y"),
                ("effect", "X", "G()"),
            ):
                for form, source in (
                    ("guard", "if {} then OUT=1 end"),
                    ("negated", "return not ({})"),
                ):
                    prefix = f"{tag}.{form}-{kind}"
                    yield Probe(
                        prefix + ".direct", form, source.format(f"{left} {op} {right}"), 0, op
                    )
                    yield Probe(
                        prefix + ".converse",
                        form,
                        source.format(f"{right} {opposite} {left}"),
                        0,
                        opposite,
                    )
        if tag != "index":
            yield Probe(f"{tag}.left", "order", f"return 3 {op} X")
        if tag in ("gt", "ge", "lt", "le"):
            yield from witnesses(f"{tag}.call-number", op, "F()", "3", topic="comparison")
            yield Probe(f"{tag}.reused", "comparison", f"local a,b = X,Y\nreturn b {op} a", 2, op)
            yield Probe(f"{tag}.number-first", "comparison", f"return 3 {op} X", 0, op)
            yield Probe(f"{tag}.number-call", "comparison", f"return 3 {op} F()", 0, op)
            yield Probe(f"{tag}.branch", "branch", f"if F() {op} G() then X = 1 end")
    unary = {"minus": "-", "not": "not ", "field": ".", "value": ""}
    if version >= "5.1" or jit or luau:
        unary["length"] = "#"
    for kind, expr in (("lookup", "T.child"), ("result", "F(Y)")):
        yield from witnesses(f"field.{kind}", ".", expr, topic="access")
    for kind, callee in (("global", "F"), ("method", "T.call"), ("returned", "Fetch(Y)")):
        yield Probe(f"callee.{kind}.direct", "dispatch", f"return {callee}(X)", 0, "invoke")
        yield Probe(
            f"callee.{kind}.first", "dispatch", f"local f={callee}\nreturn f(X)", 1, "invoke"
        )
    yield Probe("declare.direct", "function", "function Scale(n) return Rate*n end", 0, "function")
    yield Probe("declare.expression", "function", "Scale = function(n) return Rate*n end")
    yield Probe(
        "declare.first",
        "function",
        "local f = function(n) return Rate*n end\nScale=f\nreturn f",
        1,
        "function",
    )
    if "band" in arithmetic:
        unary["bnot"] = "~"
    for tag, op in unary.items():
        for kind, src in (("name", "X"), ("call", "F()")):
            if op or kind == "name":
                yield from witnesses(f"{tag}.{kind}", op, src, topic="unary" if op else "return")
    if version >= "5.1" or jit or luau:
        for op in ("+", "-", "*", "/"):
            tag = next(t for t, o in arithmetic.items() if o == op)
            yield from witnesses(f"{tag}.args", op, "...", "3", topic="arity")
    yield Probe("call.adjust", "arity", "return (F())", 0, "")
    yield Probe("call.save", "arity", "local a = F()\nreturn a", 1, "")


def probes(version: str, *, jit: bool = False, luau: int = 0) -> Iterator[Probe]:
    """Produce only syntax the selected reference compiler supports."""
    old = not (jit or luau) and version < "5"
    assign = "OUT = " if old else "return "
    for topic, examples in {
        "constant": {
            "literal": "6",
            "other": "42",
            "other-product": "6 * 7",
            "other-sum": "17 + 25",
            "sum": "2 + 4",
            "product": "2 * 3",
            "difference": "9 - 3",
            "quotient": "12 / 2",
            "nested": "(1 + 2) * 2",
            "real": "6.0",
            "zero": "0",
            "negative-zero": "-0.0",
            "real-zero": "0.0",
            "parentheses": "((6))",
            "value": "X",
            "paren-value": "(X)",
        },
        "strings": {
            "joined": '"ab"',
            "concat": '"a" .. "b"',
            "chain": "X .. Y .. Z",
            "left": "(X .. Y) .. Z",
            "right": "X .. (Y .. Z)",
        },
        "short-circuit": {
            "and": "X and Y",
            "or": "X or Y",
            "choice": "X and Y or Z",
            "call": "X and F() or G()",
            "non-nil": "1 and X",
            "nil": "nil or X",
            "not": "not X",
            "double-not": "not not X",
        },
        "constructor": {
            "list": "{X,Y,3}",
            "fields": "{first=X,last=Y}",
            "constant": "{a=1,b=2}",
            "empty": "{}",
            "index": "T[3]",
            "field": "T.field",
            "key": 'T["field"]',
        },
        "comparison": {
            "ordered": "X < Y",
            "flipped": "Y > X",
            "not-less": "not (X < Y)",
            "at-least": "X >= Y",
            "not-equal": "X ~= Y",
            "negated": "not (X == Y)",
        },
        "immediate": {
            "subtract": "X - 3",
            "negative": "X + (-3)",
            "add-zero": "X + 0",
            "sub-zero": "X - 0",
            "commute": "3 + X",
            "add": "X + 3",
            "sub-float": "X - 3.0",
            "add-float": "X + 3.0",
        },
    }.items():
        for name, expr in examples.items():
            kind = {"field": ".", "key": "[]"}.get(name) if topic == "constructor" else None
            yield Probe(f"{topic}.{name}", topic, assign + expr, 0 if kind else None, kind or "")

    for name, source in {
        "if": "if X then OUT = 1 else OUT = 2 end",
        "nested": "if X then if Y then OUT = 1 end end",
        "guard": "if X and Y then OUT = 1 end",
        "dead": "if nil then OUT = 1 end\n" + assign + "6",
        "live": "if 1 then OUT = 1 end\n" + assign + "6",
        "while": "while X do X = F(X) end",
        "repeat": "repeat X = F(X) until X",
    }.items():
        yield Probe("flow." + name, "control-flow", source)
    yield Probe("result.fixed", "arity", "local a,b = F()\nOUT = a\nOTHER = b")
    yield Probe("result.open", "arity", "F(G())")
    yield Probe("result.one", "arity", "F((G()))")
    yield Probe("result.discard", "arity", "F()")
    yield Probe("method.call", "dispatch", "T:method(X)")
    yield Probe("method.explicit", "dispatch", "T.method(T,X)")
    yield Probe("assignment.swap", "assignment", "local a,b = X,Y\na,b = b,a\nF(a,b)")
    yield Probe("assignment.pair", "assignment", "X,Y = F(),G()")
    yield Probe("function.basic", "function", "function F(x) return x + 1 end")
    if not old or version >= "3.1":
        capture = "%x" if old else "x"
        yield Probe(
            "capture.read",
            "closure",
            f"function F(x) return function(y) return {capture} + y end end",
        )
        yield Probe("vararg.named", "arity", "function F(x,...) return x end")
    if not old or version >= "4":
        yield Probe("loop.numeric", "loop", "for i=1,6 do F(i) end")
        yield Probe("loop.step", "loop", "for i=1,6,1 do F(i) end")
        yield Probe("loop.down", "loop", "for i=6,1,-1 do F(i) end")
        iterator = "T" if old else "pairs(T)"
        yield Probe("loop.generic", "loop", f"for k,v in {iterator} do F(k,v) end")
        yield Probe("loop.break", "loop", "while X do if Y then break end F() end")
    if old:
        for tag, op in {
            "add": "+",
            "sub": "-",
            "mul": "*",
            "div": "/",
            "pow": "^",
            "gt": ">",
            "ge": ">=",
            "lt": "<",
            "le": "<=",
            "eq": "==",
            "ne": "~=",
        }.items():
            for kind, left, right in (
                ("names", "X", "Y"),
                ("calls", "F()", "G()"),
                ("small", "X", "3"),
                ("effect", "X", "G()"),
            ):
                for probe in witnesses(f"stack.{tag}.{kind}", op, left, right):
                    yield Probe(
                        probe.name,
                        probe.topic,
                        probe.source.replace("return ", assign),
                        probe.bound,
                        op,
                    )
        for kind, left, right in (("names", "T", "Y"), ("effect", "T", "G()")):
            for item in witnesses(f"stack.index.{kind}", "[]", left, right, topic="access"):
                yield Probe(
                    item.name, item.topic, item.source.replace("return ", assign), item.bound, "[]"
                )
        for tag, op in (("sum", "+"), ("product", "*"), ("quotient", "/")):
            for item in witnesses(f"numeric.{tag}", op, "2", "3", topic="literal-arithmetic"):
                yield Probe(
                    item.name, item.topic, item.source.replace("return ", assign), item.bound, op
                )
        yield Probe("return.one", "arity", "function F() return (G()) end")
        yield Probe("return.tail", "arity", "function F() return G() end")
        return

    yield from expressions(version, jit, luau)
    yield Probe(
        "capture.write", "closure", "function F(x) return function(y) x = x + y return x end end"
    )
    yield Probe(
        "capture.reuse", "closure", "local x=X\nlocal f=function() return x end\nx=Y\nreturn f,x"
    )
    for tag, src in {
        "tail": "return F()",
        "pair": "return X,F()",
        "last": "return X,(F())",
        "args": "return F(X,G())",
        "args-fixed": "return (F(X,G()))",
        "open-forward": "return X,F(G())",
        "one-forward": "return X,(F(G()))",
        "list": "return {1,F()}",
        "list-fixed": "return {1,(F())}",
        "literal": "return true",
        "boolean": "return 1 < 2",
        "negation": "return not false",
        "elided": "if false then F() end\nreturn 6",
        "short": "return false and F() or 6",
        "select": "return X and true or false",
        "assign": "local x\nif X then x = Y else x = Z end\nreturn x",
        "alias": "local a = X\nlocal b = a\nreturn b",
        "closure": "local x = X\nreturn function() x = x + 1 return x end",
        "copy": "local x = X\nreturn function() return x end",
        "scope": "local f\ndo local x = X f = function() return x end end\nreturn f",
        "self": "return X:method(Y)",
        "math": "return math.abs(X)",
        "global": "return math.sin",
        "store": "T[3] = X",
        "setfield": "T.field = X",
        "key": 'return {["field"] = X}',
        "field": "return {field = X}",
        "list-keys": "return {[1]=X,[2]=Y,[3]=3}",
        "fold-arg": "local function f(a) return a + 2 end\nreturn f(4)",
        "inline": "local function f(a) return a + 2 end\nreturn f(X)",
    }.items():
        yield Probe("idiom." + tag, "idiom", src)
    for n in (32, 33, 50, 51, 65):
        yield Probe(f"flush.{n}", "constructor", "return {" + ",".join(["X"] * n) + "}")
    if version >= "5.1" or jit or luau:
        for name, src in {
            "all": "return ...",
            "fixed": "return (...)",
            "forward": "return F(...)",
            "list": "return {X,...}",
            "one": "local a = ...\nreturn a",
            "pair": "local a,b = ...\nreturn a,b",
        }.items():
            yield Probe("vararg." + name, "arity", src)
    if not (jit or luau):
        if version >= "5.1":
            yield Probe("precision.boundary", "precision", "return 16777216.0")
            yield Probe("precision.next", "precision", "return 16777217.0")
            yield Probe("precision.int", "precision", "return 16777217")
        if version >= "5.3":
            yield Probe("shift.left", "immediate", "return X << 3")
            yield Probe("shift.negative", "immediate", "return X >> (-3)")
            yield Probe("shift.flipped", "immediate", "return 3 << X")
            yield Probe("integer.floor", "constant", "return 13 // 2")
            yield Probe("integer.hex", "constant", "return 0x6")
        if version >= "5.4":
            yield Probe("const.inlined", "constant", "local n <const> = 6\nreturn n")
            yield Probe("close.local", "scope", "local f <close> = F()\nreturn G()")
            for value in (-129, -128, -127, 0, 127, 128, 129, 65536):
                for tag, op in (("plus", "+"), ("minus", "-"), ("shl", "<<"), ("shr", ">>")):
                    yield Probe(f"limit.{tag}.{value}", "immediate", f"return X {op} ({value})")
        if version >= "5.5":
            yield Probe("named.vararg", "arity", "function F(...args) return args[1] end")
    if jit:
        yield Probe("jit.cdata", "literal", "return 123456789LL,42ULL,3i")
        yield Probe("jit.template", "constructor", 'return {1,X,3,k="s",...}')
        if version == "2.1":
            yield Probe("jit.arithmetic-shift", "immediate", "return X ~>> 3")
            yield Probe("jit.optional", "short-circuit", "return X?.y ?? 3")
    if luau:
        yield Probe("luau.feedback-fixed", "arity", "return function() return (F()) end")
        yield Probe("luau.feedback-open", "arity", "return function() return F() end")
        yield Probe("luau.vararg-builtin", "dispatch", "return math.abs(...)")
        yield Probe("luau.binary-builtin", "dispatch", "return math.max(X,Y)")
        yield Probe("luau.ternary-builtin", "dispatch", "local a,b,c=...\nreturn math.clamp(a,b,c)")
        yield Probe(
            "luau.alias-closure",
            "closure",
            "local function make() return function() return 1 end end\nreturn make(),make()",
        )
        yield Probe("luau.type", "annotation", "local n: number = 6\nreturn n")
        yield Probe("luau.continue", "loop", "for i=1,5 do if X then continue end F(i) end")
        yield Probe("luau.augment", "assignment", "local x = X\nx += Y\nreturn x")
        yield Probe("luau.conditional", "control-flow", "return if X then Y else Z")
        yield Probe("luau.builtin", "dispatch", "return math.max(X,6)")
        if luau == 8:
            yield Probe("luau.integer", "literal", "return 6i")
        if luau in (10, 100):
            yield Probe(
                "luau.class",
                "class",
                "class Meter\n public value\n function read(self) return self.value end\nend\nreturn Meter{value=7}",
            )
