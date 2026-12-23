"""Stack programs retain original byte boundaries alongside one-based listing PCs."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..binary.reader import Reader
from ..chunk.prototype import Prototype, Upvalue


@dataclass(slots=True)
class Row:
    offset: int
    raw: bytes
    name: str
    opcode: int | None
    operands: str = ""
    constants: tuple[int, ...] = ()
    child: int | None = None
    target: int | None = None
    semantic: str = ""
    implicit: int | None = None
    upvalue: int | None = None
    captures: int | None = None
    args: tuple[int | float, ...] = ()

    @property
    def flow(self) -> str:
        if self.name in {"END", "ENDCODE", "RETURN", "RETCODE0", "RETCODE", "TAILCALL"}:
            return "return"
        if self.target is None:
            return "next"
        return (
            "jump" if (self.semantic or self.name) in {"JMP", "UPJMP", "PUSHNILJMP"} else "branch"
        )


@dataclass(slots=True)
class StackPrototype(Prototype):
    rows: list[Row] = field(default_factory=list)
    constant_children: dict[int, int] = field(default_factory=dict)
    pools: list[str] = field(default_factory=list)
    # In 3.x debug names are stack push/pop events on source lines, not PCs.
    local_events: list[tuple[int, bytes | None]] = field(default_factory=list)

    def append(
        self, r: Reader, start: int, name: str, opcode: int | None, *args: int | float
    ) -> Row:
        raw = bytes(r.data[start : r.pos])
        row = Row(start, raw, name, opcode, " ".join(map(str, args)), args=args)
        self.rows.append(row)
        self.code.append(int.from_bytes(raw, r.order))
        return row

    def finish(self, r: Reader, *, variable: bool) -> None:
        indexes = {x.offset: i for i, x in enumerate(self.rows)}
        for row in self.rows:
            if row.target is not None:
                if variable:
                    # Relocations are absolute offsets until every boundary is known.
                    if row.target not in indexes:
                        r.fail(f"{row.name} does not target an instruction")
                    row.target = indexes[row.target]
                if not 0 <= row.target < len(self.rows):
                    r.fail(f"{row.name} target outside function")
            if row.upvalue is not None:
                if row.upvalue >= 255:
                    r.fail("invalid stack upvalue index")
                while len(self.upvalues) <= row.upvalue:
                    self.upvalues.append(Upvalue())
            for k in row.constants:
                if not 0 <= k < len(self.constants):
                    r.fail(f"invalid {row.name} constant {k}")
                if k in self.constant_children:
                    row.child = self.constant_children[k]
            if row.child is not None and not 0 <= row.child < len(self.children):
                r.fail("invalid closure reference")
            if row.captures is not None:
                if row.child is None or row.captures > 255:
                    r.fail("invalid stack closure binding count")
                child = self.children[row.child]
                if row.captures < len(child.upvalues):
                    r.fail("closure has fewer bindings than referenced upvalues")
                while len(child.upvalues) < row.captures:
                    child.upvalues.append(Upvalue())
        if not any(self.lines):
            self.lines = []
