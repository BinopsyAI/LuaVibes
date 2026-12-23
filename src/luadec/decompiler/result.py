"""Diagnostics and generated-line origins collected while rendering Lua source."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

from ..chunk.prototype import Chunk, Prototype
from ..errors import ReconstructionError
from ..inspection.selection import selected
from ..patterns.policy import Evidence
from ..stack.model import StackPrototype
from .ast import Statement
from .hints import NameHint
from .lift import Lifter


@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: str
    message: str
    function: str = "main"
    pc: int | None = None
    severity: str = "warning"

    def __str__(self) -> str:
        location = self.function + (f" pc {self.pc}" if self.pc is not None else "")
        return f"{location} [{self.code}] {self.message}"


@dataclass(frozen=True, slots=True)
class Reconstruction:
    source: str
    diagnostics: tuple[Diagnostic, ...]
    source_map: dict[str, Any] | None
    generated_functions: int = 0
    # Generated wrappers and helpers change child indices on recompilation.
    rebuilt_paths: dict[str, str] = field(default_factory=dict)
    function: str = "main"
    captures: tuple[str, ...] = ()
    capture_table: bool = False
    inferred_names: tuple[NameHint, ...] = ()
    pattern_evidence: tuple[Evidence, ...] = ()
    pattern_conflicts: tuple[Evidence, ...] = ()

    def require_strict(self) -> None:
        warnings = [str(d) for d in self.diagnostics if d.severity == "warning"]
        if warnings:
            raise ReconstructionError("strict reconstruction refused: " + " | ".join(warnings[:8]))


@dataclass(frozen=True, slots=True)
class Origin:
    path: str
    role: str
    pc: int | None = None
    start: int | None = None
    last: int | None = None
    also: tuple[int, ...] = ()


def native(p: Prototype, pc: int) -> int:
    return p.native_pcs[pc] if p.native_pcs else pc


class LineMap:
    """Record statement anchors. Expand embedded functions in expression order."""

    def __init__(self, path: str, lift: Lifter, children: dict[str, list[Origin]]):
        self.path = path
        self.lift = lift
        self.children = children
        self.rows: list[Origin] = []

    def record(self, s: Statement, text: str, role: str) -> None:
        p = self.lift.p
        pc = s.pc
        start, last = s.start, s.last
        if pc < 0 and role in ("if", "break"):
            role = "guard"
        if role in ("delimiter", "raw", "do", "repeat"):
            pc = -1
        elif role in ("end", "until"):
            if s.latch is None:
                pc = -1
            else:
                pc, start, last = s.latch.pc, s.latch.start, s.latch.last
        elif role == "label":
            # A jump enters the first instruction of a folded expression.
            pc = last = start
        elif role in ("goto", "break"):
            # A conditional transfer uses the JMP paired with its predicate.
            pc = start = last
        if s.kind == "function-value" and s.rhs[0].kind == "inactive":
            at = p.unreachable_children[s.rhs[0].pc]
            self.rows.append(Origin(self.path, "unreachable-closure", at, at, at))
        elif 0 <= pc < len(p.code):
            at = native(p, pc)
            first = native(p, start) if 0 <= start <= pc else at
            end = native(p, last) if pc <= last < len(p.code) else at
            extra: tuple[int, ...] = (p.native_copies[at],) if at in p.native_copies else ()
            if delayed := self.lift.folder.delayed_tables:
                extra += tuple(
                    native(p, pos)
                    for expr in s.rhs
                    for part in expr.walk()
                    if part.kind == "table"
                    for pos in delayed.get(part.pc, ())
                    if not start <= pos <= last
                )
            self.rows.append(Origin(self.path, role, at, first, end, extra))
        else:
            self.rows.append(Origin(self.path, role))
        if "\n" not in text:
            return
        before = len(self.rows)
        for expr in (*s.lhs, *s.rhs):
            for part in expr.walk():
                if part.kind not in ("function", "wrapped", "inactive"):
                    continue
                index = part.pc if part.kind == "inactive" else self.lift.code[part.pc].bx
                child = f"{self.path}.{index}"
                if part.kind == "wrapped":
                    self.rows.append(Origin(self.path, "wrapper"))
                self.rows.extend(self.children[child])
                self.rows.append(Origin(child, "delimiter"))
                if part.kind == "wrapped":
                    if part.pc in self.lift.recursive_sites:
                        self.rows.append(Origin(self.path, "wrapper"))
                    self.rows.append(Origin(self.path, "delimiter"))
        if len(self.rows) - before != text.count("\n"):
            raise ReconstructionError(f"source map line count mismatch in {self.path}")


def make_map(
    chunk: Chunk, text: str, rows: list[Origin], issues: list[Diagnostic], *, root: str = "main"
) -> dict[str, Any]:
    if len(rows) != text.count("\n") + 1:
        raise ReconstructionError("source map does not cover all generated lines")
    prototypes = dict(selected(chunk, root))
    imported = set(chunk.symbols.line_functions) if chunk.symbols else set()
    lines = []
    for i, row in enumerate(rows, 1):
        p = prototypes[row.path]
        at = row.pc
        original = p.lines[at] if at is not None and p.lines and p.lines[at] > 0 else None
        source_kind = (
            ("symbols" if row.path in imported else "input") if original is not None else None
        )
        first = row.start if row.start is not None else at
        last = row.last if row.last is not None else at
        lines.append(
            dict(
                generated_line=i,
                function=row.path,
                kind=row.role,
                pc=at + 1 if at is not None else None,
                offset=None
                if at is None
                else (
                    p.rows[at].offset
                    if isinstance(p, StackPrototype)
                    else p.code_offset + chunk.header.instruction_size * at
                ),
                source_line=original,
                line_origin=source_kind,
                start_pc=first + 1 if first is not None else None,
                end_pc=last + 1 if last is not None else None,
                related_pcs=[n + 1 for n in row.also],
            )
        )
    return {
        "schema": "luadec.source-map.v1",
        "version": chunk.version,
        "variant": chunk.header.variant,
        "chunk_sha256": chunk.sha256,
        "chunk_offset": chunk.offset,
        "source_sha256": hashlib.sha256((text + "\n").encode()).hexdigest(),
        "symbols": asdict(chunk.symbols) if chunk.symbols else None,
        "diagnostics": [asdict(d) for d in issues],
        "functions": [
            dict(path=k, instructions=len(p.code), code_offset=p.code_offset)
            for k, p in prototypes.items()
        ],
        "lines": lines,
    }
