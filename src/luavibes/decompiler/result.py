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
from .ast import Statement, continues_expression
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
    capture_layout: bool = False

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
        self.loop_ends: dict[int, list[tuple[int, int]]] = {}
        for site, hints in lift.p.loop_hints.items():
            for marker, end in hints:
                self.loop_ends.setdefault(end, []).append((site, marker))

    def _loop_marker(self, s: Statement) -> int | None:
        p = self.lift.p
        if s.kind == "repeat" and s.latch is None:
            # A constant-true test has no native instruction. Its body
            # still has a LOOP marker, even for an empty repeat.
            hints = p.loop_hints.get(s.start, ())
            return hints[0][0] if len(hints) == 1 else None
        if not p.loop_hints or s.latch is None or not 0 <= s.latch.last < len(p.code):
            return None
        # A while test can precede its marker. An unconditional loop and
        # a repeat loop place the marker immediately before the body.
        latch_end = native(p, s.latch.last) + 1
        sites = [s.start]
        if s.kind == "while":
            sites.append(s.last + 1)
        for site in sites:
            for pc, end in p.loop_hints.get(site, ()):
                if end == latch_end:
                    return pc
        # A multi-statement condition stays inside a while-true loop
        # with an early break. Its LOOP hint follows the entire test.
        candidates = [
            marker
            for site, marker in self.loop_ends.get(latch_end, ())
            if s.start <= site <= s.latch.start
        ]
        if len(candidates) == 1:
            return candidates[0]
        # A final conditional break can leave an exit jump and a
        # redundant back edge immediately after the live test.
        code = self.lift.code
        pc = s.latch.last
        if pc + 2 < len(code):
            test, leave, back = code[pc : pc + 3]
            if (
                test.name == leave.name == back.name == "JMP"
                and test.target == back.target == s.start
                and leave.target == pc + 3
            ):
                end = native(p, pc + 2) + 1
                for site, marker in self.loop_ends.get(end, ()):
                    if s.start <= site <= s.latch.start:
                        return marker
        # A syntactic break can leave a dead back edge after the latch.
        markers = p.loop_hints.get(s.start, ())
        if len(markers) == 1 and markers[0][1] > latch_end:
            return markers[0][0]
        return None

    def _back_edges(self, pc: int) -> tuple[int, ...]:
        """The compiler can emit a dead loop latch after a return or break."""
        cfg = self.lift.ssa.cfg
        if not 0 <= pc < len(cfg.code) or cfg.owner[pc] in cfg.idom:
            return ()
        jump = cfg.code[pc]
        head = jump.target
        if jump.name != "JMP" or head is None or head > pc or head not in cfg.blocks:
            return ()
        return tuple(
            native(self.lift.p, at)
            for block in cfg.blocks[head].predecessors
            if block in cfg.idom
            and head <= (at := cfg.blocks[block].stop - 1) < pc
            and cfg.code[at].name == "JMP"
            and cfg.code[at].target == head
        )

    def _closure_end(self, pc: int) -> int:
        """Inline upvalue descriptors belong to the closure that owns them."""
        while pc + 1 in self.lift.ssa.cfg.bindings:
            pc += 1
        return native(self.lift.p, pc)

    def _separate_field(self, s: Statement, end: int) -> tuple[int, tuple[int, ...]] | None:
        """Separate a precomputed field value from its later table store."""
        if len(s.rhs) != 1:
            return None
        value = s.rhs[0]
        store = s.last
        key = None
        if value.kind == "pair":
            # The computation of a dynamic key can itself span multiple PCs.
            if not value.text:
                key = value.args[0]
                if key.kind != "literal":
                    return None
            store, value = value.pc, value.args[-1]
        if (
            value.pc != s.pc
            or not 0 <= store < len(self.lift.code)
            or self.lift.code[store].name not in ("SETTABLE", "SETFIELD", "SETI")
            or native(self.lift.p, store) != end
        ):
            return None
        if value.kind in ("function", "wrapped"):
            close = self._closure_end(s.pc)
        elif value.kind == "table" and not value.args and self.lift.code[s.pc].name == "NEWTABLE":
            last = s.pc
            if last + 1 < store and self.lift.code[last + 1].name == "EXTRAARG":
                last += 1
            close = native(self.lift.p, last)
        else:
            return None
        if close + 1 >= end:
            return None
        # A literal key need not fit the store operand. A separate KSTR
        # or LOADK can occupy the apparent gap just before the write.
        if key is not None:
            first, last = key.span or (key.pc, key.pc)
            if 0 <= first <= last < store:
                begin = native(self.lift.p, first)
                stop = min(native(self.lift.p, last), end - 1)
                if begin > close + 1:
                    return close, (*range(begin, stop + 1), end)
                close = max(close, stop)
        return (close, (end,)) if close + 1 < end else None

    def _callback_store(self, pc: int) -> int | None:
        """Find a precomputed closure's only use as a later table field."""
        lift = self.lift
        producer = lift.code[pc]
        if producer.name != "CLOSURE":
            return None
        slot = producer.a
        value = lift.ssa.writes[pc].get(slot)
        if value is None or len(uses := lift.ssa.uses.get(value, [])) != 1:
            return None
        store = lift.code[uses[0]]
        if (
            store.name in ("SETTABLE", "SETFIELD", "SETI")
            and store.a > slot == store.c
            and not (store.modern and store.k)
            and lift.ssa.reads[store.pc].get(slot) == value
        ):
            return native(lift.p, store.pc)
        return None

    def record(self, s: Statement, text: str, role: str) -> None:
        p = self.lift.p
        pc = s.pc
        start, last = s.start, s.last
        if pc < 0 and role in ("if", "break"):
            role = "guard"
        if role == "raw" and s.rhs[0].kind == "unreachable":
            role = "unreachable"
            start = last = pc
        elif role == "raw" and s.rhs[0].kind == "prelude":
            role = "prelude"
            start = last = pc = -1
        elif role in ("delimiter", "raw", "do", "repeat"):
            pc = -1
        elif role in ("end", "until"):
            if s.latch is None:
                pc = -1
            else:
                pc, start, last = s.latch.pc, s.latch.start, s.latch.last
                if role == "end" and (edges := self._back_edges(pc)):
                    at = edges[-1]
                    self.rows.append(Origin(self.path, role, at, at, at, edges[:-1]))
                    return
        elif role == "label":
            # A jump enters the first instruction of a folded expression.
            pc = last = start
        elif role in ("goto", "break"):
            # A conditional transfer uses the JMP paired with its predicate.
            # A Lua 5.5 iterator break can also own the preceding CLOSE.
            code = self.lift.code
            if (
                pc == last
                and 2 <= pc < len(code)
                and code[pc].version == "5.5"
                and code[pc].name == "JMP"
                and code[pc - 1].name == "CLOSE"
                and code[pc - 2].name == "JMP"
                and code[pc - 2].target == pc + 1
                and self.lift.ssa.cfg.owner[pc - 1] == self.lift.ssa.cfg.owner[pc]
            ):
                # The other arm skips both the close and the transfer.
                start = pc - 1
            elif not (
                role == "break"
                and pc == last
                and 0 <= start == pc - 1
                and self.lift.code[start].name == "CLOSE"
            ):
                start = last
            pc = last
        marker = self._loop_marker(s) if role in ("repeat", "while") else None
        if marker is not None and (
            role == "repeat" or (s.rhs[0].kind == "literal" and s.rhs[0].text == "true")
        ):
            self.rows.append(Origin(self.path, role, marker, marker, marker))
        elif role == "while" and s.rhs[0].kind == "literal" and s.rhs[0].text == "true":
            # With no native loop marker, this is a synthetic header.
            # The first expression in the body owns its instructions.
            self.rows.append(Origin(self.path, role))
        elif s.kind == "function-value" and s.rhs[0].kind == "inactive":
            at = p.unreachable_children[s.rhs[0].pc]
            self.rows.append(Origin(self.path, "unreachable-closure", at, at, at))
        elif 0 <= pc < len(p.code):
            at = native(p, pc)
            first = native(p, start) if 0 <= start <= pc else at
            end = native(p, last) if pc <= last < len(p.code) else at
            if at in p.terminal_closes and role in ("call", "return"):
                first = min(first, at - 1)
            extra: tuple[int, ...] = (p.native_copies[at],) if at in p.native_copies else ()
            if role == "field" and (field := self._separate_field(s, end)):
                end, stores = field
                extra += stores
            if role == "assign" and (store := self._callback_store(pc)) is not None and store > end:
                extra += (store,)
            if marker is not None and not first <= marker <= end:
                extra += (marker,)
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
        previous: int | None = None
        for expr in (*s.lhs, *s.rhs):
            for part in expr.walk():
                if part.kind not in ("function", "wrapped", "inactive"):
                    continue
                index = part.pc if part.kind == "inactive" else self.lift.code[part.pc].bx
                child = f"{self.path}.{index}"
                if part.kind != "inactive":
                    # A method chain may continue on the same physical line as
                    # the preceding closure's end and open a second callback.
                    anchor = native(p, part.pc)
                    if previous is not None and self.rows[-1].role == "delimiter":
                        start_pc = min(previous + 1, anchor)
                        end_pc = max(anchor, self.rows[before - 1].last or anchor)
                        self.rows[-1] = Origin(self.path, "continuation", anchor, start_pc, end_pc)
                    previous = self._closure_end(part.pc)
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
        # A closing 'end' can share its line with a following argument,
        # call or return value. Attribute that suffix to its parent.
        parent = self.rows[before - 1]
        if (
            previous is not None
            and parent.pc is not None
            and parent.last is not None
            and previous < parent.last
            and self.rows[-1].role == "delimiter"
            and continues_expression(text.rsplit("\n", 1)[-1])
        ):
            self.rows[-1] = Origin(
                self.path,
                "continuation",
                parent.pc if parent.pc > previous else parent.last,
                previous + 1,
                parent.last,
            )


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
        "schema": "luavibes.source-map.v1",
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
