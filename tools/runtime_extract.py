"""Extract an original function for static comparison without executing bytecode."""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from dataclasses import dataclass, replace
from struct import pack
from typing import Literal

from luavibes import load
from luavibes.assembly.wire import variable
from luavibes.binary.extractor import validate_references
from luavibes.binary.reader import Reader
from luavibes.chunk.header import Header, read_header
from luavibes.chunk.lua51 import Lua51
from luavibes.chunk.lua52 import Lua52
from luavibes.chunk.lua53 import Lua53
from luavibes.chunk.lua54 import Lua54
from luavibes.chunk.lua55 import Lua55
from luavibes.chunk.prototype import DEFAULT_LIMITS, Chunk, Constant, Parser, Prototype
from luavibes.errors import ChunkError, LuaError
from luavibes.inspection.selection import resolve
from luavibes.jit import MAGIC as JIT_MAGIC
from luavibes.jit.opcodes import NAMES, decode
from luavibes.jit.reader import BITOPS, STRIP, DumpReader, JitPrototype, Table
from luavibes.opcodes import instructions


@dataclass(frozen=True)
class _Span:
    start: int
    prefix_end: int
    debug_start: int
    end: int


@dataclass(frozen=True)
class _Edit:
    start: int
    end: int
    kind: Literal["replace", "align", "string"]
    value: bytes = b""


class _PucSpans(Parser):
    def __init__(self, reader: Reader, header: Header):
        super().__init__(reader, header, DEFAULT_LIMITS)
        self.extents: dict[int, tuple[int, int]] = {}
        self.debug_starts: dict[int, int] = {}
        self.edits: list[_Edit] = []
        self.edit_starts: list[int] = []
        self.last_string = (0, 0)
        if header.version == "5.5":
            self.null_source, self.no_debug = b"\x00\x00", b"\x00" * 4
        elif header.version == "5.4":
            self.null_source, self.no_debug = b"\x80", b"\x80" * 4
        else:
            size = (header.size_t or 4) if header.version <= "5.2" else 1
            self.null_source, self.no_debug = bytes(size), bytes(3 * (header.int_size or 4))

    def function(self, parent: bytes | None, depth: int = 0) -> Prototype:
        start = self.r.pos
        p = super().function(parent, depth)
        self.extents[p.code_offset] = start, self.r.pos
        if self.h.version in ("5.1", "5.3", "5.4"):
            # The parser has validated the source field. Decode only its size here.
            prefix = Reader(self.r.data, start, p.code_offset)
            prefix.order = self.r.order
            if self.h.version == "5.1":
                size = prefix.uint(self.h.size_t or 4)
            elif self.h.version == "5.3":
                size_byte = prefix.byte()
                size = max(
                    0, (prefix.uint(self.h.size_t or 4) if size_byte == 255 else size_byte) - 1
                )
            else:
                size = max(0, prefix.varint(stop_bit=True, bits=64) - 1)
            prefix.require(size)
            self.edits.append(_Edit(start, prefix.pos + size, "replace", self.null_source))
        return p

    def string(self) -> bytes | None:
        start = self.r.pos
        value = super().string()
        self.last_string = start, self.r.pos
        return value

    def debug(self, p: Prototype) -> None:
        start = self.r.pos
        self.debug_starts[p.code_offset] = start
        if self.h.version in ("5.2", "5.5"):
            # These layouts read the source at the end of the body, after children.
            a, b = self.last_string
            self.edits.append(_Edit(a, b, "replace", self.null_source))
        super().debug(p)
        self.edits.append(_Edit(start, self.r.pos, "replace", self.no_debug))


class _Puc51Spans(_PucSpans, Lua51):
    pass


class _Puc52Spans(_PucSpans, Lua52):
    pass


class _Puc53Spans(_PucSpans, Lua53):
    pass


class _Puc54Spans(_PucSpans, Lua54):
    pass


class _Puc55Spans(_PucSpans, Lua55):
    def count(self, name: str, width: int = 1, limit: int | None = None) -> int:
        count = super().count(name, width, limit)
        if name == "instruction":
            start = self.r.pos
            end = start + (-start % self.h.instruction_size)
            self.edits.append(_Edit(start, end, "align"))
        return count

    def constant(self) -> Constant:
        value = super().constant()
        if isinstance(value, bytes):
            # The decoded value can be a reference to any earlier string,
            # including debug data or the source of an unselected function.
            start, end = self.last_string
            self.edits.append(_Edit(start, end, "string", value))
        return value


_PUC_PARSERS = {
    "5.1": _Puc51Spans,
    "5.2": _Puc52Spans,
    "5.3": _Puc53Spans,
    "5.4": _Puc54Spans,
    "5.5": _Puc55Spans,
}


class _JitSpans(DumpReader):
    def __init__(self, reader: Reader):
        super().__init__(reader, DEFAULT_LIMITS)
        self.spans: dict[int, _Span] = {}
        self.debug_start = 0
        self.record_starts: dict[int, int] = {}

    def read(self) -> Chunk:
        chunk = super().read()
        start = chunk.header.length
        for code_offset, span in self.spans.items():
            self.record_starts[code_offset] = start
            start = span.end
        return chunk

    def prototype(self, flags: int) -> JitPrototype:
        start = self.r.pos
        self.debug_start = self.r.end
        p = super().prototype(flags)
        prefix_end = p.code_offset
        if not flags & STRIP:
            prefix = Reader(self.r.data, start + 4, p.code_offset)
            for _ in range(3):  # Object, number and instruction counts.
                prefix.uleb()
            prefix_end = prefix.pos
        self.spans[p.code_offset] = _Span(start, prefix_end, self.debug_start, self.r.pos)
        return p

    def debug(self, p: JitPrototype, span: int) -> None:
        self.debug_start = self.r.pos
        super().debug(p, span)


def _parse(data: bytes) -> tuple[Chunk, _JitSpans | _PucSpans]:
    reader = Reader(data)
    parser: _JitSpans | _PucSpans
    if data.startswith(JIT_MAGIC):
        parser = _JitSpans(reader)
        chunk = parser.read()
        if chunk.header.dump_flags & BITOPS:
            raise ChunkError("only stock LuaJIT opcode layouts are supported")
    else:
        header = read_header(reader)
        parser_type = _PUC_PARSERS.get(header.version)
        if parser_type is None:
            raise ChunkError(f"unsupported extraction format {header.version}")
        parser = parser_type(reader, header)
        main = parser.function(None)
        parser.edits.sort(key=lambda edit: edit.start)
        parser.edit_starts = [edit.start for edit in parser.edits]
        if header.main_upvalues is not None and header.main_upvalues != len(main.upvalues):
            reader.fail("main upvalue count mismatch")
        chunk = Chunk(header, main, 0, reader.pos)
    if reader.pos != len(data):
        reader.fail("trailing data after input chunk")
    return chunk, parser


def _puc_dump(
    data: bytes, chunk: Chunk, p: Prototype, parser: _PucSpans, root_names: tuple[bytes, ...]
) -> bytes:
    header = data[: chunk.header.length]
    if chunk.header.main_upvalues is not None:
        header = header[:-1] + bytes((len(p.upvalues),))
    pos, end = parser.extents[p.code_offset]
    left = bisect_left(parser.edit_starts, pos)
    right = bisect_left(parser.edit_starts, end)
    out = bytearray(header)
    strings: dict[bytes, int] = {}
    root_debug = parser.debug_starts[p.code_offset]
    for edit in parser.edits[left:right]:
        out.extend(data[pos : edit.start])
        if edit.kind == "align":
            out.extend(bytes(-len(out) % chunk.header.instruction_size))
        elif edit.kind == "string":
            value = edit.value
            if value in strings:
                out.extend(b"\x00" + variable("v55", strings[value]))
            else:
                strings[value] = len(strings) + 1
                out.extend(variable("v55", len(value) + 1) + value + b"\x00")
        elif root_names and edit.start == root_debug:
            # Lua 5.1 bounds debug.setupvalue by the saved name count, even
            # though the executable upvalue count lives in the frame prefix.
            int_width = chunk.header.int_size or 4
            size_width = chunk.header.size_t or 4
            endian = chunk.header.endian
            out.extend(bytes(2 * int_width))  # No line records or locals.
            out.extend(len(root_names).to_bytes(int_width, endian))
            for name in root_names:
                out.extend((len(name) + 1).to_bytes(size_width, endian) + name + b"\x00")
        else:
            out.extend(edit.value)
        pos = edit.end
    out.extend(data[pos:end])
    return bytes(out)


def _jit_dump(data: bytes, chunk: Chunk, p: Prototype, parser: _JitSpans) -> bytes:
    flags = chunk.header.dump_flags
    records = sorted(
        ((parser.spans[frame.code_offset], frame.code_offset) for _, frame in p.walk()),
        key=lambda entry: entry[0].start,
    )
    if flags & STRIP:
        # The bottom-up writer places the complete subtree in one run. Its
        # first length prefix follows the previous record or the dump header.
        start = parser.record_starts[records[0][1]]
        return data[: chunk.header.length] + data[start : records[-1][0].end] + b"\x00"

    parts = [data[:4], variable("uleb", flags | STRIP)]
    for span, code_offset in records:
        prefix = data[span.start : span.prefix_end]
        body = data[code_offset : span.debug_start]
        parts.extend((variable("uleb", len(prefix) + len(body)), prefix, body))
    parts.append(b"\x00")
    return b"".join(parts)


def _value(value: object) -> tuple[type, object]:
    # Python float equality conflates signed zeros and fails for identical NaNs.
    if isinstance(value, float):
        return float, pack(">d", value)
    if isinstance(value, Table):
        return Table, (
            tuple(_value(v) for v in value.array),
            tuple((_value(k), _value(v)) for k, v in value.pairs),
        )
    return type(value), value


def _frame(p: Prototype) -> tuple:
    return (
        p.params,
        p.flags,
        p.stack,
        (p.line_defined, p.last_line) if not isinstance(p, JitPrototype) else None,
        p.code,
        [_value(v) for v in p.constants],
        [(u.instack, u.index, u.kind) for u in p.upvalues],
        [_value(v) for v in p.objects] if isinstance(p, JitPrototype) else None,
        [_frame(child) for child in p.children],
    )


def _validate(chunk: Chunk) -> None:
    validate_references(chunk)
    for _, p in chunk.main.walk():
        if isinstance(p, JitPrototype):
            for op in decode(p, chunk.version):
                if (op.word & 255) >= len(NAMES[chunk.version]):
                    raise ChunkError(f"unknown LuaJIT opcode at pc {op.pc + 1}")
        else:
            for instruction in instructions(p, chunk.version):
                if not instruction.known:
                    raise ChunkError(f"unknown Lua opcode at pc {instruction.pc + 1}")


class Extractor:
    """Parse and validate a standalone chunk once for repeated extraction."""

    def __init__(self, data: bytes):
        self._data = data
        self.chunk, self._parser = _parse(data)
        _validate(self.chunk)
        self.chunk.sha256 = hashlib.sha256(data).hexdigest()
        self._paths = dict(self.chunk.main.walk())

    def extract(self, path: str, *, allow_captures: bool = False) -> bytes:
        """Extract original code with any serialized captures preserved on opt-in."""
        if path in self._paths:
            p = self._paths[path]
        else:
            _, p = resolve(self.chunk, path)
        if p.upvalues and not allow_captures:
            raise LuaError(f"function {path!r} has upvalues and cannot be extracted")
        root_names = (
            tuple(f"__synthetic_upvalue_{i + 1}".encode("ascii") for i in range(len(p.upvalues)))
            if self.chunk.version == "5.1"
            else ()
        )
        result = (
            _jit_dump(self._data, self.chunk, p, self._parser)
            if isinstance(self._parser, _JitSpans)
            else _puc_dump(self._data, self.chunk, p, self._parser, root_names)
        )
        extracted = load(result)
        header = self.chunk.header
        expected_header = replace(
            header,
            main_upvalues=len(p.upvalues) if header.main_upvalues is not None else None,
            dump_flags=header.dump_flags | (STRIP if self.chunk.is_jit else 0),
            length=extracted.header.length,
        )
        if (
            extracted.length != len(result)
            or extracted.header != expected_header
            or any(
                frame.source is not None
                or frame.lines
                or frame.locals
                or tuple(u.name for u in frame.upvalues)
                != (
                    root_names
                    if frame is extracted.main and root_names
                    else (None,) * len(frame.upvalues)
                )
                for _, frame in extracted.main.walk()
            )
            or _frame(extracted.main) != _frame(p)
        ):
            raise ChunkError("extracted function failed round-trip verification")
        return result


def extract_function(data: bytes, path: str, *, allow_captures: bool = False) -> bytes:
    """Return a standalone function from Lua 5.1 through 5.5 or stock LuaJIT v1/v2.

    Captures require opt-in, and the caller supplies the upvalue values.
    Lua 5.1 stores the root capture bindings in the original parent's
    instructions. Captured 5.1 output includes synthetic root upvalue names
    for debug.setupvalue. All other output has no debug symbols.
    Structural and reference checks do not make arbitrary bytecode safe to execute.
    """
    return Extractor(data).extract(path, allow_captures=allow_captures)
