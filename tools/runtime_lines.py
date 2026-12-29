"""Add synthetic root PC lines to a standalone dump for isolated line hooks."""

from __future__ import annotations

from dataclasses import replace

from runtime_extract import _frame, _JitSpans, _parse, _PucSpans, _validate

from luavibes import load
from luavibes.assembly.wire import variable
from luavibes.chunk.prototype import Chunk, Prototype
from luavibes.errors import ChunkError
from luavibes.jit.reader import STRIP


def _input_debug(chunk: Chunk) -> None:
    """Only accept the line-free layout emitted by the standalone extractor."""
    for _, p in chunk.main.walk():
        expected = (
            tuple(f"__synthetic_upvalue_{i + 1}".encode("ascii") for i in range(len(p.upvalues)))
            if p is chunk.main and chunk.version == "5.1"
            else (None,) * len(p.upvalues)
        )
        if (
            p.source is not None
            or p.lines
            or p.locals
            or tuple(u.name for u in p.upvalues) != expected
        ):
            raise ChunkError("expected a stripped standalone function from the extractor")


def _puc_lines(data: bytes, chunk: Chunk, parser: _PucSpans) -> bytes:
    root = chunk.main
    start = parser.debug_starts[root.code_offset]
    count = len(root.code)
    if chunk.version in {"5.4", "5.5"}:
        # Match the VM's ABSLINEINFO lookup stride. Anchoring every 128
        # instructions also avoids depending on the original linedefined value.
        deltas = bytearray(b"\x01" * count)
        anchors = range(0, count, 128)
        for pc in anchors:
            deltas[pc] = 0x80
        if chunk.version == "5.4":
            lines = variable("v54", count) + deltas + variable("v54", len(anchors))
            lines += b"".join(variable("v54", n) for pc in anchors for n in (pc, pc + 1))
            empty = b"\x80\x80"
        else:
            lines = variable("v55", count) + deltas + variable("v55", len(anchors))
            width = chunk.header.int_size or 4
            order = chunk.header.endian
            # The only 5.5 edits follow all instruction vectors. The absolute
            # line records themselves have an independent alignment constraint.
            lines += bytes(-(start + len(lines)) % width)
            lines += b"".join(n.to_bytes(width, order) for pc in anchors for n in (pc, pc + 1))
            empty = b"\x00\x00"
    else:
        width = chunk.header.int_size or 4
        order = chunk.header.endian
        lines = count.to_bytes(width, order) + b"".join(
            number.to_bytes(width, order) for number in range(1, count + 1)
        )
        empty = bytes(width)  # Zero line count.
    if data[start : start + len(empty)] != empty:
        raise ChunkError("expected the extractor's zero line counts")
    return data[:start] + lines + data[start + len(empty) :]


def _jit_debug(root: Prototype, chunk: Chunk) -> tuple[bytes, bytes]:
    count = len(root.code)
    span = count - 1
    width = 1 if span < 256 else 2 if span < 65536 else 4
    lines = b"".join(n.to_bytes(width, chunk.header.endian) for n in range(count))
    # LuaJIT stores one name per upvalue and a zero terminator for local names.
    payload = lines + bytes(len(root.upvalues) + 1)
    metadata = variable("uleb", len(payload)) + b"\x01" + variable("uleb", span)
    return metadata, payload


def _jit_lines(data: bytes, chunk: Chunk, parser: _JitSpans) -> bytes:
    flags = chunk.header.dump_flags
    if not flags & STRIP:
        raise ChunkError("expected the LuaJIT extractor's strip flag")
    root_offset = chunk.main.code_offset
    metadata, payload = _jit_debug(chunk.main, chunk)
    parts = [data[:4], variable("uleb", flags & ~STRIP), b"\x00"]
    for code_offset, span in parser.spans.items():
        prefix = data[span.start : code_offset]
        body = data[code_offset : span.end]
        # The global STRIP flag controls whether each record has a length.
        # Descendants receive only a zero debug length and retain their bytes.
        info, tail = (metadata, payload) if code_offset == root_offset else (b"\x00", b"")
        parts.extend(
            (
                variable("uleb", len(prefix) + len(info) + len(body) + len(tail)),
                prefix,
                info,
                body,
                tail,
            )
        )
    parts.append(b"\x00")
    return b"".join(parts)


def with_pc_lines(data: bytes) -> bytes:
    """Return an instrumented copy of a line-free standalone function dump.

    Lua 5.1 through 5.5 and stock LuaJIT v1/v2 are supported. The compact
    5.4 header is retained, so a stock 5.4 VM still needs a normalized header.
    Line events are observations by the VM. Some instructions, such as words
    consumed by another opcode, may never produce independent line events.
    The input stays available for uninstrumented comparisons.
    """
    chunk, parser = _parse(data)
    _input_debug(chunk)
    _validate(chunk)
    if isinstance(parser, _JitSpans):
        result = _jit_lines(data, chunk, parser)
    else:
        result = _puc_lines(data, chunk, parser)
    jit = chunk.is_jit
    instrumented = load(result)
    expected = replace(
        chunk.header,
        dump_flags=chunk.header.dump_flags & ~STRIP if jit else chunk.header.dump_flags,
        length=instrumented.header.length,
    )
    root = instrumented.main
    names = (b"",) * len(chunk.main.upvalues) if jit else tuple(u.name for u in chunk.main.upvalues)
    if (
        instrumented.length != len(result)
        or instrumented.header != expected
        or root.lines != list(range(1, len(chunk.main.code) + 1))
        or any(
            p.lines or any(u.name is not None for u in p.upvalues)
            for _, p in root.walk()
            if p is not root
        )
        or any(p.locals for _, p in root.walk())
        or _frame(root) != _frame(chunk.main)
        or tuple(u.name for u in root.upvalues) != names
    ):
        raise ChunkError("instrumented function failed round-trip verification")
    return result
