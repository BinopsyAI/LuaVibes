"""Static signature scan. A successful parse determines the exact byte boundary."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ..chunk import DEFAULT_LIMITS, Chunk, Limits, parse
from ..chunk.header import MAGIC
from ..errors import ChunkError, LuaError
from ..ir import check, check_owners, effects, owners
from ..jit import MAGIC as JIT_MAGIC
from ..opcodes import OpcodeTable, instructions
from . import elf, macho, pe
from .reader import Buffer, Source, mapped


@dataclass(frozen=True, slots=True)
class UnsupportedFormat:
    """A known leading signature with no verified bytecode layout."""

    format: str
    offset: int
    file_size: int

    def metadata(self) -> dict[str, object]:
        return {
            "status": "unsupported",
            "format": self.format,
            "container": "raw",
            "offset": self.offset,
            "file_size": self.file_size,
            "length": None,
            "version": None,
        }


def unsupported_format(source: Source) -> UnsupportedFormat | None:
    """Identify a leading marker without assigning the content a chunk boundary."""
    with mapped(source) as data:
        start = 0
        if data[:2] == b"#!":
            end = data.find(b"\n", 0, 4096)
            if end < 0:
                return None
            start = end + 1
        signature = b"\x1bFate/Z\x1b"
        if data[start : start + len(signature)] == signature:
            return UnsupportedFormat("Fate/Z", start, len(data))
    return None


@dataclass(frozen=True)
class Embedded:
    container: str
    architecture: str | None
    chunk: Chunk

    @property
    def version(self) -> str:
        return self.chunk.version

    @property
    def offset(self) -> int:
        return self.chunk.offset

    @property
    def length(self) -> int:
        return self.chunk.length

    @property
    def source(self) -> str | None:
        return self.chunk.source

    def metadata(self) -> dict[str, object]:
        h = self.chunk.header
        return dict(
            container=self.container,
            architecture=self.architecture,
            offset=self.offset,
            length=self.length,
            version=self.version,
            variant=h.variant,
            source=self.source,
            endian=h.endian,
            size_t=h.size_t,
            integer_size=h.integer_size,
            number_size=h.number_size,
            stripped=self.chunk.stripped,
        )


def identify(data: Buffer) -> tuple[str, list[tuple[int, int, str | None]]]:
    magic = bytes(data[:4])
    try:
        if magic == b"\x7fELF":
            return "ELF", [(0, len(data), elf.architecture(data))]
        if magic[:2] == b"MZ":
            return "PE", [(0, len(data), pe.architecture(data))]
        if magic in macho.THIN or magic in macho.FAT:
            return "Mach-O", list(macho.regions(data))
    except ValueError:
        # A raw input can also start with a coincidental or truncated magic.
        pass
    if magic.startswith(b"#!"):
        lf = data.find(b"\n", 0, min(len(data), 4096))
        if lf >= 0:
            magic = bytes(data[lf + 1 : lf + 5])
    kind = "Lua" if magic == MAGIC else "LuaJIT" if magic.startswith(JIT_MAGIC) else "raw"
    return kind, [(0, len(data), None)]


def validate_references(chunk: Chunk, table: OpcodeTable | None = None) -> None:
    if chunk.is_luau:
        from ..luau.disasm import listing

        if table is not None:
            raise LuaError("PUC-Lua opcode tables cannot decode Luau")
        listing(chunk)
        return
    if chunk.is_stack:
        if table is not None:
            raise LuaError("register opcode tables cannot decode a stack VM")
        return  # The stack reader resolves jumps, symbols and child references in one pass.
    if chunk.is_jit:
        from ..jit.opcodes import validate

        if table is not None:
            raise LuaError("PUC-Lua opcode tables cannot decode LuaJIT")
        validate(chunk)
        return
    for _, p in chunk.main.walk():
        code = list(instructions(p, chunk.version, table))
        for i in code:
            check(p, code, i, effects(p, code, i))
        check_owners(code, owners(p, code))


def scan(
    source: Source,
    *,
    version: str | int | None = None,
    table: OpcodeTable | None = None,
    limits: Limits = DEFAULT_LIMITS,
) -> Iterator[Embedded]:
    """Find all nonoverlapping chunks. Calling scan explicitly enables raw binary input."""
    if version == "luau":
        raise LuaError("Luau has no fixed signature, use load_luau with a known offset")
    with mapped(source) as data:
        kind, regions = identify(data)
        attempts = 0
        for start, end, arch in regions:
            pos = start
            while (pos := data.find(b"\x1bL", pos, end)) != -1:
                if not data[pos : pos + 4].startswith((MAGIC, JIT_MAGIC)):
                    pos += 2
                    continue
                attempts += 1
                if attempts > 100_000:
                    raise LuaError("too many Lua signature candidates")
                try:
                    chunk = parse(data, pos, end=end, version=version, limits=limits)
                    validate_references(chunk, table)
                except ChunkError:
                    if pos == 0 and kind in ("Lua", "LuaJIT"):
                        kind = "raw"
                    pos += 2
                    continue
                yield Embedded(kind, arch, chunk)
                pos += chunk.length
