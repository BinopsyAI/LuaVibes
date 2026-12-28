"""Reversible text listings. Code is assembled from operands, never executed."""

from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import field as member

from ..binary.extractor import validate_references
from ..binary.reader import Buffer, Source, mapped
from ..chunk import DEFAULT_LIMITS, Chunk, Limits, load, parse
from ..chunk.header import VERSIONS
from ..disassembler import listing
from ..errors import LuaError
from ..jit.opcodes import NAMES as JIT
from ..opcodes import TABLES, OpcodeTable
from ..stack.versions import STACK_VERSIONS
from .code import Codec
from .wire import field, gaps, metadata, number, sections

__all__ = ["assemble", "assembly"]

# Keep version-one listings written before the rename readable.
_DIRECTIVE = ".luavibes"
_DIRECTIVES = (_DIRECTIVE, ".luadec")
_HEADER = re.compile(
    rb"(?:\xef\xbb\xbf)?\s*(?:;[^\r\n]*[\r\n]\s*)*(?:"
    + b"|".join(re.escape(cmd.encode("ascii")) for cmd in _DIRECTIVES)
    + rb")[ \t]+1[ \t]+"
)


def has_assembly_header(data: Buffer) -> bool:
    """Recognize a version-one declaration without copying the mapped file."""
    return _HEADER.match(data) is not None


def _codec(header: list[str], mapping: list[str]) -> Codec:
    if len(header) != 5 or header[0] not in _DIRECTIVES or header[1] != "1":
        raise LuaError("expected .luavibes 1 VERSION ENDIAN WIDTH")
    version = header[2].replace("LuaJIT-", "LuaJIT ").replace("Luau-", "Luau ")
    order = header[3]
    width = number(header[4])
    if order not in ("little", "big") or width not in (1, 4, 8):
        raise LuaError("invalid byte order or word size")
    if (
        version not in TABLES
        and version not in JIT
        and version not in STACK_VERSIONS.values()
        and version not in ("2.5", "3.0")
        and not re.fullmatch(r"Luau (?:[1-9]|1[0-4]|100)", version)
    ):
        raise LuaError(f"unknown assembly version {version!r}")
    table = TABLES.get(version)
    if mapping:
        if not table:
            raise LuaError("opcode mappings require PUC-Lua 5.x")
        table = OpcodeTable.from_text("\n".join(["VERSION " + version, *mapping]))
        if table.version != version:
            raise LuaError("conflicting opcode table version")
    return Codec(version, "little" if order == "little" else "big", width, table, bool(mapping))


def _preamble(chunk: Chunk, table: OpcodeTable | None) -> tuple[Codec, list[str]]:
    header = [
        _DIRECTIVE,
        "1",
        chunk.version.replace(" ", "-"),
        chunk.header.endian,
        str(chunk.header.instruction_size),
    ]
    directives = []
    if table is not None:
        if chunk.version != table.version:
            raise LuaError("wrong opcode table version")
        directives = [
            f"OPBITS {table.opbits}",
            f"ABITS {table.abits}",
            f"BBITS {table.bbits}",
            f"CBITS {table.cbits}",
            f"HASKFLAG {int(table.has_k)}",
        ]
        for k, (name, mode) in sorted(table.entries.items()):
            if not re.fullmatch("[A-Z0-9_]+", name):
                raise LuaError("invalid mnemonic for assembly")
            directives.append(f"{k} {name} {mode}")
    return _codec(header, directives), [" ".join(header), *(".op " + s for s in directives)]


def render(
    data: Buffer, chunk: Chunk, table: OpcodeTable | None = None, limits: Limits = DEFAULT_LIMITS
) -> str:
    codec, lines = _preamble(chunk, table)
    by_path = {f["path"]: f for f in listing(chunk, table)["functions"]}
    pos = chunk.offset + chunk.header.length
    if not chunk.is_jit and not chunk.is_luau:
        tag = data[chunk.offset + 4]
        if VERSIONS.get(tag, STACK_VERSIONS.get(tag)) != chunk.version:
            lines.append(f".override {tag:#04x}")
    lines.append(f".header {data[chunk.offset : pos].hex()}")
    wire = iter(metadata(data, chunk, limits))
    element = next(wire, None)

    def metadata_to(stop: int) -> None:
        nonlocal pos, element
        while element and element[0] < stop:
            start, end, field_text = element
            if start < pos or end > stop:
                raise LuaError("overlapping assembly fields")
            lines.extend(gaps(data, pos, start))
            lines.append(field_text)
            pos = end
            element = next(wire, None)
        lines.extend(gaps(data, pos, stop))
        pos = stop

    for start, end, path, p in sections(chunk):
        metadata_to(start)
        lines.extend(
            ["", f".code {path} ; {len(p.code)} words, {p.params} parameters, {p.stack} slots"]
        )
        for row in by_path[path]["instructions"]:
            code = codec.decode_text(p, row)
            note = row["comment"].replace("\r", " ").replace("\n", " ")
            line = str(row["line"] or "-")
            lines.append(f"  {row['pc']}: {code}  ; {row['offset']:#x} [{line}] {note}".rstrip())
        lines.append(".end")
        pos = end
    metadata_to(chunk.offset + chunk.length)
    return "\n".join(lines)


def assembly(
    source: Source,
    offset: int = 0,
    *,
    version: str | int | None = None,
    table: OpcodeTable | None = None,
    limits: Limits = DEFAULT_LIMITS,
) -> str:
    """Serialize exactly one parsed chunk, excluding a container or shebang."""
    with mapped(source) as data:
        chunk = parse(data, offset, version=version, limits=limits)
        return render(data, chunk, table, limits)


@dataclass
class _Section:
    path: str
    positions: list[tuple[int, str]] = member(default_factory=list)


@dataclass
class _Assembler:
    limits: Limits
    data: bytearray = member(default_factory=bytearray)
    profile: list[str] = member(default_factory=list)
    mapping: list[str] = member(default_factory=list)
    codec: Codec | None = None
    header_size: int = 0
    override: int | None = None
    code: list[_Section] = member(default_factory=list)
    current: _Section | None = None
    words: int = 0

    def line(self, text: str) -> None:
        tokens = text.partition(";")[0].split()
        if not tokens:
            return
        cmd, *rest = tokens
        if not self.profile:
            if cmd not in _DIRECTIVES:
                raise LuaError("missing .luavibes declaration")
            self.profile = tokens
        elif self.codec is None:
            if cmd == ".op":
                self.mapping.append(" ".join(rest))
            elif cmd == ".override" and len(rest) == 1 and self.override is None:
                self.override = number(rest[0])
            elif cmd == ".header" and len(rest) == 1:
                self.codec = _codec(self.profile, self.mapping)
                self.data.extend(field("header", rest[0]))
                self.header_size = len(self.data)
            else:
                raise LuaError("expected .header or .op")
        elif self.current is not None:
            if tokens == [".end"]:
                if not self.current.positions:
                    raise LuaError("empty instruction section")
                self.current = None
                return
            pc = len(self.current.positions) + 1
            if cmd != f"{pc}:" or not rest:
                raise LuaError(f"expected instruction {pc}:")
            self.words += 1
            if self.words > self.limits.items:
                raise LuaError("instruction limit exceeded")
            name = rest[0]
            self.current.positions.append((len(self.data), name.partition("@")[0]))
            self.data.extend(self.codec.encode(name, rest[1:], pc))
        elif cmd == ".code" and len(rest) == 1:
            if len(self.code) >= self.limits.prototypes:
                raise LuaError("prototype limit exceeded")
            self.current = _Section(rest[0])
            self.code.append(self.current)
        elif cmd.startswith(".") and cmd not in (".header", ".op") and len(rest) == 1:
            self.data.extend(field(cmd[1:], rest[0]))
        else:
            raise LuaError(f"unexpected assembly directive {cmd!r}")

    def finish(self) -> bytes:
        if not self.codec or not self.code or self.current is not None:
            raise LuaError("incomplete assembly, expected a header and closed .code sections")
        codec = self.codec
        override = "luau" if codec.version.startswith("Luau ") else None
        if self.override is not None:
            if (
                codec.version in JIT
                or override is not None
                or len(self.data) < 5
                or self.data[4] != self.override
            ):
                raise LuaError("header version override disagrees with original tag")
            override = codec.version
        chunk = load(self.data, version=override, limits=self.limits)
        if (
            chunk.offset
            or chunk.length != len(self.data)
            or self.header_size != chunk.header.length
            or codec.version != chunk.version
            or codec.order != chunk.header.endian
            or codec.width != chunk.header.instruction_size
        ):
            raise LuaError("assembled chunk layout or length differs from the declaration")
        if len(self.code) != sum(1 for _ in chunk.main.walk()):
            raise LuaError("wrong number of instruction sections")
        validate_references(chunk, codec.table)
        docs = {f["path"]: f["instructions"] for f in listing(chunk, codec.table)["functions"]}
        for part, (_, _, path, _) in zip(self.code, sections(chunk), strict=True):
            rows = docs[path]
            if path != part.path or len(rows) != len(part.positions):
                raise LuaError(f"wrong function path or instruction count at {part.path}")
            for row, (position, name) in zip(rows, part.positions, strict=True):
                actual = "WORD" if row["name"].startswith("UNKNOWN_") else row["name"]
                if row["offset"] != position or name != actual:
                    raise LuaError(
                        f"assembly section {path} PC {row['pc']} does not match decoded layout"
                    )
        return bytes(self.data)


def assemble(text: str | bytes, *, limits: Limits = DEFAULT_LIMITS) -> bytes:
    """Assemble a LuaVibes listing, checking the resulting chunk statically."""
    if isinstance(text, bytes):
        try:
            text = text.decode("utf-8-sig")
        except UnicodeError as exc:
            raise LuaError("expected UTF-8 LuaVibes assembly") from exc
    builder = _Assembler(limits)
    for line, body in enumerate(text.splitlines(), 1):
        try:
            builder.line(body)
        except (ValueError, OverflowError) as exc:
            raise LuaError(f"assembly line {line}: {exc}") from exc
    return builder.finish()
