"""Chunk model and common wire-format primitives. Strings are lossless bytes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TypeAlias

from ..binary.reader import Reader
from .header import Header

Constant: TypeAlias = bool | int | float | bytes | None


@dataclass(slots=True)
class Local:
    name: bytes
    start: int
    end: int


@dataclass(slots=True)
class Upvalue:
    instack: bool | None = None
    index: int | None = None
    kind: int = 0
    name: bytes | None = None


@dataclass(frozen=True, slots=True)
class TableHint:
    """LuaJIT allocation evidence retained only in the normalized frame."""

    capacity: int
    previous_object_pc: int = -1
    next_object_pc: int = -1
    hash_bits: int = 0
    # Revision 1 records occupied hash keys even when their value is nil.
    dump_nil_keys: bool = False


@dataclass(frozen=True, slots=True)
class IteratorInput:
    """A local or upvalue used for the first expression of a LuaJIT generic for."""

    pc: int
    instack: bool
    index: int
    specialized: bool
    called: bool = False


@dataclass(slots=True)
class Prototype:
    source: bytes | None
    line_defined: int
    last_line: int
    params: int
    flags: int
    stack: int
    code: list[int] = field(default_factory=list)
    constants: list[Constant] = field(default_factory=list)
    upvalues: list[Upvalue] = field(default_factory=list)
    children: list[Prototype] = field(default_factory=list)
    lines: list[int] = field(default_factory=list)
    locals: list[Local] = field(default_factory=list)
    code_offset: int = 0
    # Optional layout facts for normalized instruction streams. Raw PUC-Lua
    # prototypes use contiguous arguments and inline table initializers.
    call_gap: int = 0
    list_offsets: dict[int, int] = field(default_factory=dict)
    jit_tables: dict[int, TableHint] = field(default_factory=dict)
    # Native LuaJIT PC to original GC slot, preserving compiler allocation order.
    jit_gc_slots: dict[int, int] = field(default_factory=dict)
    # A branch records the first free stack slot even when its lowered
    # 5.1 jump only needs the destination.
    jit_jump_bases: dict[int, int] = field(default_factory=dict)
    templates: dict[int, list[tuple[Constant, Constant]]] = field(default_factory=dict)
    extended_literals: dict[int, str] = field(default_factory=dict)

    # Normalized Luau records have explicit local registers, a non-contiguous
    # SETLIST source, and value captures as well as shared bindings.
    local_registers: list[int] = field(default_factory=list)
    list_starts: dict[int, int] = field(default_factory=dict)
    value_captures: dict[int, set[int]] = field(default_factory=dict)
    # Repeated Luau DUPCLOSURE sites refer to the same closure constant.
    # Map its normalized child index to its first use.
    duplicate_sites: set[int] = field(default_factory=set)
    shared_closures: dict[int, int] = field(default_factory=dict)
    import_pcs: set[int] = field(default_factory=set)
    loop_layout: tuple[int, int, int, int] | None = None

    # A historical stack frame is normalized as numbered stack slots.
    # Map flushes have embedded keys (2.4/2.5) or alternating key/value slots.
    stack_version: str | None = None
    map_keys: dict[int, tuple[int, ...]] = field(default_factory=dict)
    unreachable_children: dict[int, int] = field(default_factory=dict)

    native_id: int | None = None
    # Original dump PC for each instruction produced by lowering.
    native_pcs: list[int] = field(default_factory=list)
    native_copies: dict[int, int] = field(default_factory=dict)
    # Native return PCs immediately preceded by a fused LuaJIT UCLO.
    terminal_closes: set[int] = field(default_factory=set)
    # A LuaJIT trace marker has no executable instruction in the lowered IR.
    # Several nested loops may begin before the same lowered instruction.
    loop_hints: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    jit_iterator_inputs: list[IteratorInput] = field(default_factory=list)

    def variadic(self, version: str) -> bool:
        # 5.3.2 and 5.3.3 split declared-but-unused (...) from a
        # VARARG that is actually read. 5.5 distinguishes named varargs.
        if version in ("5.3", "5.5"):
            return bool(self.flags & 3)
        if version == "5.1" or version.startswith("LuaJIT"):
            return bool(self.flags & 2)
        return bool(self.flags & 1)

    def walk(self, path: str = "main") -> Iterator[tuple[str, Prototype]]:
        yield path, self
        for i, child in enumerate(self.children):
            yield from child.walk(f"{path}.{i}")


@dataclass(frozen=True, slots=True)
class SymbolInfo:
    kind: str
    reference_sha256: str | None
    original_stripped: bool
    local_count: int
    upvalue_count: int
    line_functions: tuple[str, ...]
    missing_lines: tuple[str, ...]


@dataclass(slots=True)
class Chunk:
    header: Header
    main: Prototype
    offset: int
    length: int
    sha256: str | None = field(default=None, compare=False)
    symbols: SymbolInfo | None = field(default=None, compare=False)

    @property
    def version(self) -> str:
        return self.header.version

    @property
    def is_jit(self) -> bool:
        return self.header.variant.startswith("luajit-")

    @property
    def is_stack(self) -> bool:
        return self.header.variant.startswith("stack")

    @property
    def is_luau(self) -> bool:
        return self.header.variant == "luau"

    @property
    def inspection_only(self) -> bool:
        return self.is_luau and self.version == "Luau 100"

    @property
    def source(self) -> str | None:
        return self.main.source.decode("utf-8", "backslashreplace") if self.main.source else None

    @property
    def stripped(self) -> bool:
        if self.symbols is not None:
            return self.symbols.original_stripped
        return all(
            not (p.lines or p.locals or any(u.name for u in p.upvalues))
            for _, p in self.main.walk()
        )


@dataclass(frozen=True)
class Limits:
    depth: int = 100
    items: int = 2_000_000
    prototypes: int = 20_000
    strings: int = 64 * 1024 * 1024


DEFAULT_LIMITS = Limits()


class Parser:
    """Subclasses specify the exact order of version-dependent records."""

    def __init__(self, r: Reader, header: Header, limits: Limits):
        self.r = r
        self.h = header
        self.limits = limits
        self.items = limits.items
        self.string_budget = limits.strings
        self.prototypes = limits.prototypes
        self.strings: list[bytes] = []

    def integer(self) -> int:
        n = self.r.uint(self.h.int_size or 4, signed=True)
        if n < 0:
            self.r.fail("negative int in prototype")
        return n

    def count(self, name: str, width: int = 1, limit: int | None = None) -> int:
        n = self.integer()
        if n > self.items or (limit is not None and n > limit):
            self.r.fail(f"excessive {name} count {n}")
        self.r.require(n * width)
        self.items -= n
        return n

    def string_bytes(self, length: int, *, terminated: bool) -> bytes:
        self.string_budget -= length
        if self.string_budget < 0:
            self.r.fail("string byte limit exceeded")
        value = self.r.take(length)
        if terminated:
            self.r.expect(b"\0", "string terminator")
        return value

    def string(self) -> bytes | None:
        n = self.r.uint(self.h.size_t or 4)
        return self.string_bytes(n - 1, terminated=True) if n else None

    def required_string(self) -> bytes:
        value = self.string()
        if value is None:
            self.r.fail("null string in constant or local")
        return value

    def constant(self) -> Constant:
        tag = self.r.byte()
        if tag == 0:
            return None
        if tag == 9 and self.h.version == "5.1" and self.h.integer_size is not None:
            return self.lua_integer()
        if tag == 1:
            return self.r.flag() if self.h.version < "5.4" else False
        if tag == 17 and self.h.version >= "5.4":
            return True
        if tag == 4 or (tag == 20 and self.h.version >= "5.3"):
            return self.required_string()
        if tag == (19 if self.h.version >= "5.4" else 3):
            if self.h.integral:
                return self.r.uint(self.h.number_size, signed=True)
            return self.r.number(self.h.number_size)
        if self.h.version >= "5.3" and tag == (19 if self.h.version == "5.3" else 3):
            return self.lua_integer()
        self.r.fail(f"unknown constant tag {tag:#x}")

    def lua_integer(self) -> int:
        return self.r.uint(self.h.integer_size or 8, signed=True)

    def lines(self, proto: Prototype) -> list[int]:
        n = self.count("line", self.h.int_size or 4, len(proto.code))
        return [self.integer() for _ in range(n)]

    def debug(self, p: Prototype) -> None:
        p.lines = self.lines(p)
        if p.lines and len(p.lines) != len(p.code):
            self.r.fail("line count does not match instruction count")
        for _ in range(self.count("local", 3)):
            local = Local(self.required_string(), self.integer(), self.integer())
            if not 0 <= local.start <= local.end <= len(p.code):
                self.r.fail("invalid local lifetime")
            p.locals.append(local)
        names = self.count("upvalue name", limit=len(p.upvalues))
        for i in range(names):
            p.upvalues[i].name = self.string()

    def upvalues(self) -> list[Upvalue]:
        modern = self.h.version >= "5.4"
        n = self.count("upvalue", 3 if modern else 2, 255)
        return [
            Upvalue(self.r.flag(), self.r.byte(), self.r.byte() if modern else 0) for _ in range(n)
        ]

    def children(self, p: Prototype, depth: int) -> list[Prototype]:
        return [self.function(p.source, depth + 1) for _ in range(self.count("prototype", 8))]

    def body(self, p: Prototype, depth: int) -> None:
        p.upvalues = self.upvalues()
        p.children = self.children(p, depth)

    def function(self, parent: bytes | None, depth: int = 0) -> Prototype:
        self.prototypes -= 1
        if self.prototypes < 0 or depth > self.limits.depth:
            self.r.fail("function count or recursion limit exceeded")
        v, r = self.h.version, self.r
        source = self.string() if v in ("5.1", "5.3", "5.4") else None
        first, last = self.integer(), self.integer()
        nup = r.byte() if v == "5.1" else 0
        p = Prototype(
            parent if source is None else source, first, last, r.byte(), r.byte(), r.byte()
        )
        if not p.stack or p.params > p.stack:
            r.fail("invalid register stack size")
        p.upvalues = [Upvalue() for _ in range(nup)]
        n = self.count("instruction", 4)
        if not n:
            r.fail("empty instruction stream")
        if v == "5.5":
            r.align(self.h.instruction_size)
        p.code_offset = r.pos
        p.code = [r.uint(4) for _ in range(n)]
        p.constants = [self.constant() for _ in range(self.count("constant"))]
        self.body(p, depth)
        for child in p.children:
            for uv in child.upvalues:
                if uv.index is not None and uv.index >= (
                    p.stack if uv.instack else len(p.upvalues)
                ):
                    r.fail(f"invalid child upvalue reference {uv.index}")
        self.debug(p)
        return p
