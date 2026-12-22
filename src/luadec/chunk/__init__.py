"""Parse a single chunk without executing it or consuming adjacent data."""

from __future__ import annotations

import hashlib

from ..binary.reader import Buffer, Reader, Source, mapped
from ..jit import MAGIC as JIT_MAGIC
from .header import MAGIC, read_header
from .lua50 import Lua50
from .lua51 import Lua51
from .lua52 import Lua52
from .lua53 import Lua53
from .lua54 import Lua54
from .lua55 import Lua55
from .prototype import DEFAULT_LIMITS, Chunk, Limits, Parser

PARSERS: dict[str, type[Parser]] = {
    "5.0": Lua50,
    "5.1": Lua51,
    "5.2": Lua52,
    "5.3": Lua53,
    "5.4": Lua54,
    "5.5": Lua55,
}


def parse(
    data: Buffer,
    offset: int = 0,
    *,
    end: int | None = None,
    version: str | int | None = None,
    limits: Limits = DEFAULT_LIMITS,
) -> Chunk:
    r = Reader(data, offset, end)
    if data[offset : offset + 2] == b"#!":
        lf = data.find(b"\n", offset, min(r.end, offset + 4096))
        if lf >= 0 and data[lf + 1 : lf + 5].startswith((MAGIC, JIT_MAGIC)):
            r = Reader(data, lf + 1, r.end)
    chunk = _read(r, version, limits)
    # Bind external metadata to this exact dump, excluding container bytes.
    with memoryview(data)[chunk.offset : chunk.offset + chunk.length] as raw:
        chunk.sha256 = hashlib.sha256(raw).hexdigest()
    return chunk


def _read(r: Reader, version: str | int | None, limits: Limits) -> Chunk:
    """Parse using an ordinary reader or a reader that tracks wire fields."""
    data = r.data
    if version == "luau":
        from ..luau.reader import LuauReader

        chunk: Chunk = LuauReader(r, limits).read()
    elif data[r.start : r.start + 3] == JIT_MAGIC:
        from ..jit.reader import DumpReader

        if version is not None:
            r.fail("PUC-Lua version override does not apply to LuaJIT")
        chunk = DumpReader(r, limits).read()
    else:
        header = read_header(r, version)
        if header.variant.startswith("stack"):
            from ..stack.reader import StackReader

            chunk = StackReader(r, header, limits).read()
        else:
            main = PARSERS[header.version](r, header, limits).function(None)
            if header.main_upvalues is not None and header.main_upvalues != len(main.upvalues):
                r.fail("main upvalue count mismatch")
            chunk = Chunk(header, main, r.start, r.pos - r.start)
    return chunk


def load_luau(source: Source, offset: int = 0, *, limits: Limits = DEFAULT_LIMITS) -> Chunk:
    """Read an explicitly identified, standalone Luau bytecode stream."""
    return load(source, offset, version="luau", limits=limits)


def load(
    source: Source,
    offset: int = 0,
    *,
    version: str | int | None = None,
    limits: Limits = DEFAULT_LIMITS,
) -> Chunk:
    with mapped(source) as data:
        return parse(data, offset, version=version, limits=limits)
