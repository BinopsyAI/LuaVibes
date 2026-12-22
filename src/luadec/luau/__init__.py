"""Explicit reader for the separate Luau serialization format."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from ..chunk.prototype import Chunk, Prototype


@dataclass(slots=True)
class LuauPrototype(Prototype):
    index: int = 0
    proto_flags: int = 0
    debug_name: bytes | None = None
    type_info: bytes = b""
    registers: list[int] = field(default_factory=list)
    special: dict[int, dict[str, Any]] = field(default_factory=dict)
    feedback: list[tuple[int, int]] = field(default_factory=list)
    cost: int | None = None
    # Inlining can leave prototypes in the file which have no remaining
    # lexical parent. A traversal must still account for every record once.
    extras: list[LuauPrototype] = field(default_factory=list, repr=False)

    def walk(self, path: str = "main") -> Iterator[tuple[str, Prototype]]:
        seen = set()
        todo: list[tuple[str, Prototype]] = [(f"proto{x.index}", x) for x in self.extras]
        todo.append((path, self))
        while todo:
            key, p = todo.pop()
            if id(p) in seen:
                continue
            seen.add(id(p))
            yield key, p
            for j in range(len(p.children) - 1, -1, -1):
                todo.append((f"{key}.{j}", p.children[j]))


@dataclass(slots=True)
class LuauChunk(Chunk):
    revision: int = 0
    type_version: int = 0
    strings: list[bytes] = field(default_factory=list)
    userdata: dict[int, bytes] = field(default_factory=dict)
    prototypes: list[LuauPrototype] = field(default_factory=list)
