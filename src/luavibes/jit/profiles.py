"""Optional LuaJIT reference writers grouped by dump revision."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Writer:
    name: str
    version: str
    revision: str
    sha256: str
    default_fr2: bool
    dump_revision: int = 2

    @property
    def frame_modes(self) -> tuple[bool, ...]:
        return (False, True) if self.dump_revision == 2 else (False,)

    @property
    def lua_version(self) -> str:
        return "LuaJIT 2.0" if self.dump_revision == 1 else "LuaJIT 2.1"

    def variant(self, fr2: bool) -> str:
        if fr2 not in self.frame_modes:
            raise ValueError("LuaJIT dump revision 1 has no FR2 encoding")
        return self.name + ("-fr2" if fr2 else "-fr1")

    def flags(self, fr2: bool) -> str:
        if fr2 == self.default_fr2:
            return ""
        return "-DLUAJIT_ENABLE_GC64" if fr2 else "-DLUAJIT_DISABLE_GC64"

    def matches(self, record: Mapping[str, object], fr2: bool) -> bool:
        version = record.get("version")
        return (
            isinstance(version, str)
            and version.partition(" -- ")[0] == "LuaJIT " + self.version
            and record.get("inputs") == {self.name: self.sha256}
            and record.get("flags") == self.flags(fr2)
        )


# These writers precede the change that saves reserved nil-valued keys.
# The January writer also understands deterministic string.dump output.
HISTORY = (
    Writer(
        "luajit-2.0-2024-01",
        "2.0.1706707763",
        "14987af80ab583514f19ef36d1023655324fc757",
        "9922e67bfddb02fb218a27d3228855d774dabce7957e10b2eb9c074d8a52ed93",
        False,
        dump_revision=1,
    ),
    Writer(
        "luajit-2024-01",
        "2.1.1706707900",
        "5e5d542c9970c4e55235930e7f9b7b9b4e022531",
        "6405c87deb9de5544d0308daba43ef87030c8084d40684237eb382c0d2e361ad",
        True,
    ),
    Writer(
        "luajit-beta3",
        "2.1.0-beta3",
        "8271c643c21d1b2f344e339f559f2de6f3663191",
        "8161e7ad616da16e057b4a73b15f503dd6a474da4fcefd5f889468a580d87573",
        False,
    ),
)
