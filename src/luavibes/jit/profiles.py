"""Optional reference writers for the LuaJIT 2.1 dump format."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Writer:
    name: str
    version: str
    revision: str
    sha256: str
    default_fr2: bool

    def variant(self, fr2: bool) -> str:
        return self.name + ("-fr2" if fr2 else "-fr1")

    def flags(self, fr2: bool) -> str:
        if fr2 == self.default_fr2:
            return ""
        return "-DLUAJIT_ENABLE_GC64" if fr2 else "-DLUAJIT_DISABLE_GC64"

    def matches(self, record: dict[str, object], fr2: bool) -> bool:
        version = record.get("version")
        return (
            isinstance(version, str)
            and version.partition(" -- ")[0] == "LuaJIT " + self.version
            and record.get("inputs") == {self.name: self.sha256}
            and record.get("flags") == self.flags(fr2)
        )


# Both precede the change that serializes reserved nil-valued keys.
# The January writer also understands deterministic string.dump output.
HISTORY = (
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
