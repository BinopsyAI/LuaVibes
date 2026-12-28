from __future__ import annotations

import struct
from pathlib import Path

import pytest

from luavibes import scan
from luavibes.binary.extractor import identify
from luavibes.chunk.header import MAGIC


@pytest.mark.parametrize(
    "name,kind,arch",
    [
        ("sample.o", "ELF", "x86_64"),
        ("sample.so", "ELF", "x86_64"),
        ("sample.elf", "ELF", "x86_64"),
        ("sample.dll", "PE", "x86"),
        ("sample.exe", "PE", "x86_64"),
        ("sample.macho", "Mach-O", "x86_64"),
        ("sample.dylib", "Mach-O", "aarch64"),
    ],
)
def test_extraction(fixtures: Path, name: str, kind: str, arch: str) -> None:
    path = fixtures / "containers" / name
    data = path.read_bytes()
    assert data.count(MAGIC) == 3
    results = list(scan(path))
    assert len(results) == 2
    assert all(r.container == kind and r.architecture == arch for r in results)
    assert [r.version for r in results] == ["5.3", "5.5"]
    for r, expected in zip(results, ["mips64-5.3-debug.luac", "armv7-5.5-strip.luac"], strict=True):
        assert data[r.offset : r.offset + r.length] == (fixtures / "chunks" / expected).read_bytes()


def test_universal(fixtures: Path) -> None:
    results = list(scan(fixtures / "containers/universal.macho"))
    assert [r.architecture for r in results] == ["x86_64"] * 2 + ["aarch64"] * 2
    assert results[0].chunk.header.endian == "big"
    assert results[1].chunk.header.endian == "little"
    assert results[2].offset > 0x8000


@pytest.mark.parametrize("fmt", ["<", ">"])
def test_fat64_slice_limit(binary: bytes, fmt: str) -> None:
    header = struct.pack(fmt + "II", 0xCAFEBABF, 1)

    def image(size: int) -> bytes:
        return header + struct.pack(fmt + "IIQQII", 0x100000C, 0, 40, size, 0, 0) + binary

    assert len(list(scan(image(len(binary))))) == 1
    assert not list(scan(image(len(binary) - 1)))


def test_raw_and_false_signatures(binary: bytes) -> None:
    false = MAGIC + b"\x51\x02" + binary[:65]
    blob = false + binary + b"\0\x01\x00" + binary
    matches = list(scan(blob))
    assert [m.offset for m in matches] == [len(false), len(false) + len(binary) + 3]
    assert all(m.length == len(binary) and m.container == "raw" for m in matches)
    assert not list(scan(MAGIC + b"\x11\x22" + binary[:-1]))
    assert not list(scan(b""))
    assert identify(b"MZ")[0] == "raw"
    assert identify(b"\x7fELF")[0] == "raw"
