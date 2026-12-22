#!/usr/bin/env python3
"""Build tiny native test containers. Requires GCC, Clang, LLD and the ABI corpus."""

from __future__ import annotations

import struct
import subprocess
import tempfile
from pathlib import Path

from targets import ROOT

FIXTURES = ROOT / "tests/fixtures"
OUT = FIXTURES / "containers"


def run(*cmd: str | Path) -> None:
    subprocess.run(cmd, check=True)


def array(name: str, data: bytes) -> str:
    return f"const unsigned char {name}[] = {{" + ",".join(map(str, data)) + "};\n"


def universal(images: list[tuple[int, int, bytes]]) -> bytes:
    table = bytearray(struct.pack(">II", 0xCAFEBABE, len(images)))
    offset = 0x4000
    slices = bytearray()
    for cpu, subtype, image in images:
        table.extend(struct.pack(">IIIII", cpu, subtype, offset, len(image), 14))
        slices.extend(image)
        slices.extend(b"\0" * (-len(image) % 0x4000))
        offset = 0x4000 + len(slices)
    return bytes(table).ljust(0x4000, b"\0") + slices


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = FIXTURES / "chunks"
    with tempfile.TemporaryDirectory() as td:
        source = Path(td) / "demo.c"
        source.write_text(
            array("false_signature", b"\x1bLua\x55\x01")
            + array("first", (chunks / "mips64-5.3-debug.luac").read_bytes())
            + array("second", (chunks / "armv7-5.5-strip.luac").read_bytes())
            + "int main(void) { return 0; }\n"
        )
        obj = OUT / "sample.o"
        run("gcc", "-fPIC", "-c", "-o", obj, source)
        run("gcc", "-o", OUT / "sample.elf", obj)
        run("gcc", "-shared", "-o", OUT / "sample.so", obj)
        for arch, fmt in (("x86_64", "exe"), ("i686", "dll")):
            coff = Path(td) / "demo.obj"
            run("clang", "--target=" + arch + "-pc-windows-msvc", "-c", source, "-o", coff)
            args = ["/entry:main", "/subsystem:console"] if fmt == "exe" else ["/dll", "/noentry"]
            run(
                "lld-link",
                "/nodefaultlib",
                "/timestamp:0",
                "/noimplib",
                *args,
                coff,
                "/out:" + str(OUT / f"sample.{fmt}"),
            )
        images = []
        for cpu, subtype, arch, fmt in [
            (0x1000007, 3, "x86_64", "macho"),
            (0x100000C, 0, "arm64", "dylib"),
        ]:
            mach = Path(td) / "demo.o"
            out = OUT / ("sample." + fmt)
            run("clang", "--target=" + arch + "-apple-macos11", "-c", source, "-o", mach)
            flags = (
                ["-e", "_main"] if fmt == "macho" else ["-dylib", "-install_name", "sample.dylib"]
            )
            run(
                "ld64.lld",
                "-arch",
                arch,
                "-platform_version",
                "macos",
                "11.0",
                "11.0",
                "-no_uuid",
                "-no_adhoc_codesign",
                *flags,
                "-o",
                out,
                mach,
            )
            images.append((cpu, subtype, out.read_bytes()))
        (OUT / "universal.macho").write_bytes(universal(images))
    for path in OUT.iterdir():
        path.chmod(0o644)


if __name__ == "__main__":
    main()
