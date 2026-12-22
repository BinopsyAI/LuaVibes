"""ELF identity, including relocatable objects and sectionless images."""

from ..errors import ChunkError
from .reader import Buffer, Reader

MACHINES = {
    3: "x86",
    8: "mips",
    20: "ppc",
    21: "ppc64",
    22: "s390",
    40: "arm",
    43: "sparc64",
    62: "x86_64",
    183: "aarch64",
    243: "riscv",
}


def architecture(data: Buffer) -> str:
    r = Reader(data)
    r.expect(b"\x7fELF", "ELF magic")
    size, encoding = r.byte(), r.byte()
    if size not in (1, 2) or encoding not in (1, 2):
        r.fail("invalid ELF identity")
    r.order = "little" if encoding == 1 else "big"
    r.take(12)
    machine = r.uint(2)
    if machine == 0:
        raise ChunkError("ELF has no CPU type")
    if machine == 8:
        return "mips64" if size == 2 else "mips"
    if machine == 243:
        return "riscv64" if size == 2 else "riscv32"
    if machine == 21 and encoding == 1:
        return "ppc64le"
    return MACHINES.get(machine, f"elf-{machine}")
