"""PE/COFF machine detection for executables and DLLs."""

from .reader import Buffer, Reader

MACHINES = {
    0x14C: "x86",
    0x8664: "x86_64",
    0x1C0: "arm",
    0x1C4: "armv7",
    0xAA64: "aarch64",
    0x200: "ia64",
    0x5064: "riscv64",
    0x1F0: "ppc",
}


def architecture(data: Buffer) -> str:
    offset = Reader(data, 0x3C).uint(4)
    if offset < 0x40:
        raise ValueError("PE header overlaps DOS header")
    r = Reader(data, offset)
    r.expect(b"PE\0\0", "PE signature")
    machine = r.uint(2)
    return MACHINES.get(machine, f"pe-{machine:#x}")
