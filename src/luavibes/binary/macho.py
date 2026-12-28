"""Mach-O thin and universal (fat_arch and fat_arch_64) slice boundaries."""

from itertools import pairwise

from .reader import Buffer, ByteOrder, Reader

THIN: dict[bytes, ByteOrder] = {
    bytes.fromhex("feedface"): "big",
    bytes.fromhex("cefaedfe"): "little",
    bytes.fromhex("feedfacf"): "big",
    bytes.fromhex("cffaedfe"): "little",
}
FAT: dict[bytes, tuple[ByteOrder, int]] = {
    bytes.fromhex("cafebabe"): ("big", 4),
    bytes.fromhex("bebafeca"): ("little", 4),
    bytes.fromhex("cafebabf"): ("big", 8),
    bytes.fromhex("bfbafeca"): ("little", 8),
}
CPUS = {
    7: "x86",
    0x1000007: "x86_64",
    12: "arm",
    0x100000C: "aarch64",
    18: "ppc",
    0x1000012: "ppc64",
}


def regions(data: Buffer) -> list[tuple[int, int, str]]:
    r = Reader(data)
    magic = r.take(4)
    if magic in THIN:
        r.order = THIN[magic]
        cpu = r.uint(4)
        return [(0, len(data), CPUS.get(cpu, f"macho-{cpu:#x}"))]
    r.order, width = FAT[magic]
    count = r.uint(4)
    if count > 4096 or not count:
        r.fail("invalid Mach-O architecture count")
    table_end = 8 + count * (20 if width == 4 else 32)
    r.require(table_end - 8)
    slices = []
    for _ in range(count):
        cpu = r.uint(4)
        r.take(4)
        start, size = r.uint(width), r.uint(width)
        r.take(width)
        if start < table_end or size < 8 or start + size > len(data):
            r.fail("invalid Mach-O slice")
        slices.append((start, start + size, CPUS.get(cpu, f"macho-{cpu:#x}")))
    slices.sort()
    if any(b[0] < a[1] for a, b in pairwise(slices)):
        r.fail("overlapping Mach-O slices")
    return slices
