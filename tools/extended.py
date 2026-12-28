"""Exercise rare valid encodings without generating a 260,000-constant prototype."""

from __future__ import annotations

from luavibes import load
from luavibes.opcodes import TABLES, instructions


def extended_constant(binary: bytes) -> bytes:
    """Use LOADKX/EXTRAARG for K[1] in the specific trusted extended_constants fixture.

    Reserve two words by compiling an unused adjacent local. This leaves every
    jump, line record, debug interval and alignment byte at its original position.
    """
    chunk = load(binary)
    p = chunk.main
    if chunk.version == "5.1":
        raise ValueError("5.1 has no LOADKX")
    code = list(instructions(p, chunk.version))
    at = 2 if chunk.version >= "5.4" else 1
    if p.constants[:3] != [b"prefix", b"extended", b"unused"] or [
        (i.name, i.a, i.bx) for i in code[at : at + 2]
    ] != [("LOADK", 1, 1), ("LOADK", 2, 2)]:
        raise ValueError("unexpected probe shape")
    table = TABLES[chunk.version]
    ordinals = {n: k for k, (n, _) in table.entries.items()}
    words = [ordinals["LOADKX"] | (1 << table.opbits), ordinals["EXTRAARG"] | (1 << table.opbits)]
    start = p.code_offset + 4 * at
    payload = b"".join(w.to_bytes(4, chunk.header.endian) for w in words)
    return binary[:start] + payload + binary[start + 8 :]
