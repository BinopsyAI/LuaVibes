#!/usr/bin/env python3
"""Force extended constant indexes and SETLIST blocks with the stock compilers."""

from __future__ import annotations

import tempfile
from pathlib import Path

from targets import ARTIFACTS, RELEASES
from validate import execute, save_report, signature, source_hashes
from validation_worker import process

from luavibes import load
from luavibes.opcodes import instructions


def check(version: str) -> dict[str, int]:
    base = ARTIFACTS / "x86_64" / version
    compiler = str(base / "luac")
    lua = [str(base / "lua"), "-"]
    # The Bx field is 18 bits in 5.2/5.3 and 17 bits in 5.4/5.5.
    # Lua 5.1 has a raw continuation word after 511 batches of 50 entries.
    count = 26001 if version == "5.1" else (2**18 if version < "5.4" else 2**17) + 7
    fields = ",".join(f'"v{i}"' for i in range(count))
    source = ("local t={" + fields + "}\nprint(#t,t[1],t[25600],t[#t])\n").encode()
    cmd = [compiler, "-s", "-o", "-", "-"]
    data = execute(cmd, source, seconds=60)[0]
    chunk = load(data)
    opcode = "DATA" if version == "5.1" else "LOADKX"
    extended = sum(i.name == opcode for i in instructions(chunk.main, version))
    if not extended:
        raise ValueError(f"Lua {version} produced no {opcode}")
    oracle = execute([compiler, "-p", "-l", "-l", "-"], data, seconds=60)[0]
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "large.luac"
        path.write_bytes(data)
        _, text = process(path, version, signature(oracle), True, "little", 64)
    binary = execute(cmd, text.encode(), seconds=60)[0]
    original = execute(lua, source, seconds=60)
    result = execute(lua, binary, seconds=60)
    if result != original:
        raise RuntimeError(f"Lua {version}: {original} vs {result}")
    print(f"Lua {version} passed {count} elements, {extended} {opcode} words", flush=True)
    return {"elements": count, "instructions": len(chunk.main.code), opcode: extended}


def main() -> None:
    revision = source_hashes()
    results = {v: check(v) for v in RELEASES}
    output = ARTIFACTS / "validation/large.json"
    save_report(output, {"results": results}, revision)


if __name__ == "__main__":
    main()
