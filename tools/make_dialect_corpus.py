#!/usr/bin/env python3
"""Create portable, source-independent regression cases from only trusted inputs."""

from __future__ import annotations

import hashlib
import json

from build_dialects import CROSS_JIT, JIT, LNUM, OUT
from check_dialects import JIT_CASES
from targets import ARTIFACTS
from validate import FIXTURES, execute, trusted


def main() -> None:
    out = FIXTURES / "dialects"
    out.mkdir(exist_ok=True)
    cases = trusted()
    data = cases["numeric"][1]
    records = {}
    for name in (*JIT, *LNUM, "compact54-le"):
        for strip in (False, True):
            dep = OUT / name
            order = "little"
            if name in JIT:
                abi = CROSS_JIT.get(name)
                if abi:
                    order = abi.endian
                code = data + b"\n" + JIT_CASES["templates"] + b"\n" + JIT_CASES["open_close"]
                loader = 'local f=assert(loadstring(io.read("*a"),"@dialect.lua"));'
                cmd = [
                    *(abi.runner if abi else []),
                    str(dep / "luajit"),
                    "-joff",
                    "-e",
                    loader + "io.write(string.dump(f," + str(strip).lower() + "))",
                ]
                binary = execute(cmd, code)[0]
            else:
                if name == "compact54-le":
                    dep = ARTIFACTS / "x86_64/5.4"
                cmd = [str(dep / "luac"), *(["-s"] if strip else []), "-o", "-", "-"]
                binary = execute(cmd, data)[0]
                if name == "compact54-le":
                    binary = binary[:15] + b"\x00" + binary[31:]
            filename = f"{name}-{'strip' if strip else 'debug'}.luac"
            (out / filename).write_bytes(binary)
            records[filename] = {
                "sha256": hashlib.sha256(binary).hexdigest(),
                "stripped": strip,
                "endian": order,
                "producer": name,
            }
    (out / "manifest.json").write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
