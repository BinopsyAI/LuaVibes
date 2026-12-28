"""Runs *inside* each target Python. Does not invoke Lua or execute chunks."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

from luavibes import disassemble, load, reconstruct
from luavibes.binary.extractor import validate_references
from luavibes.disassembler.operands import operands
from luavibes.opcodes import instructions


def checksum(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def process(
    path: Path,
    version: str,
    listing: str,
    strip: bool,
    endian: str,
    bits: int,
    *,
    map_hashes: list[str] | None = None,
) -> tuple[str, str]:
    chunk = load(path)
    abi = chunk.header
    if (
        abi.version != version
        or chunk.length != path.stat().st_size
        or abi.endian != endian
        or chunk.stripped != strip
        or (abi.size_t is not None and abi.size_t * 8 != bits)
    ):
        raise ValueError(f"chunk ABI or boundary mismatch: {abi}")
    signatures = []
    for _, p in chunk.main.walk():
        hide = False
        for ins in instructions(p, version):
            # Old luac prints the extension of SETLIST C=0 as an inline comment.
            if not hide:
                line = p.lines[ins.pc] if p.lines and p.lines[ins.pc] > 0 else 0
                signatures.append(f"{ins.pc + 1} {line} {ins.name} {operands(ins)}".rstrip())
            hide = not ins.modern and ins.name == "SETLIST" and ins.c == 0
            if not ins.known:
                raise ValueError(f"unknown opcode {ins.opcode}")
    actual = "\n".join(signatures)
    if actual != listing:
        oracle = listing.splitlines()
        at = next(
            (
                i
                for i, pair in enumerate(zip(signatures, oracle, strict=False))
                if pair[0] != pair[1]
            ),
            min(len(oracle), len(signatures)),
        )
        raise ValueError(
            f"luac mismatch at row {at}: {signatures[at : at + 1]} vs {oracle[at : at + 1]}"
        )
    # A source name or constant can contain the diagnostic text verbatim.
    validate_references(chunk)
    text = disassemble(chunk)
    result = reconstruct(chunk, source_map=map_hashes is not None)
    source = result.source + "\n"
    if map_hashes is not None:
        trace = result.source_map
        if trace is None or trace["source_sha256"] != checksum(source):
            raise ValueError("source map digest mismatch")
        protos = dict(chunk.main.walk())
        if len(trace["lines"]) != source.count("\n"):
            raise ValueError("incomplete source map")
        for line, row in enumerate(trace["lines"], 1):
            proto = protos[row["function"]]
            pc = row["pc"]
            if row["generated_line"] != line:
                raise ValueError("misnumbered generated line")
            if pc is None:
                if row["offset"] is not None or row["source_line"] is not None:
                    raise ValueError("origin on a synthetic line")
                continue
            if not 1 <= row["start_pc"] <= pc <= row["end_pc"] <= len(proto.code):
                raise ValueError("PC outside mapped prototype")
            if row["offset"] != proto.code_offset + 4 * (pc - 1):
                raise ValueError("misaligned mapped instruction")
            if row["source_line"] != (proto.lines[pc - 1] or None if proto.lines else None):
                raise ValueError("wrong source line")
        map_hashes.append(checksum(json.dumps(trace, sort_keys=True, separators=(",", ":"))))
    return checksum(text), source


def main() -> None:
    root, arch, producer = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    tasks = json.loads((root / producer / "manifest.json").read_text())
    results = {}
    for name, params in tasks.items():
        path = root / producer / name
        try:
            maps: list[str] = []
            dis_hash, source = process(path, map_hashes=maps, **params)
        except Exception as exc:
            raise RuntimeError(f"consumer={arch}, input={path}") from exc
        if arch == producer:
            path.with_suffix(".lua").write_text(source)
        results[name] = [dis_hash, checksum(source), maps[0]]
    print(
        json.dumps(
            dict(
                python=sys.version.split()[0],
                bits=struct.calcsize("P") * 8,
                endian=sys.byteorder,
                results=results,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
