"""The dump's table shape is distinct from Lua-visible length and key count."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT, OUT
from pattern_compilers import Compiler

from luavibes import assemble, assembly, disassemble, listing, load
from luavibes.jit.opcodes import tnew_sizes


@pytest.mark.parametrize("profile", [*NATIVE_JIT, "luajit-2.0-2024-01-fr1"])
def test_tdup_reports_only_serialized_holes_and_nil_hash_entries(profile: str) -> None:
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("build optional LuaJIT writers")
    writer = Compiler("luajit", profile, "strip")
    writer.provenance()
    raw = writer.dump("local x=...;return {[0]=false, [2]=0, [3]=false, k=x}")
    chunk = load(raw)
    row = next(
        i for i in listing(chunk, raw=True)["functions"][0]["instructions"] if i["name"] == "TDUP"
    )
    fields = int(profile in NATIVE_JIT)
    assert row["template"] == {
        "array_slots": 4,
        "slot_zero_set": True,
        "array_holes": 1,
        "hash_entries": fields,
        "nil_hash_values": fields,
    }
    assert row["raw"] == raw[row["offset"] : row["offset"] + 4].hex()
    plain = disassemble(chunk)
    assert row["comment"] in plain and "index 0 set, 1 hole above index 0" in plain
    assert ("1 nil-valued key" in plain) == bool(fields)
    assert assemble(assembly(raw)) == raw


@pytest.mark.parametrize("profile", NATIVE_JIT)
def test_tnew_distinguishes_raw_operand_from_array_capacity(profile: str) -> None:
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("build optional LuaJIT compilers")
    writer = Compiler("luajit", profile, "strip")
    writer.provenance()
    for fields, encoded, slots, bits in (
        ("", 0, 0, 0),
        ("x,x,[x]=x", 0x803, 3, 1),
        (",".join(["x"] * 2050), 0x7FF, 2049, 0),
    ):
        chunk = writer.compile("local x=...;return {" + fields + "}")
        row = next(i for i in listing(chunk)["functions"][0]["instructions"] if i["name"] == "TNEW")
        assert row["d"] == encoded
        assert row["allocation"] == {
            "array_slots": slots,
            "hash_bits": bits,
            "hash_slots": (1 << bits) if bits else 0,
        }
        assert f"allocate {slots} array slots" in row["comment"]
        assert row["comment"] in disassemble(chunk)
    assert tnew_sizes(0x7FE | (6 << 11)) == (2046, 6)
    assert tnew_sizes(0x7FF | (6 << 11)) == (2049, 6)
