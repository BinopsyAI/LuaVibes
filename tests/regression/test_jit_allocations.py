"""The dump's table shape is distinct from Lua-visible length and key count."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT, OUT
from pattern_compilers import Compiler

from luavibes import assemble, assembly, compare_chunks, disassemble, listing, load, reconstruct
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


@pytest.mark.parametrize("profile", [*NATIVE_JIT, "luajit-2024-01-fr1"])
@pytest.mark.parametrize(
    "setup",
    [
        "t.prior = {1}; do local b = {2}; t.fresh = b end",
        "t.prior = {1}; alias = t; do local b = {2}; t.fresh = b end",
        "while go() do t.prior = {1}; do local b = {2}; t.fresh = b end end",
    ],
)
def test_table_value_before_key_and_later_capture(profile: str, setup: str) -> None:
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("build optional LuaJIT writers")
    writer = Compiler("luajit", profile, "strip")
    writer.provenance()
    chunk = writer.compile(
        'local seen="prior"; do local t={id=3}; '
        + setup
        + " end; local x=4; return function(n) x=n; return x end"
    )
    r = reconstruct(chunk, strict=True)
    assert compare_chunks(chunk, writer.compile(r.source)).status == "exact"
    lines = r.source.splitlines()
    child = next(i for i, line in enumerate(lines) if "local field_value = {2}" in line)
    assert lines[child + 1].strip().endswith(".fresh = field_value")
    assert r.source_map
    saved, stored = r.source_map["lines"][child : child + 2]
    instructions = listing(chunk)["functions"][0]["instructions"]
    assert saved["pc"] + 1 == stored["pc"]
    assert instructions[saved["pc"] - 1]["name"] == "TDUP"
    assert instructions[stored["pc"] - 1]["name"] == "TSETS"


@pytest.mark.parametrize(
    "body",
    [
        "hold(function(n) t=n end); t.prior={1}; do local b={2}; t.fresh=b end; return t",
        "while go() do t.prior={1}; do local b={2}; t.fresh=b end; "
        "hold(function(n) t=n end) end; return t",
        "t.prior={1}; do local b={2}; t.fresh=b end; return function() return t end",
        "t.prior={1}; do local b={2}; t.fresh=b end; t=4; local x=5; "
        "return function(n) t,x=n,n; return t,x end",
        "t.prior={1}; t.fresh={2}; t=4; return function(n) t=n; return t end",
    ],
)
def test_table_value_stays_guarded_for_open_or_shared_slots(body: str) -> None:
    profile = "luajit-fr1"
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("build optional LuaJIT compilers")
    writer = Compiler("luajit", profile, "strip")
    writer.provenance()
    chunk = writer.compile('local seen="prior"; local t={id=3}; ' + body)
    assert "local field_value" not in reconstruct(chunk, strict=True).source
