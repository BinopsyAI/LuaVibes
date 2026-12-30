"""Check native Luau loop effects independently of the normalized loop model."""

from __future__ import annotations

import pytest
from build_luau import PROFILES, matches
from check_luau import compile_program

from luavibes import (
    ChunkError,
    control_flow,
    disassemble,
    lifetimes,
    listing,
    load_luau,
    references,
)
from luavibes.luau import LuauPrototype
from luavibes.luau.disasm import instruction
from luavibes.luau.opcodes import NAMES, decode

LOOPS = b"""
local t = ...
for k in next, t do visit(k) end
for i in ipairs(t) do visit(i) end
for k, v in pairs(t) do visit(k, v) end
for k in t do visit(k) end
for a, b, c in iterate(t) do visit(a, b, c) end
for i = "3", "9", "2" do visit(i) end
"""


@pytest.mark.parametrize("revision", sorted(PROFILES))
def test_native_loop_effects(revision: int) -> None:
    if not matches(PROFILES[revision][0]):
        pytest.skip("optional Luau compiler")
    chunk = load_luau(compile_program(revision, LOOPS, (1, 2, 0))[0])
    frame = listing(chunk)["functions"][0]
    code = frame["instructions"]
    text = disassemble(chunk)
    refs = references(chunk)["functions"][0]["references"]
    edges = control_flow(chunk)["functions"][0]["edges"]
    loops = [i for i in code if i["name"].startswith("FOR")]
    preps = [i for i in loops if i["name"].startswith("FORGPREP")]
    steps = [i for i in loops if i["name"].startswith("FORGLOOP")]

    assert [i["name"] for i in preps[:3]] == ["FORGPREP_NEXT", "FORGPREP_INEXT", "FORGPREP_NEXT"]
    assert len(preps) == (3 if revision <= 2 else 5)
    for prep in preps:
        a = prep["a"]
        assert code[prep["target"] - 1]["name"].startswith("FORGLOOP")
        if prep["name"] == "FORGPREP":
            assert prep["writes"] == (a, a + 1, a + 2)
        else:
            assert prep["writes"] == ((a + 2,) if revision == 1 else (a, a + 2))
        assert "may write" in prep["comment"]

    # NEXT and INEXT had a fixed pair of result slots before revision 3.
    expected = [2, 2, 2, 1, 3] if revision <= 2 else [1, 1, 2, 1, 3]
    assert [i["result_count"] for i in steps] == expected
    for step, count in zip(steps, expected, strict=True):
        a = step["a"]
        scratch = a + 4 if count == 1 and revision >= 2 else None
        assert step.get("scratch_register") == scratch
        writes = tuple(range(a + 2, a + 3 + count))
        if scratch is not None:
            assert f"scratch R{scratch}" in step["comment"]
            writes += (scratch,)
        extra = tuple(r for r in range(a + 3, min(a + 6, frame["stack"])) if r not in writes)
        assert step["writes"] == writes + extra
        fast = (scratch,) if scratch is not None else ()
        assert step.get("scratch_writes", ()) == fast + extra

    prep, latch = [i for i in loops if i["name"].startswith("FORN")]
    assert prep["writes"] == prep["reads"] and "may write" in prep["comment"]
    assert latch["writes"] == (latch["a"] + 2,)
    for row in loops:
        a = row["a"]
        assert row["reads"] == (a, a + 1, a + 2)
        assert row["control_register"] == a + 2
        assert row["comment"] in text
        assert all(reg < frame["stack"] for reg in row["writes"])
        assert {x["target"] for x in refs if x["pc"] == row["pc"] and x["role"] == "write"} == {
            f"R{reg}" for reg in row["writes"]
        }
        assert any(e["pc"] == row["pc"] and e["target"] == row["target"] for e in edges)

    if not chunk.inspection_only:
        ssa = lifetimes(chunk, ssa=True)
        assert ssa["block_positions"] == "normalized"
        instructions = [i for b in ssa["functions"][0]["blocks"] for i in b["instructions"]]
        normalized = {i["native_pc"]: i for i in instructions if i["name"] == "TFORLOOP"}
        for step in steps:
            assert len(normalized[step["pc"]]["writes"]) == 1 + step["result_count"]
        numeric = next(i for i in instructions if i["name"] == "FORPREP")
        assert numeric["native_pc"] == prep["pc"] and len(numeric["writes"]) == 1


def test_only_scratch_is_optional_at_the_frame_boundary() -> None:
    # One output in R3 with the high AUX bit selecting ipairs traversal.
    loop = NAMES.index("FORGLOOP") | (0xFFFF << 16)
    p = LuauPrototype(None, 0, 0, 0, 0, 5, code=[loop, 0x80000001])
    op = next(decode(p, 14))
    assert instruction(p, op)["scratch_register"] == 4
    p.stack = 4
    row = instruction(p, op)
    assert row["result_count"] == 1 and row["writes"] == (2, 3)
    assert "scratch_register" not in row and "scratch" not in row["comment"]
    p.stack = 3
    with pytest.raises(ChunkError, match="invalid Luau register R3"):
        instruction(p, op)


def test_luau_concat_operand_window() -> None:
    word = NAMES.index("CONCAT") | (2 << 16) | (4 << 24)
    p = LuauPrototype(None, 0, 0, 0, 0, 5, code=[word])
    row = instruction(p, next(decode(p, 14)))
    assert row["reads"] == row["scratch_writes"] == (2, 3, 4)
    assert row["writes"] == (0, 2, 3, 4)
