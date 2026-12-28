"""Check generated lines against the native instructions of small compiled programs."""

from __future__ import annotations

from typing import Any

import pytest
from build_dialects import NATIVE_JIT, OUT
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import Chunk, decompile, listing, load, reconstruct


def _compile(version: str, source: str, stripped: bool = False) -> Chunk:
    if version in NATIVE_JIT:
        exe = OUT / version / "luajit"
        if not exe.is_file():
            pytest.skip("Optional pinned LuaJIT compiler is unavailable")
        code = (
            'local f=assert(loadstring(io.read("*a"),"=map"));'
            f"io.write(string.dump(f,{str(stripped).lower()}))"
        )
        command = [str(exe), "-joff", "-e", code]
    else:
        compiler = ARTIFACTS / "x86_64" / version / "luac"
        command = [str(compiler), *(["-s"] if stripped else []), "-o", "-", "-"]
    blob = execute(command, source.encode())[0]
    prefix = b"12345#!lua\n"
    chunk = load(prefix + blob, offset=5)
    assert chunk.offset == len(prefix)
    return chunk


@pytest.mark.parametrize("version", [*RELEASES, *NATIVE_JIT])
@pytest.mark.parametrize("stripped", [False, True])
def test_folded_control_flow_ranges(version: str, stripped: bool) -> None:
    chunk = _compile(
        version,
        """local a,b=1,2
        local x=a<b
        local y=a or b
        if a<b and (a+1)<5 then print(a) end
        repeat a=a+1 until a+1>b
        for k,t in pairs({7}) do print(t) end
        while a<b and (a+2)<9 do a=a+1 end
        """,
        stripped,
    )
    result = reconstruct(chunk)
    assert result.source_map and result.source == decompile(chunk)
    rows = result.source_map["lines"]
    instructions = listing(chunk)["functions"][0]["instructions"]

    def span(row: dict[str, Any]) -> list[str]:
        assert row["start_pc"] <= row["pc"] <= row["end_pc"]
        assert row["offset"] == instructions[row["pc"] - 1]["offset"]
        return [op["name"] for op in instructions[row["start_pc"] - 1 : row["end_pc"]]]

    assignments = [span(row) for row in rows if row["kind"] == "assign"]
    assert assignments[2][-1] in ("LOADTRUE", "LOADBOOL", "KPRI")
    assert assignments[3][-1] in ("MOVE", "MOV")
    if version in ("5.4", "5.5"):
        assert assignments[4] == ["ADDI", "MMBINI"]
    for kind in ("if", "while"):
        guard = span(next(row for row in rows if row["kind"] == kind))
        assert guard.count("JMP") == 2 and guard[-1] == "JMP"
        assert any(op.startswith("ADD") for op in guard)
    condition = span(next(row for row in rows if row["kind"] == "until"))
    assert condition[0].startswith("ADD") and condition[-1] == "JMP"
    iterator = span(next(row for row in rows if row["kind"] == "end"))
    assert iterator in (["TFORCALL", "TFORLOOP"], ["TFORLOOP", "JMP"], ["ITERN", "ITERL"])


@pytest.mark.parametrize("version", ["5.2", "5.3", "5.4", "5.5"])
def test_goto_lands_on_first_folded_instruction(version: str) -> None:
    chunk = _compile(
        version,
        """local x,y = 1,2
        if x>1 then goto one end
        if y>2 then goto two end
        print("mid")
        ::one:: print("one")
        ::two:: print("two")
        """,
    )
    result = reconstruct(chunk)
    assert result.source_map
    rows = result.source_map["lines"]
    jump = next(row for row in rows if row["kind"] == "goto")
    label = next(row for row in rows if row["kind"] == "label")
    instruction = listing(chunk)["functions"][0]["instructions"][jump["pc"] - 1]
    assert instruction["name"] == "JMP"
    following = rows[label["generated_line"]]
    assert instruction["target"] == label["pc"] == following["start_pc"] < following["pc"]


@pytest.mark.parametrize("version", RELEASES)
def test_closure_and_table_companion_words(version: str) -> None:
    chunk = _compile(
        version,
        """local a,b=1,2
        local data={}
        local function capture() return a+b end
        print(data[1],capture())
        """,
    )
    result = reconstruct(chunk, annotate=True)
    assert result.source_map
    rows = result.source_map["lines"]
    assignments = [r for r in rows if r["kind"] == "assign" and r["function"] == "main"]
    table, closure = assignments[-2:]
    assert table["end_pc"] - table["pc"] == int(version in ("5.4", "5.5"))
    assert closure["end_pc"] - closure["pc"] == (2 if version == "5.1" else 0)
    # A captured operand can be saved in a temporary before the return.
    child = [r for r in rows if r["function"] == "main.0" and r["kind"] in ("assign", "return")]
    assert child[-1]["kind"] == "return"
    covered = [pc for r in child for pc in range(r["start_pc"], r["end_pc"] + 1)]
    assert covered == list(range(1, child[-1]["pc"] + 1))


@pytest.mark.parametrize("version", NATIVE_JIT)
def test_jit_listing_ownership_and_relocated_return(version: str) -> None:
    chunk = _compile(
        version,
        """local function outer(x,...)
          if x==1 then return 1,... end
          if x==2 then return type(...) end
          local function inner(y) return x+y end
          return inner(4)
        end
        print(outer(1,7,8))
        """,
    )
    result = reconstruct(chunk, annotate=True)
    assert result.source_map and result.source == decompile(chunk, annotate=True)
    rows = result.source_map["lines"]
    section = "main"
    seen = set()
    for line, row in zip(result.source.split("\n"), rows, strict=True):
        if row["kind"] not in ("annotation", "listing") or line == "-- ":
            continue
        if line.startswith("-- main"):
            section = line.split()[1]
            seen.add(section)
        assert row["function"] == section
        assert (row["pc"] is None) == (row["kind"] == "listing")
    assert seen == {"main", "main.0", "main.0.0"}
    native = listing(chunk)["functions"][1]["instructions"]
    relocated = [r for r in rows if r["kind"] == "return" and r["related_pcs"]]
    assert len(relocated) == 2
    for row in relocated:
        jump = native[row["pc"] - 1]
        assert jump["name"] == "UCLO" and row["offset"] == jump["offset"]
        assert row["related_pcs"] == [jump["target"]]
        assert native[jump["target"] - 1]["name"] in ("CALLMT", "RETM")
