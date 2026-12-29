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


@pytest.mark.parametrize("version", [*RELEASES, *NATIVE_JIT])
def test_unconditional_loop_header_does_not_claim_first_call(version: str) -> None:
    chunk = _compile(
        version,
        """
        local f=acquire()
        while true do
          local k=f:read("next")
          if not k then break end
          save(k)
        end
    """,
        stripped=True,
    )
    result = reconstruct(chunk)
    assert result.source_map
    code = listing(chunk)["functions"][0]["instructions"]
    rows = result.source_map["lines"]
    head = next(i for i, row in enumerate(rows) if row["kind"] == "while")
    header, read = rows[head : head + 2]
    assert read["kind"] == "assign" and code[read["pc"] - 1]["name"] == "CALL"
    if version in NATIVE_JIT:
        assert code[header["pc"] - 1]["name"] == "LOOP"
    else:
        assert header["pc"] is None and header["offset"] is None
        assert header["start_pc"] is None and header["end_pc"] is None


@pytest.mark.parametrize("version", [*RELEASES, *NATIVE_JIT])
def test_precomputed_empty_field_keeps_allocation_and_store(version: str) -> None:
    fields = ", ".join(f"key_{i}_long=1" for i in range(17))
    chunk = _compile(version, "local x={}; return {" + fields + ",empty=x}", stripped=True)
    result = reconstruct(chunk)
    assert result.source_map
    code = listing(chunk)["functions"][0]["instructions"]
    field = next(
        r
        for r, line in zip(result.source_map["lines"], result.source.splitlines(), strict=True)
        if "empty = {}" in line
    )
    instructions = [x["name"] for x in code[field["start_pc"] - 1 : field["end_pc"]]]
    assert instructions in (["TNEW"], ["NEWTABLE"], ["NEWTABLE", "EXTRAARG"])
    assert len(field["related_pcs"]) == 1
    store = field["related_pcs"][0]
    assert code[store - 1]["name"] in ("SETTABLE", "SETFIELD", "TSETS")
    assert field["end_pc"] + 1 < store


@pytest.mark.parametrize("version", [*RELEASES, *NATIVE_JIT])
def test_table_index_suffix_begins_at_lookup(version: str) -> None:
    fields = ", ".join(f'[{i}]="entry{i}"' for i in range(500, 517))
    chunk = _compile(
        version, "return function(k) return ({" + fields + '})[k] or "" end', stripped=True
    )
    result = reconstruct(chunk)
    assert result.source_map
    suffix = next(r for r in result.source_map["lines"] if r["kind"] == "continuation")
    code = listing(chunk)["functions"][1]["instructions"]
    assert code[suffix["start_pc"] - 1]["name"] in ("GETTABLE", "TGETV")
    assert code[suffix["end_pc"] - 1]["name"] in ("RETURN", "RETURN1", "RET1")


@pytest.mark.parametrize("version", [*RELEASES, *NATIVE_JIT])
@pytest.mark.parametrize("precomputed", [False, True])
def test_field_includes_explicit_key_load(version: str, precomputed: bool) -> None:
    # Fill the constant pool so the compiler must use a key register.
    prefix = "".join(f"mark('key{i}')\n" for i in range(265))
    if precomputed:
        body = """
        local a={}
        local function b(n) return n end
        return {one=1, two=2, ["late-empty"]=a, ["late-callback"]=b}
        """
    else:
        body = """
        return {name="value", ["late-empty"]={}, ["late-callback"]=function(n) return n end}
        """
    chunk = _compile(version, prefix + body, stripped=True)
    result = reconstruct(chunk)
    assert result.source_map
    code = listing(chunk)["functions"][0]["instructions"]
    fields = [
        row
        for row, text in zip(result.source_map["lines"], result.source.splitlines(), strict=True)
        if '["late-' in text
    ]
    assert len(fields) == 2
    for row in fields:
        assert row["kind"] == "field"
        ids = [*range(row["start_pc"], row["end_pc"] + 1), *row["related_pcs"]]
        ops = [code[pc - 1]["name"] for pc in ids]
        assert len(ids) == len(set(ids))
        assert ops[-1] in ("SETTABLE", "TSETV")
        assert ops.count("KSTR") + ops.count("LOADK") == 1
        assert (
            ops.count("NEWTABLE") + ops.count("TNEW") + ops.count("FNEW") + ops.count("CLOSURE")
            == 1
        )
        if precomputed:
            assert row["related_pcs"] == ids[-2:]
            assert ids[-2] > row["end_pc"] + 1
        else:
            assert not row["related_pcs"]


@pytest.mark.parametrize("version", [*RELEASES, *NATIVE_JIT])
@pytest.mark.parametrize("stripped", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_table_opener_and_callback_have_distinct_origins(
    version: str, stripped: bool, nested: bool
) -> None:
    table = """{
      first = person.name,
      callback = function(v) return v end,
      other = function() return 2 end,
      flag = true
    }"""
    expr = "{record = " + table + ", last = 1}" if nested else table
    chunk = _compile(version, "return consume(1, " + expr + ")", stripped)
    result = reconstruct(chunk)
    assert result.source_map
    assert result.source == reconstruct(chunk, source_map=False).source
    code = listing(chunk)["functions"][0]["instructions"]
    lines = list(zip(result.source.splitlines(), result.source_map["lines"], strict=True))
    opener = next(r for t, r in lines if t.strip() == ("record = {" if nested else "{"))
    field = next(r for t, r in lines if "callback = function(" in t)
    assert opener["kind"] == ("field" if nested else "argument")
    assert field["kind"] == "field"
    allocations = [i for i in code if i["name"] in ("TNEW", "TDUP", "NEWTABLE")]
    callback = next(i for i in code if i["name"] in ("FNEW", "CLOSURE"))
    for row, op in ((opener, allocations[-1]), (field, callback)):
        assert row["pc"] == op["pc"]
        assert row["offset"] == op["offset"]
    assert opener["start_pc"] <= opener["pc"] < field["pc"] <= field["end_pc"] <= opener["end_pc"]
