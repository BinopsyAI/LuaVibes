"""Independent expectations on cross-references and native CFG edges."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from luadec import (
    calls,
    constants,
    control_flow,
    difference,
    graphviz,
    lifetimes,
    listing,
    load,
    load_luau,
    references,
)

CASES = (
    "chunks/armv7-5.1-debug",
    "chunks/ppc64-5.2-strip",
    "chunks/aarch64-5.3-debug",
    "chunks/mips64-5.4-debug",
    "chunks/x86-5.5-debug",
    "dialects/luajit-v2.0-debug",
    "dialects/jit-mips64-strip",
    "dialects/lnum64-debug",
    "legacy/x86-2.4-debug",
    "legacy/mips64-3.2.2-native",
    "legacy/x86_64-4.0.1-debug",
    "legacy/armv7-5.0-debug",
    "luau/v02-table",
    "luau/v07-table",
    "luau/v14-shared",
    "luau/v100-class",
)


@pytest.mark.parametrize("name", CASES)
def test_view_consistency(fixtures: Path, name: str) -> None:
    c = (load_luau if name.startswith("luau") else load)(fixtures / (name + ".luac"))
    flow = control_flow(c)
    assert graphviz(flow).startswith("digraph LuaDec {")
    listing_data = listing(c)
    refs = references(c)
    pool = constants(c)
    lives = lifetimes(c, ssa=not c.inspection_only)
    sites = calls(c)
    for view in (flow, listing_data, refs, pool, lives, sites):
        json.dumps(view, allow_nan=False)
        assert [f["path"] for f in view["functions"]] == [k for k, _ in c.main.walk()]
    for index, f in enumerate(flow["functions"]):
        rows = listing_data["functions"][index]["instructions"]
        blocks = {b["start_pc"]: b for b in f["blocks"]}
        assert [i for b in blocks.values() for i in range(b["start_pc"], b["end_pc"] + 1)] == list(
            range(1, len(rows) + 1)
        )
        reached = set()
        todo = [1]
        while todo:
            at = todo.pop()
            if at in reached:
                continue
            reached.add(at)
            todo.extend(blocks[at]["successors"])
        assert reached == {i for i, b in blocks.items() if b["reachable"]}
        for e in f["edges"]:
            assert e["source"] in blocks[e["target"]]["predecessors"]
            assert e["target"] in blocks[e["source"]]["successors"]
            assert rows[e["target"] - 1]["name"] not in ("AUX", "DATA", "EXTRAARG")
            if e["back"]:
                assert e["source"] in reached
        for b in blocks.values():
            assert b["offset"] == rows[b["start_pc"] - 1]["offset"]
            assert b["operations"][0]["owner"] is None
        expected = {}
        for site in refs["functions"][index]["references"]:
            if site["role"] == "use":
                expected.setdefault(site["target"], []).append(site["pc"])
            assert rows[site["pc"] - 1]["offset"] == site["offset"]
        actual = {r["id"]: r["uses"] for r in pool["functions"][index]["entries"] if r["uses"]}
        assert actual == expected
        for item in lives["functions"][index]["values"]:
            assert 1 <= item["start_pc"] <= item["end_pc"] <= len(rows)
            assert all(item["start_pc"] <= pc <= item["end_pc"] for pc in item["uses"])
        for site in sites["functions"][index]["sites"]:
            if site["target"] is not None:
                assert site["definition"] < site["pc"]
                assert site["target"] in dict(c.main.walk())


def test_known_edges_and_sites(fixtures: Path) -> None:
    c = load(fixtures / "chunks/armv7-5.4-debug.luac")
    f = control_flow(c)["functions"][0]
    assert {(e["pc"], e["target"]) for e in f["edges"] if e["back"]} == {(25, 17)}
    refs = references(c, target="R1")["functions"][0]["references"]
    assert [(r["pc"], r["child"], r["slot"]) for r in refs if r["role"] == "capture"] == [
        (27, "main.0", 0)
    ]
    call = calls(c)["functions"][0]["sites"]
    assert [r["target"] for r in call] == [None, None, "main.0", None, None]
    binary = b"abc\0z\xff"
    hits = constants(c, search=binary)
    assert all(len(f["entries"]) == 1 for f in hits["functions"])
    assert all(bytes.fromhex(f["entries"][0]["hex"]).startswith(binary) for f in hits["functions"])
    old = load(fixtures / "chunks/x86_64-5.1-debug.luac")
    r = references(old, target="R1")["functions"][0]["references"]
    assert [x["binding_pc"] for x in r if x["role"] == "capture"] == [25]
    ops = control_flow(old)["functions"][0]["blocks"]
    assert next(i["owner"] for b in ops for i in b["operations"] if i["pc"] == 25) == 24
    u = load_luau(fixtures / "luau/v07-table.luac")
    assert constants(u)["functions"][0]["entries"][0]["via"] == [8]


def test_diff_distinguishes_code_debug_and_representation(fixtures: Path) -> None:
    a = load(fixtures / "chunks/armv7-5.4-debug.luac")
    b = load(fixtures / "chunks/ppc64-5.4-strip.luac")
    diff = difference(a, b)
    assert diff["decoded_equal"] and not diff["same_input_bytes"]
    assert all(f["debug_changed"] for f in diff["functions"])
    copy = deepcopy(b)
    copy.main.children[0].constants[0] = b"replaced"
    assert difference(a, copy, children=False)["decoded_equal"]
    f = difference(a, copy)["functions"][1]
    assert f["status"] == "changed" and f["differences"][0]["index"] == 0
    for v, w in ((True, 1), (1, 1.0), (-0.0, 0.0)):
        c, d = deepcopy(a), deepcopy(a)
        c.main.constants[0] = v
        d.main.constants[0] = w
        assert not difference(c, d)["decoded_equal"]


def test_historical_capture_references(fixtures: Path) -> None:
    c = load(fixtures / "legacy/x86_64-4.0.1-debug.luac")
    doc = listing(c)
    assert len(doc["functions"][2]["upvalues"]) == 1
    r = references(c, target="U0")["functions"][2]["references"]
    assert [(i["op"], i["pc"], i["role"]) for i in r] == [("PUSHUPVALUE", 1, "read")]


def test_luau_fast_return_registers(fixtures: Path) -> None:
    c = load_luau(fixtures / "luau/v11-calls.luac")
    rows = listing(c)["functions"][0]["instructions"]
    fast = next(op for op in rows if op["name"] == "FASTCALL1")
    assert fast["writes"] == (4,) and fast["reads"] == (0,)
    fall = rows[fast["fallback_pc"] - 1]
    assert fall["name"] == "CALL" and fall["writes"] == fast["writes"]
    sites = calls(c)["functions"][0]["sites"]
    assert any(site["builtin_id"] == 2 and site["fallback_pc"] == 14 for site in sites)
    assert references(c, target="B2")["functions"][0]["references"][0]["pc"] == 10


def test_inline_descriptors_are_not_assignments(fixtures: Path) -> None:
    from luadec import assembly, disassemble

    path = fixtures / "chunks/x86_64-5.1-debug.luac"
    c = load(path)
    row = listing(c)["functions"][0]["instructions"][24]
    assert row["name"] == "MOVE" and row["owner"] == 24 and row["writes"] == ()
    assert row["reads"] == (1,) and "capture U0 for pc 24" in row["comment"]
    assert row["comment"] in assembly(path) and row["comment"] in disassemble(c)
    u = load_luau(fixtures / "luau/v03-capture.luac")
    row = listing(u)["functions"][0]["instructions"][3]
    assert row["name"] == "CAPTURE" and row["owner"] == 3


def test_jit_varg_preserves_callee(fixtures: Path) -> None:
    c = load(fixtures / "dialects/luajit-v2.1-debug.luac")
    (site,) = calls(c, function="main.2", children=False)["functions"][0]["sites"]
    assert site["op"] == "CALLM" and site["pc"] == 5 and site["register"] == 2
    assert site["target"] == "main.2.0" and site["definition"] == 1


def test_custom_mnemonic_without_semantics(fixtures: Path) -> None:
    from dataclasses import replace

    from luadec import LuaError, assemble, assembly, decompile
    from luadec.analysis import dump_ssa
    from luadec.opcodes import TABLES

    path = fixtures / "chunks/x86_64-5.4-debug.luac"
    c = load(path)
    t = TABLES["5.4"]
    renamed = replace(t, entries={**t.entries, 56: ("BRANCH", "sJ")})
    inst = listing(c, renamed)["functions"][0]["instructions"][33]
    assert not inst["known"] and inst["name"] == "BRANCH"
    assert assemble(assembly(path, table=renamed)) == path.read_bytes()
    for api in (control_flow, calls, dump_ssa, decompile):
        with pytest.raises(LuaError, match="BRANCH"):
            api(c, table=renamed)
    with pytest.raises(LuaError, match="BRANCH"):
        lifetimes(c, table=renamed, ssa=True)


@pytest.mark.parametrize("version", ["5.4", "5.5"])
def test_metamethod_destination_and_empty_local_scopes(version: str) -> None:
    from targets import ARTIFACTS
    from validate import execute

    from luadec.inspection.locals import locals_text

    compiler = ARTIFACTS / "x86_64" / version / "luac"
    if not compiler.is_file():
        pytest.skip("optional Lua compiler")
    s = b"do local x,y,z=... end; local a,b=...; return a+b,a+1,a+1.5"
    c = load(execute([str(compiler), "-o", "-", "-"], s)[0])
    rows = listing(c)["functions"][0]["instructions"]
    companions = [r for r in rows if r["name"].startswith("MMBIN")]
    assert [r["name"] for r in companions] == ["MMBIN", "MMBINI", "MMBINK"]
    refs = references(c)["functions"][0]["references"]
    for row in companions:
        dest = rows[row["pc"] - 2]["a"]
        assert row["writes"] == (dest,)
        assert any(
            r["pc"] == row["pc"] and r["target"] == f"R{dest}" and r["role"] == "write"
            for r in refs
        )
    doc = lifetimes(c, ssa=True)
    slots = doc["functions"][0]["locals"]
    assert [item["register"] for item in slots] == [None, None, None, 0, 1]
    assert "RNone" not in locals_text(doc)
    instructions = [i for b in doc["functions"][0]["blocks"] for i in b["instructions"]]
    assert all(not i["writes"] for i in instructions if i["name"].startswith("MMBIN"))
