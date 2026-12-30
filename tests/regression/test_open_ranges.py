"""Distinguish static frame slots from the runtime top."""

from __future__ import annotations

import pytest
from build_luau import PROFILES
from pattern_compilers import Compiler
from targets import RELEASES

from luavibes import control_flow, disassemble, lifetimes, listing, reconstruct, references
from luavibes.analysis import dump_ssa
from luavibes.inspection.flow import graphviz
from luavibes.inspection.references import reference_text
from luavibes.luau.lower import lower as lower_luau

COMPILERS = [
    *(Compiler("target", pin[0], "strip") for pin in RELEASES.values()),
    Compiler("legacy", "5.0.3", "strip"),
    *(Compiler("luau", PROFILES[r][0], "O1g0c0", revision=r, options=(1, 0, 0)) for r in (3, 13)),
]


@pytest.fixture(params=COMPILERS, ids=lambda c: c.name)
def compiler(request: pytest.FixtureRequest) -> Compiler:
    c: Compiler = request.param
    try:
        c.provenance()
    except (OSError, ValueError):
        if c.family == "target":
            raise
        pytest.skip("optional compiler unavailable")
    return c


def test_dynamic_call_results_and_arguments(compiler: Compiler) -> None:
    arg = "x" if compiler.family == "legacy" else "..."
    chunk = compiler.compile(
        f"local function run({arg}) return check(values({arg})) end "
        "local t={1,run(2)} return run,t,run(1)"
    )
    text = disassemble(chunk)
    seen = set()
    for frame in listing(chunk)["functions"]:
        for row in frame["instructions"]:
            op, a = row["name"], row["a"]
            read, write = None, None
            if op in ("CALL", "TAILCALL") and row["b"] == 0:
                read = a + 1
            elif op == "RETURN" and row["b"] == 0:
                read = a
            elif op in ("SETLIST", "SETLISTO"):
                read = row["b"] if compiler.revision else a + 1
            if (
                (op == "CALL" and row["c"] == 0)
                or (op == "TAILCALL" and compiler.version <= "5.3")
                or op in ("VARARG", "GETVARARGS")
            ):
                write = a
            assert row.get("open_read_from") == read
            assert row.get("open_write_from") == write
            assert row["comment"].count("..top") == (read is not None) + (write is not None)
            assert row["comment"] in text
            if read is not None:
                assert f"R{read}..top" in row["comment"]
                seen.add(op)
            if write is not None:
                assert f"write R{write}..top" in row["comment"]
                seen.add(op)
            assert all(r < frame["stack"] for r in (*row["reads"], *row["writes"]))
    assert {"CALL", "RETURN"} <= seen
    assert ("SETLISTO" if compiler.family == "legacy" else "SETLIST") in seen
    if compiler.family != "legacy":
        assert ("GETVARARGS" if compiler.revision else "VARARG") in seen
    if not compiler.revision:
        assert "TAILCALL" in seen
    closed = compiler.compile("local a=f(1) return a, 3")
    assert "..top" not in disassemble(closed)


def test_tailcall_result_path(compiler: Compiler) -> None:
    raw = compiler.compile("return type(3)")
    if compiler.revision:
        assert all("c_return_pc" not in row for row in listing(raw)["functions"][0]["instructions"])
        return
    tail = next(
        row for row in listing(raw)["functions"][0]["instructions"] if row["name"] == "TAILCALL"
    )
    after = tail["pc"] + 1
    cfg = control_flow(raw)["functions"][0]
    refs = references(raw)["functions"][0]["references"]
    resumes = compiler.version <= "5.3"
    assert tail.get("c_return_pc") == (after if resumes else None)
    assert bool(tail["writes"]) == resumes
    assert any(e["kind"] == "c-return" and e["target"] == after for e in cfg["edges"]) == resumes
    assert any(r["role"] == "c-return" and r["target"] == f"PC{after}" for r in refs) == resumes
    assert any(b["start_pc"] == after and b["reachable"] for b in cfg["blocks"]) == resumes
    current = next(b for b in cfg["blocks"] if b["end_pc"] == tail["pc"])
    assert current["may_exit"] and current["ipdom"] == 0
    assert current["successors"] == ([after] if resumes else [])
    assert ("Lua callee exits this frame" in graphviz({"functions": [cfg]})) == resumes
    blocks = lifetimes(raw, ssa=True)["functions"][0]["blocks"]
    ssa_tail = next(b for b in blocks if b["end"] == tail["pc"])
    assert ssa_tail["may_exit"] and ssa_tail["successors"] == current["successors"]
    if resumes:
        resumed = next(b for b in blocks if b["start"] == after)
        assert resumed["reachable"]
        writes = ssa_tail["instructions"][-1]["writes"]
        assert writes and writes == resumed["instructions"][0]["reads"]


@pytest.mark.parametrize("count", [0, 1, 2])
def test_50_fixed_tail_results(count: int) -> None:
    old = Compiler("legacy", "5.0.3", "strip")
    try:
        old.provenance()
    except (OSError, ValueError):
        pytest.skip("optional Lua 5.0 compiler unavailable")
    c = old.compile("return f()")
    tail = next(i for i in listing(c)["functions"][0]["instructions"] if i["name"] == "TAILCALL")
    # The Lua 5.0 VM shares CALL's C field on this path. The compiler emits
    # zero, so vary the field in memory without running the modified chunk.
    c.main.code[tail["pc"] - 1] |= (count + 1) << 6
    site = listing(c)["functions"][0]["instructions"][tail["pc"] - 1]
    assert site["c_return_pc"] == tail["pc"] + 1
    assert site["writes"] == tuple(range(count))
    assert "open_write_from" not in site
    assert f"with {count} result" in site["comment"]
    blocks = lifetimes(c, ssa=True)["functions"][0]["blocks"]
    assert blocks[0]["successors"] == [site["c_return_pc"]]
    assert len(blocks[0]["instructions"][-1]["writes"]) == count


def test_conditional_loop_assignments(compiler: Compiler) -> None:
    if compiler.revision:
        return  # Luau has a distinct normalized loop layout.
    chunk = compiler.compile("for i=1,m do consume(i) end; for x in f() do consume(x) end")
    rows = listing(chunk)["functions"][0]["instructions"]
    blocks = lifetimes(chunk, ssa=True)["functions"][0]["blocks"]
    ssa = dump_ssa(chunk)
    refs = references(chunk)
    text = reference_text(refs)
    expected = {
        "5.0": (0,),
        "5.1": (0, 3),
        "5.2": (0, 3),
        "5.3": (0, 3),
        "5.4": (0, 1, 3),
        "5.5": (0, 2),
    }
    step = next(i for i in rows if i["name"] == "FORLOOP")
    assert step["write_edge"]["registers"] == expected[chunk.version]
    generic = next(i for i in rows if i["name"] == "TFORLOOP")
    if chunk.version in ("5.0", "5.5"):
        assert "write_edge" not in generic
    else:
        assert generic["write_edge"]["registers"] == (2,)
    for row in rows:
        if "write_edge" not in row:
            continue
        edge = row["write_edge"]
        block = next(b for b in blocks if b["end"] == row["pc"])
        assert block["write_edge"] == edge
        assert edge["target"] in block["successors"]
        assert f"only on {edge['kind']} to B{edge['target'] - 1}" in ssa
        assert f"on {edge['kind']} to PC {edge['target']}" in text
        writes = [
            r
            for r in refs["functions"][0]["references"]
            if r["pc"] == row["pc"] and "successor_pc" in r
        ]
        assert {r["target"] for r in writes} == {f"R{i}" for i in edge["registers"]}
        assert all(r["successor_pc"] == edge["target"] for r in writes)


def test_named_and_hidden_vararg_slots() -> None:
    c = Compiler("target", RELEASES["5.5"][0], "debug")
    for body in ("return items, ...", "return items[f]"):
        original = c.compile(f"return function(f, ...items) {body} end")
        ops = listing(original)["functions"][1]["instructions"]
        assert ops[0]["name"] == "VARARGPREP" and ops[0]["writes"] == (1,)
        if "items[f]" in body:
            assert "nil placeholder" in ops[0]["comment"]
            lookup = next(i for i in ops if i["name"] == "GETVARG")
            assert lookup["b"] == 1 and lookup["reads"] == (0,)
            assert "hidden varargs" in lookup["comment"]
        else:
            assert "vararg table" in ops[0]["comment"]
        text = reconstruct(original).source
        assert "...items" in text and "local items" not in text


def test_legacy_for_coerces_limit_and_step() -> None:
    c = Compiler("legacy", "5.0.3", "strip")
    try:
        c.provenance()
    except ValueError:
        pytest.skip("optional compiler unavailable")
    original = c.compile('for i="3","9","2" do visit(i) end')
    loop = next(
        i for i in listing(original)["functions"][0]["instructions"] if i["name"] == "FORLOOP"
    )
    assert tuple(range(loop["a"], loop["a"] + 3)) == loop["reads"] == loop["writes"]


@pytest.mark.parametrize("revision", [3, 14])
def test_lowered_luau_lists_follow_their_source_slots(revision: int) -> None:
    c = Compiler("luau", PROFILES[revision][0], "O1g0c0", revision=revision, options=(1, 0, 0))
    try:
        c.provenance()
    except ValueError:
        pytest.skip("optional Luau compiler")
    raw = c.compile("local a,b=... local t={...} return b,t")
    start = next(
        i["b"] for i in listing(raw)["functions"][0]["instructions"] if i["name"] == "SETLIST"
    )
    op = next(
        i
        for i in listing(lower_luau(raw))["functions"][0]["instructions"]
        if i["name"] == "SETLIST"
    )
    assert op["open_read_from"] == start
    assert f"R{start}..top" in op["comment"]
