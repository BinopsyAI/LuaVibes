"""Control transfers that skip source but still need original names and PC ranges."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, listing, reconstruct

PRODUCERS = [
    *(("target", release) for release, _ in RELEASES.values()),
    ("lnum", "lnum32"),
    ("lnum", "lnum64"),
    *(("luajit", name) for name in NATIVE_JIT),
]
ALL = [Compiler(f, n, m) for f, n in PRODUCERS for m in ("strip", "debug")]
GOTO = [c for c in ALL if c.family == "target" and c.version >= "5.2"]
TRANSFERS = [*GOTO, *(c for c in ALL if c.family == "luajit")]
RESOURCES = [c for c in GOTO if c.version >= "5.4"]


def _recover(compiler: Compiler, body: str, *, exact: bool = True) -> str:
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"Optional compiler unavailable for {compiler.name}")
    chunk = compiler.compile(f"return function(flag) {body} end")
    result = reconstruct(chunk)
    result.require_strict()
    assert result.source == reconstruct(chunk, source_map=False).source
    assert result.source_map
    checked = compare_chunks(chunk, compiler.compile(result.source))
    assert checked.status == "exact" if exact else checked.passed
    lines = result.source.splitlines()
    native = listing(chunk)["functions"][1]["instructions"]
    notes = []
    for line, row in zip(lines, result.source_map["lines"], strict=True):
        if row["kind"] == "unreachable":
            notes.append(row)
            assert f"(instruction {row['pc']})" in line
            assert row["function"] == "main.0"
            assert row["pc"] == row["start_pc"] == row["end_pc"]
            assert row["offset"] == native[row["pc"] - 1]["offset"]
    assert notes
    return result.source


@pytest.mark.parametrize("compiler", ALL, ids=lambda c: c.name)
@pytest.mark.parametrize("transfer", ["break", "return n"])
def test_skipped_comparison(compiler: Compiler, transfer: str) -> None:
    text = _recover(
        compiler,
        "local n=0; while n<4 do n=n+1; if flag then do "
        + transfer
        + " end; local x=n==1; value(x) end; value(n) end; return n",
    )
    assert " == 1" in text
    if compiler.mode == "debug":
        assert "local x = n == 1" in text and "value(x)" in text


@pytest.mark.parametrize("compiler", ALL, ids=lambda c: c.name)
def test_skipped_return_keeps_nested_closures(compiler: Compiler) -> None:
    text = _recover(
        compiler,
        "local n=3; local g=function() return n end; do return g end; "
        "local f=function() return function() return n end end; return f",
        exact=False,
    )
    assert text.count("function") == 4


@pytest.mark.parametrize("compiler", GOTO, ids=lambda c: c.name)
def test_dead_names_and_live_assignment(compiler: Compiler) -> None:
    text = _recover(
        compiler,
        "goto live; do local a,b=true,false; value(a); value(b) end; "
        "::live::; local a,b=7,8; return a,b",
    )
    update = _recover(
        compiler,
        "local x=value(7); goto live; x=value(2); value(x); ::live::; x=value(9); return x",
    )
    assert "= true" in text and "= false" in text
    if compiler.mode == "debug":
        assert "local a = true" in text and "local b = false" in text
        assert "x = value(2)" in update and update.count("local x ") == 1


@pytest.mark.parametrize("compiler", TRANSFERS, ids=lambda c: c.name)
def test_dead_loop_uses_one_header(compiler: Compiler) -> None:
    text = _recover(
        compiler,
        "local n=3; goto live; do local x=0; while x<2 do "
        "if flag then x=x+n else x=x+1 end end; value(x) end; ::live::; return n",
    )
    assert text.count("while ") == 1 and "skip_to" not in text
    assert "goto L" in text


@pytest.mark.parametrize("compiler", TRANSFERS, ids=lambda c: c.name)
def test_skipped_closure_does_not_keep_live_table_alive(compiler: Compiler) -> None:
    text = _recover(
        compiler,
        "local w=weak(); do local x={}; w[1]=x; observe(w) end; goto live; "
        "do local x=1; local f=function() return x end; sink(f) end; "
        "::live::; observe(w); return 5",
    )
    driver = """
        function weak() return setmetatable({}, {__mode="v"}) end
        function observe(w) collectgarbage(); print(w[1]~=nil) end
        local f=(function() %s end)()
        assert(f()==5)
    """
    assert execute(runtime(compiler), (driver % text).encode())[0] == b"true\nfalse\n"


@pytest.mark.parametrize("compiler", RESOURCES, ids=lambda c: c.name)
def test_unreachable_resource(compiler: Compiler) -> None:
    text = _recover(
        compiler, "goto live; do local a <close> = resource(1); value(a.n) end; ::live::; return 10"
    )
    assert "<close> = resource(1)" in text
    assert execute(runtime(compiler), f"print((function() {text} end)()())".encode())[0] == b"10\n"


@pytest.mark.parametrize(
    "compiler", [c for c in RESOURCES if c.version == "5.5"], ids=lambda c: c.name
)
def test_conditional_exit_maps_close_and_jump(compiler: Compiler) -> None:
    body = (
        "goto live; do local x <close> = resource(1); if flag then goto live end; "
        "value(x.n) end; ::live::; return 7"
    )
    _recover(compiler, body, exact=False)
    chunk = compiler.compile(f"return function(flag) {body} end")
    code = listing(chunk)["functions"][1]["instructions"]
    result = reconstruct(chunk)
    assert result.source_map
    exits = [r for r in result.source_map["lines"] if r["kind"] == "goto"]
    assert len(exits) == 2
    first, second = exits
    assert first["start_pc"] == first["pc"] == first["end_pc"]
    assert second["start_pc"] + 1 == second["pc"] == second["end_pc"]
    assert [i["name"] for i in code[second["pc"] - 2 : second["pc"]]] == ["CLOSE", "JMP"]


@pytest.mark.parametrize("compiler", RESOURCES, ids=lambda c: c.name)
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("goto live; value(0); ::live::; do local x={}; w[1]=x; observe(w) end", b"true\nfalse\n"),
        ("do local x={}; w[1]=x; observe(w) end; goto live; value(0); ::live::", b"true\nfalse\n"),
        ("local x={}; w[1]=x; goto live; value(0); ::live::", b"true\n"),
        ("w[1]={}; goto live; value(0); ::live::", b"false\n"),
    ],
)
def test_live_weak_references(compiler: Compiler, body: str, expected: bytes) -> None:
    body = f"local w=weak(); {body}; observe(w); return 10"
    text = _recover(compiler, body)
    driver = """
        function weak() return setmetatable({}, {__mode="v"}) end
        function observe(w) collectgarbage(); print(w[1]~=nil) end
        local f=(function() %s end)()
        assert(f()==10)
    """
    vm = runtime(compiler)
    assert execute(vm, (driver % f"return function(flag) {body} end").encode())[0] == expected
    assert execute(vm, (driver % text).encode())[0] == expected
