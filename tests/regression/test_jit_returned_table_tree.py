"""Exact stripped LuaJIT 2.0 controls for nested table recovery."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, load, reconstruct

PROFILES = ("luajit-v2.0", "luajit-2.0-2024-01-fr1")
MODULE_TREE = (
    "return {a={fields={{foo=1,kind='x'},{foo=2,kind='y'}},name='a',items={'a'}},"
    "b={items={'b'},name='b',fields={{foo=3,kind='z'}}}}"
)


@pytest.fixture(params=PROFILES)
def writer(request: pytest.FixtureRequest) -> Compiler:
    compiler = Compiler("luajit", request.param, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"Optional compiler unavailable for {compiler.name}")
    return compiler


def rebuild(writer: Compiler, source: str) -> tuple[bytes, str]:
    raw = writer.dump(source)
    chunk = load(raw)
    recovered = reconstruct(chunk, strict=True)
    assert recovered.source == reconstruct(chunk, strict=True, source_map=False).source
    rebuilt = writer.dump(recovered.source)
    assert compare_chunks(chunk, load(rebuilt)).status == "exact", recovered.source
    assert rebuilt == raw, recovered.source
    return raw, recovered.source


def check_values(writer: Compiler, raw: bytes, source: str, assertions: str) -> None:
    binary = "".join(f"\\{byte:03d}" for byte in raw)
    harness = f"""
local original = assert(loadstring("{binary}"))
local recovered = assert(loadstring([==[{source}]==]))
for _, produce in ipairs({{original, recovered}}) do
    local t = produce()
    {assertions}
end
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")


@pytest.mark.parametrize(
    ("source", "assertions"),
    [
        pytest.param(
            MODULE_TREE,
            'assert(t.a.fields[2].kind == "y" and t.b.fields[1].foo == 3)\n'
            'assert(t.a.name == "a" and t.a.items[1] == "a" and t.b.items[1] == "b")',
            id="dense-record-tree",
        ),
        pytest.param(
            "return {a={x='b'},b={a={foo=1},x='c'},c={b={x='a'}}}",
            'assert(t.a.x == "b" and t.b.a.foo == 1 and t.b.x == "c" and t.c.b.x == "a")',
            id="reused-field-key",
        ),
    ],
)
def test_private_tree(writer: Compiler, source: str, assertions: str) -> None:
    raw, recovered = rebuild(writer, source)
    assert recovered.startswith("return {")
    assert "local " not in recovered
    check_values(writer, raw, recovered, assertions)


@pytest.mark.parametrize(
    ("source", "field"),
    [
        ("local t={a={foo=1}}; t.b={bar=2}; return t", "b"),
        ("local t={a={foo=1,kind='late'}}; t.late={bar=2}; return t", "late"),
        ("local t={a={foo=1},c='seed'}; t.b={bar=2}; return t", "b"),
        ("local t={a={foo=1}}; t.a.b={bar=2}; return t", "a.b"),
        ("return {a={foo=1},a={bar=2},b={x=3},b={y=4}}", "b"),
    ],
)
def test_later_or_repeated_write(writer: Compiler, source: str, field: str) -> None:
    _, recovered = rebuild(writer, source)
    assert f".{field} =" in recovered


@pytest.mark.parametrize(
    "source",
    [
        "local t={a={foo=1}}; t.b={}; return t",
        "return {a={[2]={x=1}},b={[4]={}}}",
        "return {a={{},{}},b={},c={x=1}}",
        "return {a={[1]={x=1},[2]={y=2}},b={x=2}}",
        "return {a={},b={},c={}}",
    ],
)
def test_array_and_empty_table_allocations(writer: Compiler, source: str) -> None:
    rebuild(writer, source)


def test_saved_child_preserves_identity(writer: Compiler) -> None:
    raw, recovered = rebuild(writer, "local q={x=1}; return {a={foo=1},b=q,c=q}")
    check_values(writer, raw, recovered, "assert(t.a.foo == 1 and t.b == t.c and t.b.x == 1)")


def test_debug_local_name_survives(writer: Compiler) -> None:
    debug = Compiler("luajit", writer.release, "debug")
    chunk = debug.compile("local records={a={foo=1}}; records.b={bar=2}; return records")
    recovered = reconstruct(chunk, strict=True).source
    assert "local records =" in recovered
    assert "records.b =" in recovered


def test_reused_key_on_completed_child_preserves_template_layout(writer: Compiler) -> None:
    source = (
        "local t={x=1,a={reused={x=1}},priority=3,y=3}; "
        "do local x={items=1}; x.reused={}; t.b=x end; return t"
    )
    rebuild(writer, source)


@pytest.mark.parametrize("extra", ["", ",z={[3]={}}"], ids=["pure-tree", "sparse-branch"])
def test_live_mode_preserves_loaded_child_iteration(writer: Compiler, extra: str) -> None:
    raw = writer.dump("return {a={early={}},b={early={tag=1},x=1}" + extra + "}")
    restored = reconstruct(load(raw), strict=True, jit_live_tables=True).source
    binary = "".join(f"\\{byte:03d}" for byte in raw)
    harness = f"""
local original = assert(loadstring("{binary}"))
local recovered = assert(loadstring([==[{restored}]==]))
local function keys(t)
    local names = {{}}
    for name in pairs(t.b) do names[#names + 1] = name end
    return table.concat(names, ",")
end
assert(keys(original()) == keys(recovered()))
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")
