"""Consecutive nil list fields belong to the SETLIST batch that consumes them."""

from __future__ import annotations

import pytest
from pattern_compilers import Compiler
from targets import RELEASES
from test_review import compare

from luavibes import compare_chunks, listing, reconstruct

WRITERS = [
    ("legacy", "5.0.3"),
    *(("target", pin[0]) for pin in RELEASES.values()),
    ("lnum", "lnum32"),
    ("lnum", "lnum64"),
]


@pytest.mark.parametrize(("family", "version"), WRITERS)
@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_nil_range_preserves_slot_count_and_origin(family: str, version: str, mode: str) -> None:
    compiler = Compiler(family, version, mode)
    try:
        compiler.provenance()
    except (OSError, ValueError):
        if family == "target":
            raise
        pytest.skip("optional compiler unavailable")
    original = compiler.compile("return function(x, consume) consume({x," + "nil," * 22 + "x}) end")
    code = listing(original)["functions"][1]["instructions"]
    fill = next(i for i in code if i["name"] == "SETLIST")
    nils = next(i for i in code if i["name"] == "LOADNIL")
    assert len(nils["writes"]) == 22
    assert set(nils["writes"]) < set(fill["reads"])
    for function in (None, "main.0"):
        recovered = reconstruct(original, function=function, strict=True)
        assert recovered.source.count("nil") == 22
        assert recovered.generated_functions == 0
        assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
        assert recovered.source_map
        rows = recovered.source_map["lines"]
        for line, row in zip(recovered.source.splitlines(), rows, strict=True):
            if "nil" in line:
                assert row["function"] == "main.0"
                assert row["start_pc"] <= nils["pc"] <= row["end_pc"]
        assert any(
            row["function"] == "main.0"
            and row["pc"]
            and row["start_pc"] <= fill["pc"] <= row["end_pc"]
            for row in rows
        )


@pytest.mark.parametrize("version", RELEASES)
@pytest.mark.parametrize("width", [2, 22, 49, 51, 71])
def test_nil_range_with_open_results(version: str, width: int) -> None:
    compiler = Compiler("target", RELEASES[version][0], "strip")
    original = compiler.compile("local a=...; consume({a," + "nil," * width + "producer()})")
    recovered = reconstruct(original, strict=True)
    assert recovered.source.count("nil") == width
    assert "producer()" in recovered.source
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"


@pytest.mark.parametrize("version", RELEASES)
def test_mixed_keys_do_not_change_the_flush_order(version: str) -> None:
    body = "local k=...; return {k,nil,nil,[k]=mark(),tail()}"
    compiler = Compiler("target", RELEASES[version][0], "strip")
    original = compiler.compile(body)
    recovered = reconstruct(original, strict=True)
    assert recovered.generated_functions == 0
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    compare(
        version,
        """
        local function mark() print("key") return 11,12 end
        local function tail() print("tail") return 7,nil,9 end
        local function build(k) return {k,nil,nil,[k]=mark(),tail()} end
        for _,k in ipairs({1,2,3,4,7,"key"}) do
            local t = build(k)
            print(t[1],t[2],t[3],t[4],t[5],t[6],t[k])
        end
        """,
    )


@pytest.mark.parametrize("version", RELEASES)
def test_named_and_captured_nils_can_change_before_the_flush(version: str) -> None:
    compare(
        version,
        """
        local left,right
        local function change() left=9 right=10 return 11 end
        local function build() return {left,right,change(),left,right} end
        local t=build()
        print(t[1],t[2],t[3],t[4],t[5],left,right)
        """,
    )
