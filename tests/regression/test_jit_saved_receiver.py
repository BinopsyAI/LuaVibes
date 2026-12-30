"""LuaJIT's closure descriptors preserve frame slots for captures."""

import pytest
from build_dialects import HISTORICAL, NATIVE_JIT, OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct, references


@pytest.fixture(params=[*NATIVE_JIT, *HISTORICAL])
def jit(request):
    if not (OUT / request.param / "build.json").is_file():
        pytest.skip("optional compiler")
    return Compiler("luajit", request.param, "strip")


@pytest.mark.parametrize(
    "declaration,expected",
    [
        ("local x=...", "assert(read()==9)"),
        ("local function x() return 9 end", "assert(read()()==9)"),
    ],
)
def test_saved_receiver_before_captured_declaration(jit, declaration, expected):
    original = jit.compile(
        f"local t=holder; t.v=build(); {declaration}; return function() return x end"
    )
    rebuilt = reconstruct(original, strict=True)
    assert compare_chunks(original, jit.compile(rebuilt.source)).status == "exact"
    assert [(uv.instack, uv.index, uv.kind) for uv in original.main.children[-1].upvalues] == [
        (True, 1, 1)
    ]
    assert any(
        row["role"] == "capture" and row["target"] == "R1"
        for row in references(original)["functions"][0]["references"]
    )
    for text in (
        f"local t=holder; t.v=build(); {declaration}; return function() return x end",
        rebuilt.source,
    ):
        harness = (
            "holder={}; function build() return 7 end\nlocal read=(function(...)\n"
            + text
            + "\nend)(9)\nassert(holder.v==7)\n"
            + expected
        )
        assert execute(runtime(jit), harness.encode()) == (b"", b"")
