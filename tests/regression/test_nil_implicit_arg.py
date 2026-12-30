"""Retain the read-only implicit arg slot in Lua 5.1 vararg functions."""

import pytest
from pattern_compilers import Compiler
from targets import ARTIFACTS
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.mark.parametrize(
    ("family", "version"),
    (("target", "5.1.5"), ("lnum", "lnum32"), ("lnum", "lnum64"), ("lnum", "lnum32-float")),
)
@pytest.mark.parametrize(
    "body",
    (
        "return arg, ...",
        "return ..., arg",
        "local copy = arg; return copy, ...",
        "if ... then return arg end; return arg, ...",
        "if false then print(...) end; return arg",
    ),
)
@pytest.mark.parametrize("infer_names", (False, True))
def test_read_only_nil_implicit_arg(
    family: str, version: str, body: str, infer_names: bool
) -> None:
    compiler = Compiler(family, version, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    original = compiler.compile(f"return function(x, ...) {body} end")
    assert original.main.children[0].flags == 3
    result = reconstruct(original, strict=True, infer_names=infer_names)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize(
    ("body", "expected"),
    (
        ("return arg, ...", b"4\nnil\tfalse\tnil\t17\n"),
        ("arg = 9; return arg, ...", b"4\n9\tfalse\tnil\t17\n"),
        ("local function read() return arg end; return read(), ...", b"4\nnil\tfalse\tnil\t17\n"),
    ),
)
def test_nil_implicit_arg_and_varargs_at_runtime(body: str, expected: bytes) -> None:
    lua = ARTIFACTS / "x86_64" / "5.1" / "lua"
    if not lua.is_file() or not lua.with_name("luac").is_file():
        pytest.skip("optional interpreter unavailable")
    source = f"return function(x, ...) {body} end"
    compiler = Compiler("target", "5.1.5", "strip")
    result = reconstruct(compiler.compile(source), strict=True)
    program = """
local function show(...)
  print(select("#", ...))
  print(...)
end
show(run(99, false, nil, 17))
"""
    for text in source, result.source:
        data = ("local run = (function()\n" + text + "\nend)()\n" + program).encode()
        assert execute([str(lua), "-"], data) == (expected, b"")
