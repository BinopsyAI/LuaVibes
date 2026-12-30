"""Return elided entry nils without adding a local to the result window."""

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
    "source",
    (
        "local outer = 7; return function() return nil, outer end",
        "local outer = 7; return function() return nil, nil, outer, nil end",
        "local outer = 7; return function(...) return nil, outer, ... end",
        "return function(outer) return nil, nil, outer() end",
        "local outer = 7; return function() local x; return x, outer end",
        "local outer = 7; return function() local x; return function() return x end, outer end",
        "local outer = 7; return function(x) x = nil; return x, outer end",
    ),
)
def test_initial_nil_results(family: str, version: str, source: str) -> None:
    compiler = Compiler(family, version, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"


def test_elided_nil_results_keep_arity_and_call_order() -> None:
    lua = ARTIFACTS / "x86_64" / "5.1" / "lua"
    if not lua.is_file() or not lua.with_name("luac").is_file():
        pytest.skip("optional interpreter unavailable")
    source = """local function get()
  print("get")
  return false, nil, 17
end
return function() return nil, nil, get() end"""
    original = Compiler("target", "5.1.5", "strip").compile(source)
    rebuilt = reconstruct(original, strict=True)
    program = """
local function show(...)
  print(select("#", ...))
  print(...)
end
show(run())
"""
    for text in source, rebuilt.source:
        data = ("local run = (function()\n" + text + "\nend)()\n" + program).encode()
        assert execute([str(lua), "-"], data) == (b"get\n5\nnil\tnil\tfalse\tnil\t17\n", b"")
