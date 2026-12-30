"""Compiler register order for comparisons against materialized constants."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, listing, reconstruct


@pytest.mark.parametrize("version", ["5.4", "5.5"])
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    "body",
    [
        "return t.x > 65535",
        "if t.x >= 1965 then t.x=0 end",
        "return f() > 4.25",
        "return t.x >= 1.0e10",
        "return 65535 < t.x",
        "return 4096 <= f()",
        "return t.x < 127",
        "return f() <= 1.25",
    ],
)
def test_literal_load_keeps_operand_order(version: str, mode: str, body: str) -> None:
    compiler = Compiler("target", RELEASES[version][0], mode)
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    chunk = compiler.compile(f"return function(t,f) {body} end")
    result = reconstruct(chunk, strict=True)
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
    if "t.x > 65535" in body:
        ops = listing(chunk)["functions"][1]["instructions"]
        assert [op["name"] for op in ops[:3]] == ["GETFIELD", "LOADI", "LT"]
        assert ".x > 65535" in result.source
        for src in ("return function(t) return t.x > 65535 end", result.source):
            code = f"""
            local n = 0
            local value = setmetatable({{}}, {{__lt=function(a,b)
              assert(a==65535 and type(b)=="table")
              return true
            end}})
            local t = setmetatable({{}}, {{__index=function() n=n+1; return value end}})
            local run=(function() {src} end)()
            assert(run(t) and n==1)
            assert(run({{x=0/0}})==false)
            """
            assert execute(runtime(compiler), code.encode()) == (b"", b"")
