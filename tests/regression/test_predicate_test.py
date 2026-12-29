"""Keep a materialized boolean when a separate test consumes its result."""

from __future__ import annotations

import pytest
from build_dialects import LNUM, NATIVE_JIT
from pattern_compilers import Compiler
from targets import RELEASES

from luavibes import compare_chunks, reconstruct

PROFILES = [
    *(("target", release) for release, _ in RELEASES.values()),
    *(("lnum", release) for release in (*LNUM, "lnum32-float")),
    *(("luajit", release) for release in NATIVE_JIT),
]


@pytest.mark.parametrize(("family", "version"), PROFILES)
@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_predicate_materialization_before_test(family: str, version: str, mode: str) -> None:
    compiler = Compiler(family, version, mode)
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    for negative in (False, True):
        condition = "not predicate" if negative else "predicate"
        operator = "or" if negative else "and"
        for separate in (False, True):
            expr = "((x or not y) == z)"
            if separate:
                body = (
                    f"local predicate = {expr}\n"
                    f"if {condition} then predicate = x end\n"
                    "return predicate"
                )
            else:
                body = f"return {expr} {operator} x"
            original = compiler.compile(f"return function(x,y,z) {body} end")
            result = reconstruct(original, strict=True)
            assert ("if " in result.source) == separate
            assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
