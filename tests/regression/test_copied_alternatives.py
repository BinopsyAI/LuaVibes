"""Retain a scratch window shared by consecutive value-producing tests."""

import pytest
from pattern_compilers import Compiler

from luavibes import compare_chunks, reconstruct


@pytest.mark.parametrize("mode", ("debug", "strip"))
@pytest.mark.parametrize(
    "value",
    ("G and H and I", "G or H and I", "G or H or I", "G and (H or I)", "G or H or I or J"),
)
def test_testset_alternatives_share_scratch(mode: str, value: str) -> None:
    compiler = Compiler("target", "5.1.5", mode)
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    original = compiler.compile(f"return function(x) x = {value}; return x end")
    result = reconstruct(original, strict=True)
    assert "if " not in result.source
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
