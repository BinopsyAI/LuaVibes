"""Keep an existing destination when returning a short-circuit reassignment."""

import pytest
from pattern_compilers import Compiler

from luavibes import compare_chunks, reconstruct


@pytest.mark.parametrize("mode", ("debug", "strip"))
@pytest.mark.parametrize(
    ("update", "finish"),
    (
        ("r = H and I", "return r"),
        ("r = H or I()", "return r"),
        ("r = H or I and J()", "return r"),
        ("r = H and I and J", "return r, K()"),
        ("r = H and I and J", "local scratch = K(); return r, scratch"),
        ("", "return H and I and J"),
    ),
)
def test_short_circuit_return_binding(mode: str, update: str, finish: str) -> None:
    compiler = Compiler("target", "5.1.5", mode)
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    original = compiler.compile(f"return function(x) local r = G; {update}\n{finish} end")
    recovered = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
