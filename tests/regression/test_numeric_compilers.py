"""Some patch releases distinguish an unused declaration from a vararg access."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct, verify


@pytest.mark.parametrize("family", ["puc", "float32"])
@pytest.mark.parametrize("release", ["5.3.0", "5.3.1", "5.3.2", "5.3.3", "5.3.4", "5.3.5", "5.3.6"])
@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_vararg_declaration_and_calling_convention(family: str, release: str, mode: str) -> None:
    compiler = Compiler(family, release, mode)
    try:
        compiler.provenance()
    except (ValueError, OSError):
        pytest.skip("optional patch compiler")
    source = "local function unused(x,...) return x end\nprint(debug.getinfo(unused,'u').isvararg,unused(17,23))"
    c = compiler.compile(source)
    result = reconstruct(c)
    assert c.main.children[0].flags == (2 if release in ("5.3.2", "5.3.3") else 1)
    assert "..." in result.source
    command = runtime(compiler)
    assert (
        execute(command, result.source.encode())
        == execute(command, source.encode())
        == (b"true\t17\n", b"")
    )
    simple = compiler.compile("return function(x,...) return x end")
    recovered = reconstruct(simple)
    assert compare_chunks(simple, compiler.compile(recovered.source)).status == "exact"
    assert not compare_chunks(simple, compiler.compile("return function(x) return x end")).passed
    check = verify(simple, recovered)
    assert check.passed
