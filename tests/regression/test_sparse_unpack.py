"""LuaJIT source and dumps must agree on the border of a growing sparse table."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct
from luavibes.jit.opcodes import decode
from luavibes.jit.reader import JitPrototype

WRITE_TAIL = "t[{tail}] = current"


@pytest.fixture
def compiler() -> Compiler:
    writer = Compiler("luajit", "luajit-v2.0", "strip")
    try:
        writer.provenance()
    except OSError:
        pytest.skip("optional LuaJIT 2.0 compiler")
    return writer


def _fixture(width: int, *, grow_twice: bool = True) -> str:
    holes = ", nil" * (width - 2)
    late_write = WRITE_TAIL.format(tail=width + 2) if grow_twice else ""
    return f"""
        return function(first, second, third, extra)
            local result
            do
                local t = {{first{holes}, 23}}
                local current = adjust(second) or 11
                t[2] = current
                t[3] = third
                t[{width + 1}] = extra
                current = produce() or "final"
                {late_write}
                result = t
            end
            return observe:values(unpack(result))
        end
    """


@pytest.mark.parametrize("width", [4, 8, 16, 32])
def test_serialized_array_border(compiler: Compiler, width: int) -> None:
    source = _fixture(width)
    original = compiler.compile(source)
    child = original.main.children[0]
    assert isinstance(child, JitPrototype)
    tdup = next(op.pc + 1 for op in decode(child, original.version) if op.name == "TDUP")
    recovered = reconstruct(original, function="main.0")
    assert "[2] = nil" in recovered.source
    assert [d.pc for d in recovered.diagnostics if d.code == "serialized-array-border"] == [tdup]
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    assert recovered.source_map
    text_lines = recovered.source.splitlines()
    assert any(
        "[2] = nil" in text and row["start_pc"] <= tdup <= row["end_pc"]
        for text, row in zip(text_lines, recovered.source_map["lines"], strict=True)
    )

    # Both functions originate in this test. Compare the resident recovered
    # function to the original after its table template went through the dump.
    harness = f"""
        function adjust(value) return value end
        function produce() return false end
        observe = {{ values = function(self, ...) return select("#", ...), select({width + 2}, ...) end }}
        local original = assert(loadstring(string.dump((function() {source} end)())))
        local recovered = (function() {recovered.source} end)()
        for vector = 0, 15 do
            local input = {{}}
            for i = 1, 4 do
                if math.floor(vector / 2^(i - 1)) % 2 == 1 then input[i] = true end
            end
            local before_n, before_last = original(unpack(input, 1, 4))
            local after_n, after_last = recovered(unpack(input, 1, 4))
            assert(before_n == after_n and before_last == after_last)
        end
        if {width} == 4 then
            local n, last = recovered(true, true, true, nil)
            assert(n == 6 and last == "final")
        end
    """
    assert execute(runtime(compiler), harness.encode()) == (b"", b"")


@pytest.mark.parametrize("width,grow_twice", [(4, False), (6, True)])
def test_sparse_template_spelling_requires_evidence(
    compiler: Compiler, width: int, grow_twice: bool
) -> None:
    result = reconstruct(
        compiler.compile(_fixture(width, grow_twice=grow_twice)), function="main.0"
    )
    assert not any(d.code == "serialized-array-border" for d in result.diagnostics)
    assert "[2] = nil" not in result.source
