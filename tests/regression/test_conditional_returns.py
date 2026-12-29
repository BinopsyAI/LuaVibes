"""Keep conditional return arms evidenced by a compiler's dead separator."""

from __future__ import annotations

import pytest
from pattern_compilers import Compiler

from luavibes import Chunk, compare_chunks, reconstruct
from luavibes.jit.opcodes import decode
from luavibes.jit.reader import JitPrototype

TEST = "(left and left ~= 17) or not (right and right ~= 31)"


@pytest.fixture(params=["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
def compiler(request: pytest.FixtureRequest) -> Compiler:
    writer = Compiler("luajit", request.param, "strip")
    try:
        writer.provenance()
    except OSError:
        pytest.skip(f"optional compiler unavailable for {writer.name}")
    return writer


@pytest.mark.parametrize("alternative", ("return nil", "return false", "return"))
def test_explicit_terminal_else(compiler: Compiler, alternative: str) -> None:
    source = f"""
        return function(payload, left, right)
            if {TEST} then
                return payload
            else
                {alternative}
            end
        end
    """
    original = compiler.compile(source)
    child = original.main.children[0]
    assert isinstance(child, JitPrototype)
    names = [op.name for op in decode(child, original.version)]
    assert names.count("JMP") == 5
    assert names[-1] == "RET0"
    result = reconstruct(original, function="main.0")
    assert "\n  else\n" in result.source
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"


def test_following_return_has_no_else(compiler: Compiler) -> None:
    source = f"""
        return function(payload, left, right)
            if {TEST} then
                return payload
            end
            return nil
        end
    """
    original = compiler.compile(source)
    result = reconstruct(original, function="main.0")
    assert "\n  else\n" not in result.source
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"


def test_join_requires_native_jump_evidence(
    compiler: Compiler, monkeypatch: pytest.MonkeyPatch
) -> None:
    from luavibes.jit import lower

    source = (
        f"return function(payload, left, right) "
        f"if {TEST} then return payload else return false end end"
    )
    original = compiler.compile(source)
    convert = lower.lower

    def remove_separator(chunk: Chunk) -> Chunk:
        normalized = convert(chunk)
        jumps = normalized.main.jit_jump_bases
        jumps.pop(max(jumps))
        return normalized

    monkeypatch.setattr(lower, "lower", remove_separator)
    result = reconstruct(original, function="main.0")
    assert "\n  else\n" not in result.source
    assert compare_chunks(original, compiler.compile(result.source)).passed
