"""Recover private call arguments in registers captured by later closures."""

import pytest
from pattern_compilers import Compiler

from luavibes import compare_chunks, listing, reconstruct


@pytest.fixture(params=[("target", "5.1.5"), ("lnum", "lnum32")])
def compiler(request) -> Compiler:
    family, release = request.param
    compiler = Compiler(family, release, "strip")
    try:
        compiler.provenance()
    except OSError:
        if family == "target":
            raise
        pytest.skip("optional LNUM32 compiler unavailable")
    return compiler


@pytest.mark.parametrize(
    ("body", "load_windows", "arity"),
    [
        ("out[i] = pack(nil, nil, nil)", [(1, 3)], 3),
        ("out[i] = pack(i, nil, nil)", [(2, 3)], 3),
        ("out[i] = pack(nil, nil, i, nil, nil)", [(1, 2), (4, 5)], 5),
        ("local x, y; out[i] = pack(x, y, nil, nil); out[-i] = x or y", [(3, 4)], 4),
    ],
)
def test_nil_call_arguments_before_later_captures(
    compiler: Compiler, body: str, load_windows: list[tuple[int, int]], arity: int
) -> None:
    original = compiler.compile(
        f"""
        local limit = 5
        local out = {{}}
        local function pack(...) return {{n = select("#", ...), ...}} end
        for i = 1, limit do
            {body}
        end
        local a, b, c, d, e, f, g, h, j, k, m = 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
        return function() return out, a, b, c, d, e, f, g, h, j, k, m end
        """
    )
    instructions = listing(original)["functions"][0]["instructions"]
    prep = next(i for i, op in enumerate(instructions) if op["name"] == "FORPREP")
    latch = next(i for i, op in enumerate(instructions) if op["name"] == "FORLOOP")
    loop = instructions[prep + 1 : latch]
    call = next(op for op in loop if op["name"] == "CALL")
    base = call["a"]
    assert (call["b"], call["c"]) == (arity + 1, 2)
    assert [
        (op["a"] - base, op["b"] - base)
        for op in loop
        if op["name"] == "LOADNIL" and op["a"] > base
    ] == load_windows
    closure = next(op for op in instructions[latch + 1 :] if op["name"] == "CLOSURE")
    assert set(range(base, base + arity + 1)) <= set(closure["reads"])

    result = reconstruct(original, strict=True)
    assert result.generated_functions == 0
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    call_line = next(line for line in result.source.splitlines() if "] = " in line and "(" in line)
    assert call_line.count("nil") == sum(end - start + 1 for start, end in load_windows)
    if body.startswith("local"):
        assert any(
            line.startswith("  local ") and "= nil" in line for line in result.source.splitlines()
        )
