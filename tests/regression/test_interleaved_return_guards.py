"""Recover value-preserving Lua 5.1 short circuits at a shared return."""

from __future__ import annotations

import pytest
from pattern_compilers import Compiler
from runtime_engines import engine_path
from validate import execute

from luavibes import compare_chunks, reconstruct

DISJUNCTION = "first(a) or (b == 1 and second(a)) or (b ~= 1 and third(a))"
CONJUNCTION = "first(a) and (b == 1 or second(a)) and (b ~= 1 or third(a))"
COPY_GATE = "first(a) or (b == 1 and second(a)) or (c and b ~= 1 and third(a))"


@pytest.fixture(params=("lua51", "lnum32-float"))
def compiler(request: pytest.FixtureRequest) -> tuple[Compiler, str]:
    profile = request.param
    writer = (
        Compiler("target", "5.1.5", "strip")
        if profile == "lua51"
        else Compiler("lnum", profile, "strip")
    )
    try:
        writer.provenance()
    except OSError:
        pytest.skip(f"optional {profile} compiler unavailable")
    return writer, profile


@pytest.mark.parametrize(
    "expression",
    [
        DISJUNCTION,
        CONJUNCTION,
        "(b == 1 and first(a)) or (b ~= 1 and third(a))",
        "(first(a) and second(a)) or (b == 1 and third(a))",
        "(a < b and first(a)) or (b <= a and second(a)) or (b ~= 2 and third(a))",
        COPY_GATE,
        "first(a) or (b == 1 and second(a)) or (a and b ~= 1 and third(a)) or (b == 3 and first(a))",
        "a or (b == 1 and second(a)) or (b ~= 1 and third(a))",
        "first(a) or (b == 1 and second(a)) or (b ~= 1 and nil)",
        "first(a) and (b == 1 or second(a)) and (b ~= 1 or 0)",
    ],
)
def test_return_join_recompiles_exactly(compiler: tuple[Compiler, str], expression: str) -> None:
    writer, _ = compiler
    original = writer.compile(f"return function(a, b, c) return {expression} end")
    recovered = reconstruct(original, strict=True)
    assert "skip_to" not in recovered.source
    assert "  return " in recovered.source
    assert compare_chunks(original, writer.compile(recovered.source)).status == "exact"


@pytest.mark.parametrize("expression", [DISJUNCTION, CONJUNCTION, COPY_GATE])
def test_return_join_preserves_operand_and_call_order(
    compiler: tuple[Compiler, str], expression: str
) -> None:
    writer, profile = compiler
    try:
        interpreter = engine_path(profile)
    except OSError:
        pytest.skip(f"optional {profile} interpreter unavailable")
    original = writer.compile(f"return function(a, b, c) return {expression} end")
    recovered = reconstruct(original, strict=True)
    if expression == CONJUNCTION:
        expected = """
        if not first_value then return first_value, "F" end
        if b == 1 then return third_value, "FT" end
        if not second_value then return second_value, "FS" end
        return true, "FS"
        """
    else:
        check_copy = "if not c then return c, calls end" if expression == COPY_GATE else ""
        expected = f"""
        if first_value then return first_value, "F" end
        local calls = "F"
        if b == 1 then
          calls = "FS"
          if second_value then return second_value, calls end
        end
        {check_copy}
        if b == 1 then return false, calls end
        return third_value, "FT"
        """
    fixture = f"""
    local run = (function()
      {recovered.source}
    end)()
    local token = {{}}
    local values = {{[2] = false, [3] = 0, [4] = "", [5] = true, [6] = token}}
    local modes = {{[2] = false, [3] = 1, [4] = 2, [5] = token}}
    local function expect(first_value, second_value, third_value, b, c)
      {expected}
    end
    local function verify(expected_value, ...)
      assert(select("#", ...) == 1)
      assert((...) == expected_value)
    end
    for i = 1, 6 do
      for j = 1, 6 do
        for k = 1, 6 do
          for m = 1, 5 do
            local calls = ""
            local function record(letter, value)
              return function(arg)
                assert(arg == token)
                calls = calls .. letter
                return value, "discarded"
              end
            end
            first = record("F", values[i])
            second = record("S", values[j])
            third = record("T", values[k])
            for n = 1, 6 do
              local expected_value, expected_calls =
                expect(values[i], values[j], values[k], modes[m], values[n])
              calls = ""
              verify(expected_value, run(token, modes[m], values[n]))
              assert(calls == expected_calls)
            end
          end
        end
      end
    end
    """
    stdout, stderr = execute([str(interpreter), "-"], fixture.encode())
    assert (stdout, stderr) == (b"", b"")


@pytest.mark.parametrize(
    ("body", "preserved"),
    [
        (
            "local r = first(a); if r then return r end; "
            "if b == 1 then r = second(a); if r then return r end end; "
            "return b ~= 1 and third(a)",
            "if ",
        ),
        (
            "local r; if a then r = false else r = true end; return r",
            "else",
        ),
        (
            "return first(a) or (b == 1 and second(a)) or (b and third(a))",
            " and third(",
        ),
    ],
)
def test_return_join_leaves_distinct_control_flow(
    compiler: tuple[Compiler, str], body: str, preserved: str
) -> None:
    writer, _ = compiler
    original = writer.compile(f"return function(a, b) {body} end")
    recovered = reconstruct(original, strict=True)
    assert preserved in recovered.source
    assert compare_chunks(original, writer.compile(recovered.source)).status == "exact"
