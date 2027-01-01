"""Lua 5.1 statement copies and short-circuit expression controls."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(
    params=[
        ("target", RELEASES["5.1"][0]),
        ("lnum", "lnum32"),
        ("lnum", "lnum32-float"),
        ("lnum", "lnum64"),
    ],
    ids=lambda target: target[1],
)
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    result = Compiler(*request.param, mode)
    try:
        result.provenance()
    except OSError:
        pytest.skip(f"Optional compiler unavailable for {result.name}")
    return result


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    ("declarations", "explicit"),
    [
        (
            """
            local result
            local received = reader:read("left", "middle", "right")
            if received then result = received else result = "fallback" end
            """,
            True,
        ),
        (
            """
            local received = reader:read("left", "middle", "right")
            local result = received or "fallback"
            """,
            False,
        ),
    ],
    ids=["statement", "expression"],
)
def test_tested_copy_before_tail_call(
    compiler: Compiler, declarations: str, explicit: bool
) -> None:
    source = f"""
        local finish = ...
        return function(reader)
          {declarations}
          return finish(result)
        end
    """
    chunk = compiler.compile(source)
    recovered = reconstruct(chunk).source
    if explicit:
        assert "\n  if " in recovered and "\n  else\n" in recovered
    else:
        assert ' or "fallback"' in recovered
    assert compare_chunks(chunk, compiler.compile(recovered)).status == "exact"


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    ("branch", "expected"),
    [
        (
            "if input then result = input else result = fallback() end",
            b"fallback\tchanged\t1\nfallback\tchanged\t1\nkept\tkept\t0\n",
        ),
        (
            "if not input then result = input else result = fallback() end",
            b"nil\tnil\t0\nfalse\tfalse\t0\nfallback\tchanged\t1\n",
        ),
        (
            "if not input then result = fallback() else result = input end",
            b"fallback\tchanged\t1\nfallback\tchanged\t1\nkept\tkept\t0\n",
        ),
        (
            "if input then result = fallback() else result = input end",
            b"nil\tnil\t0\nfalse\tfalse\t0\nfallback\tchanged\t1\n",
        ),
    ],
    ids=["truthy-copy-first", "falsy-copy-first", "truthy-copy-last", "falsy-copy-last"],
)
def test_explicit_copy_keeps_effectful_arm(
    compiler: Compiler, branch: str, expected: bytes
) -> None:
    source = f"""
        return function(input)
          local result
          local calls = 0
          local function fallback()
            calls = calls + 1
            return "fallback"
          end
          local function observe()
            if result == "fallback" then
              result = "changed"
            end
            return result, calls
          end
          {branch}
          return result, observe
        end
    """
    chunk = compiler.compile(source)
    recovered = reconstruct(chunk).source
    assert compare_chunks(chunk, compiler.compile(recovered)).status == "exact"

    try:
        command = runtime(compiler)
    except OSError:
        pytest.skip(f"Optional interpreter unavailable for {compiler.name}")
    driver = """
        local select_value = assert(loadstring(io.read("*a")))()
        local function inspect(input)
          local result, observe = select_value(input)
          print(result, observe())
        end
        inspect(nil)
        inspect(false)
        inspect("kept")
    """
    command = [*command[:-1], "-e", driver]
    assert execute(command, source.encode()) == (expected, b"")
    assert execute(command, recovered.encode()) == (expected, b"")


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_copy_else_arm_after_short_circuit(compiler: Compiler) -> None:
    chunk = compiler.compile("""
        return function(input, alternative, fallback)
          local result
          if not input then
            result = alternative or fallback()
          else
            result = input
          end
          return result
        end
    """)
    recovered = reconstruct(chunk).source
    assert "\n  if not " in recovered and "\n  else\n" in recovered
    assert compare_chunks(chunk, compiler.compile(recovered)).status == "exact"
