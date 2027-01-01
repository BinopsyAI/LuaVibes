"""Preserve a LuaJIT call result that occupies a local slot across an early return."""

from __future__ import annotations

import pytest
from pattern_compilers import Compiler

from luavibes import compare_chunks, reconstruct
from luavibes.jit.disasm import listing

CALL = 'gate.check("key", convert(item))'
CONTINUATION = 'ops.use("first", "second", {value = item}); return result'
WRITERS = (
    "luajit-v2.0",
    "luajit-fr1",
    "luajit-v2.1",
    "luajit-2024-01-fr1",
    "luajit-2024-01-fr2",
)


@pytest.fixture(params=WRITERS)
def writer(request: pytest.FixtureRequest) -> Compiler:
    compiler = Compiler("luajit", request.param, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("local LuaJIT compiler unavailable")
    return compiler


def recover_exact(writer: Compiler, text: str, mode: str) -> str:
    source = f"local ops = ...; return function(result, item, ...) {text} end"
    compiler = Compiler(writer.family, writer.release, mode)
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True).source
    assert compare_chunks(original, compiler.compile(recovered)).status == "exact", recovered
    assert writer.dump(recovered) == writer.dump(source), recovered
    return recovered


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize(
    ("call", "prefix", "test", "suffix"),
    [
        pytest.param(CALL, "", "not ", CONTINUATION, id="open-tail"),
        pytest.param(CALL, "", "", CONTINUATION, id="positive-test"),
        pytest.param(
            CALL, "", "", CONTINUATION.replace(".use", ":use"), id="positive-method-continuation"
        ),
        pytest.param(CALL, "", "", "return function() end", id="positive-closure-continuation"),
        pytest.param(
            'gate:check("key", false, convert(result, item))',
            "",
            "not ",
            CONTINUATION,
            id="method-fixed-prefix",
        ),
        pytest.param('gate.check("key", ...)', "", "not ", "return result", id="open-vararg"),
        pytest.param(
            "gate.check(argument, convert(item))",
            "local argument = prepare(item); ",
            "not ",
            CONTINUATION,
            id="saved-argument",
        ),
        pytest.param(
            'gate.check("key", (convert(item)))', "", "not ", CONTINUATION, id="fixed-arity"
        ),
    ],
)
def test_guard_keeps_saved_call_result(
    writer: Compiler, mode: str, call: str, prefix: str, test: str, suffix: str
) -> None:
    recovered = recover_exact(
        writer, f"{prefix}local ready = {call}; if {test}ready then return end; {suffix}", mode
    )
    assert recovered.count("local ") == 2 + bool(prefix)
    call_start = call.split("(")[0]
    assert recovered.index(f"{call_start}(") < recovered.index("if ")


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize("test", ("", "not "), ids=("positive", "negative"))
def test_guard_rejoins_inline_call(writer: Compiler, mode: str, test: str) -> None:
    recovered = recover_exact(writer, f"if {test}{CALL} then return end; {CONTINUATION}", mode)
    assert f'if {test}gate.check("key", convert(' in recovered
    assert recovered.count("local ") == 1


def test_positive_inline_guard_with_upvalue_store(writer: Compiler) -> None:
    recovered = recover_exact(
        writer,
        "if gate.ready() then return end; ops = true; return result",
        "strip",
    )
    assert "if gate.ready() then" in recovered
    assert recovered.count("local ") == 1


def test_early_guard_records_distinct_negative_test_slots(writer: Compiler) -> None:
    for saved in (False, True):
        binding = f"local ready = {CALL}; " if saved else ""
        test = "ready" if saved else CALL
        chunk = writer.compile(
            "local ops = ...; return function(result, item) "
            f"{binding}if not {test} then return end; {CONTINUATION} end"
        )
        code = listing(chunk)["functions"][1]["instructions"]
        call, check, jump, early_return, next_call = code[6:11]
        assert [op["name"] for op in (call, check, jump, early_return, next_call)] == [
            "CALLM",
            "IST",
            "JMP",
            "RET0",
            "UGET",
        ]
        assert (call["a"], call["b"], check["d"]) == (2, 2, 2)
        assert jump["a"] == next_call["a"] == 2 + saved
