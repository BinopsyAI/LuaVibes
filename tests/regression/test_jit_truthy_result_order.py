"""Keep the native true and false loads in LuaJIT short-circuit results."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(
    params=(
        ("luajit", "luajit-v2.0"),
        ("luajit", "luajit-fr1"),
        ("luajit", "luajit-v2.1"),
        ("target", RELEASES["5.1"][0]),
        ("target", RELEASES["5.4"][0]),
    )
)
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    writer = Compiler(*request.param, mode)
    try:
        writer.provenance()
    except OSError:
        pytest.skip(f"optional compiler {writer.name}")
    return writer


def recover(compiler: Compiler, source: str) -> str:
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True)
    assert recovered.generated_functions == 0
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    if compiler.mode == "strip" and compiler.family == "luajit":
        assert compiler.dump(recovered.source) == compiler.dump(source)
    return recovered.source


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize(
    "value",
    (
        "a and b and true or false",
        "not a and b and true or false",
        "a and not b and true or false",
        "not a and not b and true or false",
        "(a or b) and true or false",
        "a or b and true or false",
    ),
)
def test_boolean_literal_return(compiler: Compiler, value: str) -> None:
    source = "local a,b=...; return " + value
    assert "and true" in recover(compiler, source)


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize(
    "body",
    (
        "return a and b == 3",
        "local r; if a and b then r = true else r = false end; return r",
    ),
)
def test_implicit_materialization_and_explicit_assignment(compiler: Compiler, body: str) -> None:
    recover(compiler, "local a,b=...;" + body)


@pytest.mark.parametrize("mode", ("strip", "debug"))
def test_copied_truthy_operand_and_rebinding(compiler: Compiler) -> None:
    source = """
return function(a, b, observer)
    a, b = observer(a, b)
    return a or b and true or false
end
"""
    recovered = recover(compiler, source)
    checks = """
local marker, calls = {}, 0
local function observer(a, b)
    calls = calls + 1
    return b, a, "unused"
end
local run = make()
local function check(expected, ...)
    assert(select("#", ...) == 1 and (...) == expected)
end
check(marker, run(false, marker, observer))
check(true, run(marker, nil, observer))
check(false, run(nil, nil, observer))
check(false, run(false, false, observer))
check(true, run(0, false, observer))
check("", run(nil, "", observer))
assert(calls == 6)
"""
    for text in (source, recovered):
        program = f"local function make()\n{text}\nend\n{checks}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")


@pytest.mark.parametrize("mode", ("strip", "debug"))
def test_following_lookup_and_call_keep_order_and_arity(compiler: Compiler) -> None:
    source = """
return function(a, b, row)
    return a and b and true or false, row:observe()
end
"""
    recovered = recover(compiler, source)
    checks = """
local event, marker = "", {}
local run = make()
local row = setmetatable({}, {__index = function(self, key)
    assert(key == "observe")
    event = event .. "lookup,"
    return function(receiver)
        assert(receiver == self)
        event = event .. "call,"
        return nil, marker
    end
end})
local function check(expected, ...)
    assert(select("#", ...) == 3)
    local value, missing, last = ...
    assert(value == expected and missing == nil and last == marker)
end
check(false, run(nil, marker, row))
check(false, run(false, marker, row))
check(false, run(marker, nil, row))
check(false, run(marker, false, row))
check(true, run(0, "", row))
assert(event == string.rep("lookup,call,", 5))
"""
    for text in (source, recovered):
        program = f"local function make()\n{text}\nend\n{checks}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
