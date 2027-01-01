"""Round trips for private arithmetic operands and the first 16 list fields."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct

PUC = ("puc", "5.1.5")
PROFILES = [
    PUC,
    ("luajit", "luajit-v2.0"),
    ("luajit", "luajit-v2.1"),
    ("luajit", "luajit-fr1"),
]
CHOICE = "(take and f(1) or f(2))"

HARNESS = """
local machine = (function()
SOURCE
end)()
local function number(x)
    return type(x) == "table" and x.value or x
end
local mt = {
    __add = function(a, b)
        a, b = number(a), number(b)
        print("add", a, b)
        return a + b
    end,
    __unm = function(a)
        print("negate", a.value)
        return -a.value
    end,
    __tostring = function(a) return "value " .. a.value end,
}
for _, boxed in ipairs({false, true}) do
    local function f(n)
        print("call", n)
        if n == 30 then return 30, nil, 32 end
        if boxed and n <= 2 then return setmetatable({value = n * 2}, mt) end
        return n * 2
    end
    for _, take in ipairs({false, true}) do
        RESULT = nil
        local result = machine(take, f)
        print("global", RESULT)
        if type(result) == "table" then
            print("fields", result.tag, result.score, result.child and result.child.score)
            for i = 1, 20 do print("item", i, result[i]) end
        elseif type(result) == "function" then
            print("captured", result())
        else
            print("result", result)
        end
    end
end
"""


def _check(profile, mode, body):
    compiler = Compiler(*profile, mode)
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler")
    source = "return function(take, f) " + body + " end"
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True)
    rebuilt = compiler.compile(recovered.source)
    assert compare_chunks(original, rebuilt).status == "exact"
    vm = runtime(compiler)
    original_output = execute(vm, HARNESS.replace("SOURCE", source).encode())
    assert b"call\t2\n" in original_output[0] and b"call\t1\n" in original_output[0]
    assert execute(vm, HARNESS.replace("SOURCE", recovered.source).encode()) == original_output
    return original, rebuilt


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize(
    "body",
    (
        f"RESULT = {CHOICE} + 3; return true",
        f"RESULT = -{CHOICE}; return true",
        f"RESULT = f(9) + {CHOICE}; return true",
        f"RESULT = {CHOICE} + 3; local x = 5; return function() return x end",
        f"local x = {CHOICE}; RESULT = x + 3; return true",
        f"local x = {CHOICE}; local function read() return x end; RESULT = x + 3; return read",
    ),
)
def test_global_arithmetic_window(profile, mode, body):
    _check(profile, mode, body)


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize(
    "body",
    (
        f"return {{child = {{score = {CHOICE} + 3}}}}",
        f"return {{score = -{CHOICE}}}",
        f"return {{score = {CHOICE} + 3, tag = 4}}",
        f"return {{tag = f(7), child = {{score = {CHOICE} + f(9)}}}}",
        f"local x = {CHOICE}; return {{child = {{score = x + 3}}}}",
    ),
)
def test_private_named_arithmetic_value(mode, body):
    _check(PUC, mode, body)


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize("open_tail", (False, True))
@pytest.mark.parametrize("width", (15, 16))
def test_first_mixed_list_flush(mode, open_tail, width):
    entries = ["tag=4", CHOICE, *map(str, range(3, width + 2))]
    if open_tail:
        entries.append("f(30)")
    original, rebuilt = _check(PUC, mode, "return {" + ", ".join(entries) + "}")
    for chunk in (original, rebuilt):
        ops = listing(chunk)["functions"][1]["instructions"]
        (table,) = (row for row in ops if row["name"] == "NEWTABLE")
        (flush,) = (row for row in ops if row["name"] == "SETLIST")
        assert table["b"] == width and table["c"] == 1
        assert flush["b"] == (0 if open_tail else width) and flush["c"] == 1
