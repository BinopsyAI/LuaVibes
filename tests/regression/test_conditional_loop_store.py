"""Recover indexed default assignments before the next expression reuses the RHS slot."""

import re

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

FUSED = re.compile(r"(?m)^\s*(\w+\[\w+\]) = \1 or \{\}$")
SAVED = re.compile(r"(?m)^\s*local (\w+) = .* or .+\n\s*\w+\[\w+\] = \1$")


@pytest.fixture(params=[("lnum", "lnum32"), ("puc", "5.1.5")])
def compiler(request):
    writer = Compiler(*request.param, request.node.callspec.params["mode"])
    writer.provenance()
    return writer


def check_round_trip(compiler, source, harness):
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True).source
    assert compare_chunks(original, compiler.compile(recovered)).status == "exact", recovered
    vm = runtime(compiler)
    for program in (source, recovered):
        assert execute(vm, harness.replace("SOURCE", program).encode()) == (b"", b"")
    return recovered


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    ("setup", "loop_vars", "changed", "input_table", "assertions"),
    [
        ("local t,v = ...", "k,row", "t", "{}", "assert(result.a[1] == 21)"),
        (
            "local t,v = ...",
            "k,row",
            "t",
            "{a = false, b = preserved}",
            "assert(result.a[1] == 21 and result.b == preserved and result.b[2] == 22)",
        ),
        (
            "local t,v,k = ...",
            "_,row",
            "k",
            "{}",
            "assert(#result.fixed == 2 and result.fixed[1] + result.fixed[2] == 43)",
        ),
    ],
    ids=["missing-base-capture", "existing-base-capture", "key-capture"],
)
def test_capture_created_after_loop(
    compiler, mode, setup, loop_vars, changed, input_table, assertions
):
    source = f"""
{setup}
for {loop_vars} in pairs(v) do
    t[k] = t[k] or {{}}
    table.insert(t[k], row)
end
return t, function(replacement) {changed} = replacement; return {changed} end
"""
    harness = f"""
local preserved = {{11}}
local input = {input_table}
local result, update = (function(...)
SOURCE
end)(input, {{a = 21, b = 22}}, "fixed")
assert(result == input)
{assertions}
local replacement = {{}}
assert(update(replacement) == replacement)
"""
    assert FUSED.search(check_round_trip(compiler, source, harness))


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_capture_carried_back_through_loop(compiler, mode):
    source = """
local t, rows, key = ...
for _, row in ipairs(rows) do
    local saved = t[key] or {}
    t[key] = saved
    table.insert(t[key], row)
    register(function(new) key = new end)
end
return t
"""
    harness = """
local previous
function register(change) previous = change end
local contents, mutations = {}, 0
local input = setmetatable({}, {
    __index = function(t, k)
        if k == "first" and previous then
            previous("second")
            mutations = mutations + 1
        end
        return contents[k]
    end,
    __newindex = function(t, k, value) contents[k] = value end,
})
local result = (function(...)
SOURCE
end)(input, {1, 2}, "first")
assert(result == input and mutations == 1 and contents.first == contents.second)
assert(contents.first[1] == 1 and contents.second[2] == 2)
"""
    assert SAVED.search(check_round_trip(compiler, source, harness))


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_saved_address_survives_mutation(compiler, mode):
    source = """
local t, rows = ...
for key, row in pairs(rows) do
    local target, index = t, key
    local function change()
        t = {}
        key = "changed"
        return {}
    end
    local saved = t[key] or change()
    target[index] = saved
    table.insert(target[index], row)
end
return t
"""
    harness = """
local input = {}
local result = (function(...)
SOURCE
end)(input, {item = 8})
assert(result ~= input and next(result) == nil)
assert(input.item[1] == 8 and input.changed == nil)
"""
    assert SAVED.search(check_round_trip(compiler, source, harness))


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_result_is_still_live_at_following_call(compiler, mode):
    source = """
local t, rows = ...
for k, row in pairs(rows) do
    local saved = t[k] or {}
    t[k] = saved
    table.insert(saved, row)
end
return t
"""
    harness = """
local result = (function(...)
SOURCE
end)({}, {item = 3})
assert(result.item[1] == 3)
"""
    assert SAVED.search(check_round_trip(compiler, source, harness))


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_indexed_default_before_call(compiler, mode):
    source = """
local t, rows = ...
for k, row in pairs(rows) do
    t[k] = t[k] or {}
    table.insert(t[k], row)
end
return t
"""
    harness = """
local existing = {5}
local result = (function(...)
SOURCE
end)({old = existing}, {old = 10, new = 20})
assert(result.old == existing and result.old[2] == 10 and result.new[1] == 20)
"""
    assert FUSED.search(check_round_trip(compiler, source, harness))


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_rhs_binding_is_retained_for_closure(compiler, mode):
    source = """
local t, key, row = ...
local saved = t[key]
if not saved then saved = {} end
t[key] = saved
local capture = function() return saved end
table.insert(t[key], row)
return capture
"""
    harness = """
local input = {}
local capture = (function(...)
SOURCE
end)(input, "key", 10)
local value = input.key
input.key = false
assert(capture() == value and value[1] == 10)
"""
    recovered = check_round_trip(compiler, source, harness)
    assert "if not " in recovered and not FUSED.search(recovered)
