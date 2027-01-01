"""Recover a read-or-default RHS before its scratch slot becomes a capture."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

GLOBAL = """
register("thing")
state = EXPRESSION
local item
BETWEEN
local function read() return item end
return {read = read}
"""

UPVALUE = """
local state = initial
PREFIX
return function()
    register("thing")
    state = EXPRESSION
    local item
    BETWEEN
    local function read() return item end
    return {read = read, value = state}
end
"""

SAVED = """
register("thing")
local saved = other or fallback()
state = saved
saved = nil
local function read() return saved end
return {read = read}
"""

SAVED_UPVALUE = """
local config = make()
local state
return function()
    register("thing")
    local saved = config.state or fallback()
    state = saved
    saved = nil
    local function read() return saved end
    return {read = read, value = state}
end
"""

OBSERVED = """
register("thing")
local temp
local function read() return temp end
publish(read)
temp = state
if not temp then temp = fallback() end
state = temp
temp = nil
return {read = read}
"""

HARNESS = """
local original, replacement = {}, {}
local journal, value, fallback_count
local published
local function log(event) journal[#journal+1] = event end
local function input() return initial end
local settings = setmetatable({}, {__index = function(_, key)
    assert(key == "state" or key == 1)
    log("field")
    return input()
end})
function make() return settings end
function register(name) assert(name == "thing"); log("register") end
function mark() log("mark") end
function publish(reader) published = reader; log("publish") end
function fallback()
    log("fallback")
    fallback_count = fallback_count + 1
    if published then assert(published() == initial) end
    return replacement, "discard"
end
setmetatable(_G, {
    __index = function(_, key)
        if key == "initial" then return nil end
        assert(key == "state" or key == "other" or key == "config")
        log("get " .. key)
        if key == "config" then return settings end
        return input()
    end,
    __newindex = function(t, key, item)
        if key == "initial" then rawset(t, key, item); return end
        assert(key == "state")
        log("set state")
        if published then assert(published() == item) end
        value = item
    end
})
local function machine()
SOURCE
end
for i = 1, 3 do
    initial = ({original, false})[i]
    journal, value, fallback_count, published = {}, nil, 0, nil
    local result = machine()
    if type(result) == "function" then
        result = result()
        value = result.value
    end
    assert(type(value) == "table" and result.read() == nil)
    if i == 1 then
        assert(value == original and fallback_count == 0)
    else
        assert(value ~= original and fallback_count == EFFECTS)
        assert((value == replacement) == (EFFECTS == 1))
    end
    print(table.concat(journal, "|"))
end
"""

COMPILERS = [
    ("lnum", "lnum32"),
    ("puc", "5.1.5"),
    ("puc", "5.2.4"),
    ("puc", "5.3.6"),
    ("puc", "5.4.9"),
    ("puc", "5.5.0"),
]


@pytest.fixture(params=COMPILERS)
def compiler(request, mode):
    family, release = request.param
    return Compiler(family, release, mode)


def verified(compiler, source):
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    return result.source


def check_runtime(compiler, source, reconstructed, effects):
    vm = runtime(compiler)
    harness = HARNESS.replace("EFFECTS", str(effects))
    expected = execute(vm, harness.replace("SOURCE", source).encode())
    assert expected[0]
    assert execute(vm, harness.replace("SOURCE", reconstructed).encode()) == expected


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    ("template", "prefix", "expression", "between", "effects"),
    [
        (GLOBAL, "", "state or {}", "", 0),
        (GLOBAL, "", "config.state or fallback()", "mark()", 1),
        (GLOBAL, "", "other or fallback()", "mark()", 1),
        (GLOBAL, "", "config[1] or fallback()", "mark()", 1),
        (UPVALUE, "", "state or {}", "", 0),
        (UPVALUE, "local config = make()", "config.state or fallback()", "mark()", 1),
    ],
)
def test_private_name_default(compiler, template, prefix, expression, between, effects):
    source = (
        template.replace("PREFIX", prefix)
        .replace("EXPRESSION", expression)
        .replace("BETWEEN", between)
    )
    reconstructed = verified(compiler, source)
    assert " or " in reconstructed
    check_runtime(compiler, source, reconstructed, effects)


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("source", [SAVED, SAVED_UPVALUE])
def test_retains_name_first_use_order(compiler, source):
    reconstructed = verified(compiler, source)
    initializer, store, *_ = reconstructed.split('register("thing")', 1)[1].strip().splitlines()
    assert " or " in initializer and " or " not in store
    check_runtime(compiler, source, reconstructed, 1)


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_retains_writes_to_already_captured_slot(compiler):
    reconstructed = verified(compiler, OBSERVED)
    assert "if not " in reconstructed
    check_runtime(compiler, OBSERVED, reconstructed, 1)
