"""Lua 5.1 temporary register reuse and explicit upvalue closing."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=[("lnum", "lnum32"), ("target", "5.1.5")], ids=["lnum32", "lua51"])
def compiler(request: pytest.FixtureRequest) -> Compiler:
    compiler = Compiler(*request.param, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"optional compiler unavailable for {compiler.name}")
    return compiler


BRANCH_BODY = """
local callback
if flag then
    local value, extra = get()
    if not value then note(extra) end
    callback = function() return value end
else
    local value = other()
    if not value then note() end
    callback = function() return value end
end
"""

BRANCH_RESULTS = BRANCH_BODY + "return callback"
RELOADED_COMPANION = (
    BRANCH_BODY
    + """
local unused, later = other()
return callback, function() return later end
"""
)

BRANCH_BOOLEANS = """
local callback
if flag then
    local value = true
    if other() then note() end
    callback = function() return value end
else
    local value = false
    if other() then note() end
    callback = function() return value end
end
return callback
"""

LOOP_NIL = """
local callbacks = {}
for index = 1, 2 do
    local value
    callbacks[index] = function(next_value)
        local old = value
        value = next_value
        return old
    end
end
return callbacks
"""

SHARED_CAPTURE = """
local update, read
do
    local value = get()
    if flag then
        update = function(next_value) value = next_value end
    else
        value = other()
    end
    read = function() return value end
end
return update, read
"""

UNPROVEN_JOIN = """
local update, read
do
    local value = get()
    if flag then value = other() end
    update = function(next_value) value = next_value end
    read = function() return value end
end
return update, read
"""

EARLY_CLOSE = """
local read
for index = 1, 2 do
    local value = true
    if guard then note() end
    read = function() return value end
    if flag then break end
    value = false
end
return read
"""

BRANCH_RESULTS_DRIVER = """
local extra, argc
function note(...) extra = ...; argc = select("#", ...) end
function get() return nil, 17 end
function other() return false end
flag = true
local first = run()
assert(first() == nil and extra == 17 and argc == 1)
flag = false
local second = run()
assert(first() == nil and second() == false and argc == 0)
"""

RELOADED_COMPANION_DRIVER = """
function get() return nil, 17 end
function other() return false, 29 end
function note() end
flag = true
local first, later = run()
assert(first() == nil and later() == 29)
flag = false
local second, second_later = run()
assert(second() == false and second_later() == 29)
"""

BRANCH_BOOLEANS_DRIVER = """
local calls = 0
function note() calls = calls + 1 end
function other() return true end
flag = true
local first = run()
flag = false
local second = run()
assert(first() == true and second() == false and calls == 2)
"""

LOOP_NIL_DRIVER = """
local callbacks = run()
assert(callbacks[1](13) == nil)
assert(callbacks[2](27) == nil)
assert(callbacks[1](21) == 13)
assert(callbacks[2](31) == 27)
"""

SHARED_CAPTURE_DRIVER = """
function get() return 14 end
function other() return 19 end
flag = true
local update, read = run()
assert(read() == 14)
update(8)
assert(read() == 8)
flag = false
local other_update, other_read = run()
assert(other_update == nil and other_read() == 19 and read() == 8)
"""

UNPROVEN_JOIN_DRIVER = """
function get() return 14 end
function other() return 19 end
for _, test in ipairs({true, false}) do
    flag = test
    local update, read = run()
    assert(read() == (test and 19 or 14))
    update(8)
    assert(read() == 8)
end
"""

EARLY_CLOSE_DRIVER = """
function note() end
for _, test in ipairs({true, false}) do
    flag = test
    guard = not test
    local read = run()
    assert(read() == test)
end
"""


def _check_runtime(compiler: Compiler, source: str, recovered: str, driver: str) -> None:
    vm = runtime(compiler)
    for body in (source, recovered):
        program = f"local run = function()\n{body}\nend\n{driver}"
        assert execute(vm, program.encode()) == (b"", b"")


@pytest.mark.parametrize(
    ("source", "driver"),
    [
        pytest.param(BRANCH_RESULTS, BRANCH_RESULTS_DRIVER, id="guarded-multiple-results"),
        pytest.param(BRANCH_BOOLEANS, BRANCH_BOOLEANS_DRIVER, id="guarded-booleans"),
        pytest.param(RELOADED_COMPANION, RELOADED_COMPANION_DRIVER, id="reloaded-companion"),
        pytest.param(LOOP_NIL, LOOP_NIL_DRIVER, id="fresh-loop-nil"),
        pytest.param(SHARED_CAPTURE, SHARED_CAPTURE_DRIVER, id="shared-merge"),
    ],
)
def test_closed_capture_is_lexical(compiler: Compiler, source: str, driver: str) -> None:
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert result.generated_functions == 0
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    _check_runtime(compiler, source, result.source, driver)


@pytest.mark.parametrize(
    ("source", "driver"),
    [
        pytest.param(UNPROVEN_JOIN, UNPROVEN_JOIN_DRIVER, id="first-capture-after-merge"),
        pytest.param(EARLY_CLOSE, EARLY_CLOSE_DRIVER, id="break-skips-final-write"),
    ],
)
def test_unproven_scope_preserves_boxed_capture(
    compiler: Compiler, source: str, driver: str
) -> None:
    result = reconstruct(compiler.compile(source), strict=True)
    assert result.generated_functions > 0
    _check_runtime(compiler, source, result.source, driver)


def test_independently_captured_call_results_release_values(compiler: Compiler) -> None:
    source = """
    local weak = setmetatable({}, {__mode = "v"})
    local first, second
    do
        local x, y = get()
        if not x then note(y) end
        first = function() return x end
        second = function() return y end
        weak[1] = x
        weak[2] = y
    end
    first, second = nil, nil
    do
        local x, y = 42, 43
        if guard then note() end
        first = function() return x end
        second = function() return y end
    end
    first, second = nil, nil
    collectgarbage("collect")
    return weak[1], weak[2]
    """
    driver = """
    function get() return {}, {} end
    function note() end
    local first, second = run()
    assert(first == nil and second == nil)
    """
    result = reconstruct(compiler.compile(source), strict=True)
    _check_runtime(compiler, source, result.source, driver)


def test_later_assignment_preserves_native_capture_scope(compiler: Compiler) -> None:
    source = """
    local weak = setmetatable({}, {__mode = "v"})
    local callback
    do
        local value, extra = get()
        if not value then note(extra) end
        callback = function() return value end
        weak[1] = value
    end
    callback = nil
    local unused, later = other()
    collectgarbage("collect")
    return weak[1], later
    """
    driver = """
    function get() return {}, {} end
    function other() return 1, 2 end
    function note() end
    local expired, later = run()
    assert(expired == nil and later == 2)
    """
    result = reconstruct(compiler.compile(source), strict=True)
    _check_runtime(compiler, source, result.source, driver)
