"""Recover a private call fallback into a local later captured by a closure."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

PROGRAM = """
local config = make()
local values = PRODUCER or FALLBACK
setup(1)
function update(k, v) values[k] = v end
return values
"""

HARNESS = """
local input, trace
local replacement = {replacement = true}
local function log(event) trace[#trace+1] = event end
function make()
    return setmetatable({}, {__index = function(_, key)
        log("lookup:" .. key)
        return function(self)
            assert(type(self) == "table")
            log("get")
            return input, "extra result"
        end
    end})
end
function fetch(config) return config:get() end
function fallback()
    log("fallback")
    return replacement, "extra result"
end
function setup(n) log("setup:" .. n) end
local function machine()
SOURCE
end
local expected_fallback = EFFECTFUL
local original_table = {}
for i = 1, 3 do
    input = ({original_table, false})[i]
    trace = {}
    local values = machine()
    assert(type(values) == "table")
    assert(i ~= 1 or values == original_table)
    assert(i == 1 or values ~= original_table)
    assert(i == 1 or (values == replacement) == expected_fallback)
    update("marker", i)
    assert(values.marker == i)
    local fallback_event = i ~= 1 and expected_fallback and "|fallback" or ""
    assert(table.concat(trace, "|") == "lookup:get|get" .. fallback_event .. "|setup:1")
    print(table.concat(trace, "|"), values.marker)
end
"""

LIVE_CAPTURE = """
local config = make()
local values = {}
function current() return values end
values = config:get()
if not values then values = fallback() end
return values
"""

LIVE_CAPTURE_HARNESS = """
local input, initial
local function machine()
SOURCE
end
function make()
    return {get = function()
        initial = current()
        assert(type(initial) == "table")
        return input
    end}
end
function fallback()
    assert(current() == input)
    return {}
end
local preserved = {}
for i=1,3 do
    input = ({preserved, false})[i]
    local result = machine()
    assert(result == current() and result ~= initial)
    assert((result == preserved) == (i == 1))
    print(type(result))
end
"""

SELF_READING = """
local config = make()
local values = config:get()
if not values then values = fallback(values) end
setup(1)
function update(k, v) values[k] = v end
return values
"""


@pytest.fixture(params=[("lnum", "lnum32"), ("puc", "5.1.5")])
def compiler(request):
    family, release = request.param
    return Compiler(family, release, request.node.callspec.params["mode"])


def check_roundtrip(compiler, source):
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    return result.source


def check_runtime(compiler, harness, source, recovered):
    vm = runtime(compiler)
    expected = execute(vm, harness.replace("SOURCE", source).encode())
    assert expected[0]
    assert execute(vm, harness.replace("SOURCE", recovered).encode()) == expected


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("producer", ["config:get()", "fetch(config)"])
@pytest.mark.parametrize("fallback", ["{}", "{tag = 42}", "fallback()"])
def test_private_default(compiler, mode, producer, fallback):
    source = PROGRAM.replace("PRODUCER", producer).replace("FALLBACK", fallback)
    recovered = check_roundtrip(compiler, source)
    assert " or " in recovered
    harness = HARNESS.replace("EFFECTFUL", str(fallback == "fallback()").lower())
    check_runtime(compiler, harness, source, recovered)


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_already_observed_assignment(compiler, mode):
    recovered = check_roundtrip(compiler, LIVE_CAPTURE)
    assert "if not " in recovered
    check_runtime(compiler, LIVE_CAPTURE_HARNESS, LIVE_CAPTURE, recovered)


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_fallback_reads_destination(compiler, mode):
    recovered = check_roundtrip(compiler, SELF_READING)
    assert "if not " in recovered
    harness = HARNESS.replace("EFFECTFUL", "true").replace(
        "function fallback()", "function fallback(previous)\n    assert(previous == input)"
    )
    check_runtime(compiler, harness, SELF_READING, recovered)
