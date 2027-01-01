"""A shared return can receive both native Boolean exits and operand values."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(params=["5.1.5", "lnum32", "lnum32-float", "lnum64"])
def writer(request, mode):
    profile = request.param
    compiler = Compiler("puc" if profile == "5.1.5" else "lnum", profile, mode)
    compiler.provenance()
    return compiler


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("negated", [True, False], ids=["boolean", "operand"])
def test_comparison_gates_around_short_circuit_operand(writer, negated):
    source = """
local cmp=...
return function(a,b)
    return type(a)=='string' and (a=='' or a:find('s'))
        and (#a<#b or #a==#b and NEGATEcmp(b,a))
end
""".replace("NEGATE", "not " if negated else "")
    driver = """
local base_type, log, found, comparison, left, right = type, ''
local token = {}
function type(value)
    assert(value == left)
    log = log .. 'T'
    return base_type(value)
end
function string.find(a, s)
    assert(a == left and s == 's')
    log = log .. 'F'
    return found, 'discarded'
end
local run = (function(...) SOURCE end)(function(b,a)
    assert(a == left and b == right)
    log = log .. 'C'
    return comparison, 'discarded'
end)
local function verify(expected, ...)
    assert(select('#', ...) == 1 and (...) == expected)
end
local function check(a, b, search, cmp, expected, order)
    left, right, found, comparison, log = a, b, search, cmp, ''
    verify(expected, run(a,b))
    assert(log == order)
end
local function result(value)
    if NEGATED then return not value end
    return value
end
check(3, false, token, token, false, 'T')
check('', 's', nil, token, true, 'T')
check('', '', nil, token, result(token), 'TC')
check('n', false, nil, token, nil, 'TF')
check('n', false, false, token, false, 'TF')
check('sss', 's', token, token, false, 'TF')
check('s', 'sss', 0, token, true, 'TF')
check('s', 'x', token, nil, result(nil), 'TFC')
check('s', 'x', token, false, result(false), 'TFC')
check('s', 'x', token, 0, result(0), 'TFC')
""".replace("NEGATED", str(negated).lower())
    original = writer.compile(source)
    if negated:
        assert len(original.main.children[0].code) == 30
    recovered = reconstruct(original, strict=True)
    for body in (source, recovered.source):
        assert execute(runtime(writer), driver.replace("SOURCE", body).encode()) == (b"", b"")
    assert grade(writer, original, recovered) == "exact", recovered.source


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_disjunction_preserves_truthy_operand(writer):
    source = """
local first, second, third = ...
return function(a,b)
    return a ~= b or (a == 1 and first(a))
        or ((a < 0 and second(a)) and (b == -2 or third(b)))
end
"""
    driver = """
local token, calls, first, second, third = {}, ''
local run = (function(...) SOURCE end)(
    function() calls = calls .. 'F'; return first, 'discarded' end,
    function() calls = calls .. 'S'; return second, 'discarded' end,
    function() calls = calls .. 'T'; return third, 'discarded' end
)
local function verify(expected, ...)
    assert(select('#', ...) == 1 and (...) == expected)
end
local function check(a,b,expected,order)
    calls = ''
    verify(expected,run(a,b))
    assert(calls == order)
end
check(1, 2, true, '')
first = token
check(1, 1, token, 'F')
first = false
check(1, 1, false, 'F')
check(-1, -1, nil, 'S')
second = false
check(-1, -1, false, 'S')
second = 0
third = token
check(-2, -2, true, 'S')
check(-1, -1, token, 'ST')
third = nil
check(-1, -1, nil, 'ST')
""".strip()
    original = writer.compile(source)
    recovered = reconstruct(original, strict=True)
    for body in (source, recovered.source):
        assert execute(runtime(writer), driver.replace("SOURCE", body).encode()) == (b"", b"")
    assert grade(writer, original, recovered) == "exact", recovered.source


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_explicit_multi_value_returns_stay_distinct(writer):
    source = """
local cmp=...
return function(a,b)
    if type(a)=='string' then
        if a~='' then
            local found=a:find('s')
            if not found then return found,'rejected' end
        end
        if #a<#b then return true,'short' end
        if #a==#b then return not cmp(b,a),'match' end
    end
    return false,'rejected'
end
"""
    driver = """
local token, comparison, calls = {}, nil, 0
local run = (function(...) SOURCE end)(function(b,a)
    assert(a == 's' and b == 'b')
    calls = calls + 1
    return comparison
end)
local function verify(first, second, ...)
    assert(select('#', ...) == 2)
    local a,b = ...
    assert(a == first and b == second)
end
verify(false, 'rejected', run(token, false))
verify(nil, 'rejected', run('x', false))
verify(true, 'short', run('', 'ss'))
verify(true, 'short', run('s', 'ss'))
assert(calls == 0)
verify(true, 'match', run('s', 'b'))
comparison = token
verify(false, 'match', run('s', 'b'))
assert(calls == 2)
"""
    original = writer.compile(source)
    recovered = reconstruct(original, strict=True)
    for body in (source, recovered.source):
        assert execute(runtime(writer), driver.replace("SOURCE", body).encode()) == (b"", b"")
    assert grade(writer, original, recovered) == "exact", recovered.source
