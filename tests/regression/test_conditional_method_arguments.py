"""Lua 5.1 nested method calls with a short-circuit argument."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

SAMPLE = """local map, field = ...
return function(a, b)
    local x = tonumber(db:get(map[a], field or 'n')) or 0
    return x < (tonumber(db:get(map[b], field or 'n')) or 0)
end
"""


@pytest.fixture(
    params=[("puc", "5.1.5"), ("lnum", "lnum32"), ("lnum", "lnum64"), ("lnum", "lnum32-float")]
)
def compiler(request):
    family, release = request.param
    compiler = Compiler(family, release, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"optional compiler unavailable for {compiler.name}")
    return compiler


def exact(compiler, source):
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    report = compare_chunks(original, compiler.compile(result.source))
    assert report.status == "exact", (result.source, report.details)
    return result.source


@pytest.mark.parametrize(
    "source, expected",
    [
        (SAMPLE, "tonumber(db:get("),
        (
            "local a,b=...; return outer(first(), tonumber(db:get(a, b or 'n'))) or 0",
            "outer(first(), tonumber(db:get(",
        ),
        (
            "local a,b=...; return db:outer(first(), other:get(a, b or 'n')) or 0",
            "db:outer(first(), other:get(",
        ),
        (
            "local a,b=...; return tonumber((db:get(a, b or 'n'))) or 0",
            "tonumber((db:get(",
        ),
        (
            "local a,b=...; return tonumber(db:get(a or 'n', tail())) or 0",
            ", tail())) or ",
        ),
    ],
)
def test_recover_nested_method_call(compiler, source, expected):
    rebuilt = exact(compiler, source)
    assert expected in rebuilt


LIVE_SOURCE = """local map, field, receiver = ...
return function(a, b)
    local x = convert(receiver:get(map[a], field or fallback())) or 0
    return x < (convert(receiver:get(map[b], field or fallback())) or 0)
end, function(next_receiver, next_field)
    receiver = next_receiver
    field = next_field
end
"""

HARNESS = """
for mode = 1, 2 do
    local function conversion(label)
        return function(...)
            assert(select('#', ...) == 3)
            local n, gap, tail = ...
            assert(gap == nil and tail == 'tail')
            print('convert', label, n)
            return n
        end
    end
    local label = 'initial'
    local env = setmetatable({
        fallback = function()
            print('fallback')
            return 'default', 'discarded'
        end
    }, {__index = function(_, name)
        assert(name == 'convert')
        print('outer lookup', label)
        return conversion(label)
    end})
    setfenv(run, env)
    local function receiver(label)
        return setmetatable({}, {__index = function(object, key)
            print('method lookup', label, key)
            return function(self, ...)
                assert(self == object and select('#', ...) == 2)
                local k, field = ...
                print('method', label, k, field)
                return k, nil, 'tail'
            end
        end})
    end
    local next_receiver = receiver('second')
    local change
    local map = setmetatable({}, {__index = function(_, key)
        print('key lookup', key)
        if key == 'a' then
            if mode == 1 then
                change(next_receiver, false)
            else
                change(next_receiver, 'chosen')
            end
            label = 'updated'
            return 4
        end
        return 8
    end})
    local f
    f, change = run(map, 'stale', receiver('first'))
    assert(f('a', 'b'))
end
"""


def test_lookup_order_and_open_method_result(compiler):
    rebuilt = exact(compiler, LIVE_SOURCE)
    expected = (
        b"outer lookup\tinitial\nmethod lookup\tfirst\tget\nkey lookup\ta\nfallback\n"
        b"method\tfirst\t4\tdefault\nconvert\tinitial\t4\n"
        b"outer lookup\tupdated\nmethod lookup\tsecond\tget\nkey lookup\tb\nfallback\n"
        b"method\tsecond\t8\tdefault\nconvert\tupdated\t8\n"
        b"outer lookup\tinitial\nmethod lookup\tfirst\tget\nkey lookup\ta\n"
        b"method\tfirst\t4\tchosen\nconvert\tinitial\t4\n"
        b"outer lookup\tupdated\nmethod lookup\tsecond\tget\nkey lookup\tb\n"
        b"method\tsecond\t8\tchosen\nconvert\tupdated\t8\n"
    )
    for source in LIVE_SOURCE, rebuilt:
        program = "local function run(...)\n" + source + "\nend\n" + HARNESS
        assert execute(runtime(compiler), program.encode()) == (expected, b"")


DYNAMIC_LOOKUP = """local receiver, key, field = ...
return function()
    local lookup = receiver[key()]
    return convert(lookup(receiver, field or fallback())) or 0
end, function(next_receiver)
    receiver = next_receiver
end
"""

DYNAMIC_HARNESS = """
local new = {}
local old = setmetatable({}, {__index = function(_, key)
    print('lookup', key)
    return function(receiver, field)
        assert(receiver == new)
        return field
    end
end})
local change
local function key()
    print('computed key')
    change(new)
    return 'get'
end
fallback = function() print('fallback'); return 8 end
convert = function(n) return n end
local f
f, change = run(old, key, false)
assert(f() == 8)
"""


def test_explicit_dynamic_lookup_preserves_receiver_reads(compiler):
    rebuilt = exact(compiler, DYNAMIC_LOOKUP)
    assert ":get(" not in rebuilt
    expected = b"computed key\nlookup\tget\nfallback\n"
    for source in DYNAMIC_LOOKUP, rebuilt:
        program = "local function run(...)\n" + source + "\nend\n" + DYNAMIC_HARNESS
        assert execute(runtime(compiler), program.encode()) == (expected, b"")


def test_explicit_key_and_receiver_slots(compiler):
    source = """local map, record, a, field = ...
local key = map[a]
local receiver = record.db
local result = outer(receiver:get(key, field or 'n')) or 0
return result, key, receiver
"""
    rebuilt = exact(compiler, source)
    assert "r0[r2]" in rebuilt and "r1.db" in rebuilt
    assert ":get(r4, r3 or " in rebuilt
