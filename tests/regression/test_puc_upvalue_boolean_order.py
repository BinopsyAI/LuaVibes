"""Preserve the first mention of an upvalue assigned a materialized Boolean."""

import itertools
import re

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

ORIGINAL = """
local tag, ok, api = ...
return function(row)
    if row.id == tag then ok = api:get('a', row.id, 'b') == 'yes' end
end
"""

PROGRAM = """
local tag, ok, api = ...
return function(row)
    BEFORE
    if row.id == tag then UPDATE end
    AFTER
end, function() return ok end
"""

CALL = "api:get('a', row.id, 'b')"
COMPARE = CALL + " == 'yes'"

HARNESS = """
local read, saved, reply
local api
api = setmetatable({}, {
    __index = function(_, key)
        assert(key == 'get')
        print('lookup', key)
        return function(self, a, id, ...)
            assert(self == api and a == 'a' and id == 'payload')
            print('args', select('#', ...), ...)
            print('previous', tostring(read()))
            if saved then print('saved', tostring(saved())) end
            return reply, 'yes'
        end
    end,
})
function note(value)
    if type(value) == 'function' then saved = value
    else print('note', tostring(value)) end
end
function arguments()
    return 'b', nil, 'extra'
end
local run
run, read = (function(...)
SOURCE
end)('match', 'initial', api)
local function scenario(first, value)
    reply = value
    local count = 0
    local row = setmetatable({}, {
        __index = function(_, key)
            assert(key == 'id')
            count = count + 1
            print('row', count)
            if count == 1 then return first end
            return 'payload'
        end,
    })
    run(row)
    print('result', tostring(read()))
end
scenario('skip', 'yes')
scenario('match', 'yes')
scenario('match', 'no')
scenario('match', nil)
"""


@pytest.fixture(
    params=[("puc", "5.1.5"), ("lnum", "lnum32"), ("lnum", "lnum64"), ("lnum", "lnum32-float")]
)
def compiler(request, mode):
    family, release = request.param
    compiler = Compiler(family, release, mode)
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip(f"optional compiler unavailable: {compiler.name}")
    return compiler


@pytest.fixture(params=["strip", "debug"])
def mode(request):
    return request.param


def exact(compiler, source):
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    check = compare_chunks(original, compiler.compile(result.source))
    assert check.status == "exact", (result.source, check.details)
    return result.source


def test_first_capture_written_from_comparison(compiler):
    rebuilt = exact(compiler, ORIGINAL)
    assert re.search(r'^    \w+ = \w+:get\(.+\) == "yes"$', rebuilt, re.MULTILINE)


@pytest.mark.parametrize(
    ("update", "arity", "values"),
    [
        (f"ok = {COMPARE}", 1, ["initial", "true", "false", "false"]),
        (f"ok = {CALL} ~= 'yes'", 1, ["initial", "false", "true", "true"]),
        (f"ok = nil == {CALL}", 1, ["initial", "false", "false", "true"]),
        (
            "ok = api:get('a', row.id, arguments()) == 'yes'",
            3,
            ["initial", "true", "false", "false"],
        ),
        (
            "ok = api:get('a', row.id, (arguments())) == 'yes'",
            1,
            ["initial", "true", "false", "false"],
        ),
    ],
    ids=["equality", "inequality", "nil-operand", "open-argument", "single-argument"],
)
def test_comparison_evaluation_order(compiler, update, arity, values):
    source = PROGRAM.replace("BEFORE", "").replace("UPDATE", update).replace("AFTER", "")
    rebuilt = exact(compiler, source)
    vm = runtime(compiler)
    expected = ["row\t1", f"result\t{values[0]}"]
    arguments = "args\t1\tb" if arity == 1 else "args\t3\tb\tnil\textra"
    for before, after in itertools.pairwise(values):
        expected.extend(
            [
                "row\t1",
                "lookup\tget",
                "row\t2",
                arguments,
                f"previous\t{before}",
                f"result\t{after}",
            ]
        )
    output = ("\n".join(expected) + "\n").encode()
    for text in (source, rebuilt):
        assert execute(vm, HARNESS.replace("SOURCE", text).encode()) == (output, b"")


@pytest.mark.parametrize(
    ("before", "update", "after", "saved"),
    [
        ("", f"local saved = {COMPARE}; ok = saved", "", None),
        ("", f"local saved = {COMPARE}; ok = saved; note(saved)", "", None),
        ("local saved = false; note(saved)", f"saved = {COMPARE}; ok = saved", "note(saved)", None),
        ("", f"note(ok); local saved = {COMPARE}; ok = saved", "", None),
        (
            "local saved; note(function() return saved end)",
            f"saved = {CALL} == nil; ok = saved",
            "note(saved)",
            ["nil", "nil", "nil"],
        ),
    ],
    ids=["saved", "used-again", "earlier-lifetime", "prior-upvalue-read", "captured-nil"],
)
def test_preserve_saved_comparison(compiler, before, update, after, saved):
    source = PROGRAM.replace("BEFORE", before).replace("UPDATE", update).replace("AFTER", after)
    rebuilt = exact(compiler, source)
    write = re.search(
        r'^    (?:local )?(\w+) = \w+:get\(.+\) == (?:nil|"yes")$', rebuilt, re.MULTILINE
    )
    assert write and re.search(rf"^    \w+ = {write[1]}$", rebuilt, re.MULTILINE)

    vm = runtime(compiler)
    expected = execute(vm, HARNESS.replace("SOURCE", source).encode())
    assert expected[0].count(b"lookup\tget\n") == 3
    if saved is not None:
        observed = re.findall(rb"^saved\t(.+)$", expected[0], re.MULTILINE)
        assert observed == [value.encode() for value in saved]
    assert execute(vm, HARNESS.replace("SOURCE", rebuilt).encode()) == expected
