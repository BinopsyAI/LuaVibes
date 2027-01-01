"""Recover fixed-result Lua 5.1 field assignments with captured receivers."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=[("lnum", "lnum32"), ("puc", "5.1.5")])
def compiler(request):
    compiler = Compiler(*request.param, "strip")
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler")
    return compiler


def round_trip(compiler, source):
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    return result.source


@pytest.mark.parametrize(
    ("source", "assignment"),
    [
        (
            """
local entry = ...
entry.get():put('a','b',function(key) return entry[key] end)
entry.id = top.mid.make('c','a','a')
""",
            'r0.id = top.mid.make("c", "a", "a")',
        ),
        (
            """
local entry = ...
borrow(function() return entry end)
if entry:check('x') then entry.result=maker(entry.key) else entry.result={} end
""",
            "r0.result = maker(r0.key)",
        ),
        (
            """
local entry = ...
entry.result = maker(entry.key)
return function() return entry end
""",
            "r0.result = maker(r0.key)",
        ),
        (
            """
local entry = ...
borrow(function() return entry end)
maker()
entry.id = maker('fresh')
""",
            'r0.id = maker("fresh")',
        ),
        (
            """
local entry = ...
borrow(function() return entry end)
entry.id = maker()
local function recur(i)
    if i > 0 then return recur(i - 1) end
    return entry
end
return recur
""",
            "local function r1(",
        ),
    ],
)
def test_earlier_key(compiler, source, assignment):
    assert assignment in round_trip(compiler, source)


@pytest.mark.parametrize(
    ("body", "binding"),
    [
        ("local result = maker(); entry.id = result", "local r1 = maker()"),
        ("maker(); entry.id = maker()", "local r1 = maker()"),
        (
            "maker(); local result = maker('fresh'); entry.id = result",
            'local r1 = maker("fresh")',
        ),
        ("entry[key()] = maker()", "local r1 = key()"),
        (
            "local result, extra = maker(); entry.id = result; return extra",
            "local r1, r2 = maker()",
        ),
    ],
)
def test_keep_independent_producer(compiler, body, binding):
    source = "local entry = ...; borrow(function() return entry end); " + body
    assert binding in round_trip(compiler, source)


@pytest.mark.parametrize(
    ("body", "used_receiver"),
    [
        ("entry.id = maker()", "replacement"),
        (
            "local saved = entry; borrow(function() return saved end); saved.id = maker()",
            "original",
        ),
    ],
)
def test_callback_changes_receiver(compiler, body, used_receiver):
    source = """
local entry, replacement = ...
register(function() entry = replacement end)
BODY
return entry
""".replace("BODY", body)
    recovered = round_trip(compiler, source)
    harness = """
local original, replacement = {}, {}
local callback
function register(f) callback = f end
function borrow(f) assert(f() == original) end
function maker()
    callback()
    return "selected", "unused"
end
local run = function(...)
SOURCE
end
assert(run(original, replacement) == replacement)
assert(USED.id == "selected")
assert(OTHER.id == nil)
print("ok")
""".replace("USED", used_receiver).replace(
        "OTHER", "original" if used_receiver == "replacement" else "replacement"
    )
    vm = runtime(compiler)
    for program in (source, recovered):
        assert execute(vm, harness.replace("SOURCE", program).encode()) == (b"ok\n", b"")
