"""LuaJIT predicates with a short-circuit value as the method receiver."""

import re

import pytest
from build_dialects import NATIVE_JIT, OUT
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

REPORTED = """
local t, q = ...
return function(x)
    local v = t.read('a' % x) or t.read((q.s .. 'a') % x)
    if not (v or ''):find('b', nil, true) then return nil end
    return v
end
"""


@pytest.fixture(scope="module", params=NATIVE_JIT)
def release(request):
    return request.param


@pytest.fixture(scope="module", params=("debug", "strip"))
def compiler(request, release):
    return verified_compiler(release, request.param)


def verified_compiler(release, mode):
    tool = Compiler("luajit", release, mode)
    try:
        tool.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    return tool


def round_trip(compiler, source):
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(rebuilt.source)).status == "exact"
    return rebuilt.source


def test_reported_fr1_shape():
    source = round_trip(verified_compiler("luajit-fr1", "strip"), REPORTED)
    assert re.search(r'if not \(+\w+ or ""\)+:find\("b", nil, true\) then', source)


@pytest.mark.parametrize(
    ("condition", "operator"),
    (
        ("(v or ''):find('b', nil, true)", "or"),
        ("not (v and 'bb'):find('b', nil, true)", "and"),
        ("(lookup(v) or fallback()):find(argument(), nil, true)", "or"),
        ("(lookup(v) or fallback()):find(argument())", "or"),
    ),
)
def test_private_receiver(compiler, condition, operator):
    source = round_trip(
        compiler, f"return function(v) if {condition} then return true end; return v end"
    )
    assert re.search(rf"if (?:not )?\(+.* {operator} .*\)+:find\(", source)


@pytest.mark.parametrize(
    "body",
    (
        "local r = v or ''; if r:find('b') then return true end; return v",
        "local r = v or ''; if r:find('b') then return true end; return r",
        "local r = v or ''; local function read() return r end; "
        "if r:find('b') then return true end; return read",
        "v = v or ''; if v:find('b') then return true end; return v",
    ),
)
def test_bound_receiver_is_retained(compiler, body):
    source = round_trip(compiler, f"return function(v) {body} end")
    assert re.search(r"if \w+:find\(", source)


@pytest.mark.parametrize(
    "predicate",
    [
        "(read(v) or ''):find('x') or v == 2",
        "(read(v) or ''):find('x') and allow(v)",
        "not (read(v) or ''):find('x') and allow(v)",
    ],
)
def test_receiver_of_initial_short_circuit_predicate(compiler, predicate):
    rebuilt = round_trip(
        compiler, f"return function(v) if {predicate} then return true end; return v end"
    )
    assert rebuilt.index("if ") < rebuilt.index("read(") < rebuilt.index(":find(")


def test_explicit_binding_before_conditional_second_predicate(compiler):
    original = """
    return function(v)
        local receiver = read(v) or ''
        if v == 2 or receiver:find('x') then return true end
        return v
    end
    """
    rebuilt = round_trip(compiler, original)
    assert rebuilt.index("read(") < rebuilt.index("if ")


def test_evaluation_order_and_open_arguments():
    compiler = verified_compiler("luajit-fr1", "strip")
    original = """
return function(v)
    if (lookup(v) or fallback()):check(arguments()) then return true end
    return v
end
"""
    rebuilt = round_trip(compiler, original)
    harness = """
local function target(label)
    return setmetatable({}, {__index = function(self, name)
        print("lookup method", label, name)
        return function(actual_self, ...)
            assert(actual_self == self)
            print("call method", label, select("#", ...), ...)
            return label == "primary", "ignored"
        end
    end})
end
function lookup(mode)
    print("lookup receiver", mode)
    if mode == 1 then return false end
    return target("primary")
end
function fallback()
    print("fallback receiver")
    return target("fallback")
end
function arguments()
    print("evaluate arguments")
    return 4, nil
end
print("result", predicate(1))
print("result", predicate(2))
"""
    expected = (
        b"lookup receiver\t1\nfallback receiver\nlookup method\tfallback\tcheck\n"
        b"evaluate arguments\ncall method\tfallback\t2\t4\tnil\nresult\t1\n"
        b"lookup receiver\t2\nlookup method\tprimary\tcheck\n"
        b"evaluate arguments\ncall method\tprimary\t2\t4\tnil\nresult\ttrue\n"
    )
    engine = OUT / compiler.release / "luajit"
    for source in (original, rebuilt):
        data = f"local predicate = (function()\n{source}\nend)()\n{harness}".encode()
        assert execute([str(engine), "-joff", "-"], data) == (expected, b"")
