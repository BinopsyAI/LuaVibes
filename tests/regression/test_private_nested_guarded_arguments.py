"""Synthetic Lua 5.1 controls for a guarded return with lazy call arguments."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct

PROFILES = [
    ("target", RELEASES["5.1"][0]),
    ("lnum", "lnum32"),
    ("lnum", "lnum64"),
    ("lnum", "lnum32-float"),
]
SOURCE = """
local check,f,g,h,tag=...
return function(a)
    local n=check(a)
    return (n and f(n-1)) or g(h(a) or '',tag,2)
end
"""
DRIVER = """
local build = assert(loadstring(io.read("*a")))
local calls={}
local n, selected, key, fallback
local original = build(
    function(a) calls[#calls+1]='check:'..a; return n,99 end,
    function(x) calls[#calls+1]='f:'..x; return selected,99 end,
    function(k,t,v)
        calls[#calls+1]='g:['..tostring(k)..']:'..t..':'..v
        return fallback,99
    end,
    function(a) calls[#calls+1]='h:'..a; return key,99 end,
    'tag'
)
local function observed(...)
    print(table.concat(calls, ','), select('#', ...), tostring((...)))
end
local function run(a, cn, cf, ch, cg)
    calls={}
    n,selected,key,fallback=cn,cf,ch,cg
    observed(original(a))
end
run('one', nil, 5, nil, nil)
run('two', false, 5, false, false)
run('three', 0, 0, 1, 19)
run('four', 6, false, 0, 11)
run('five', 3, nil, 'key', 0)
run('six', 4, 'selected', 'unused', 15)
"""
EXPECTED = (
    b"check:one,h:one,g:[]:tag:2\t1\tnil\n"
    b"check:two,h:two,g:[]:tag:2\t1\tfalse\n"
    b"check:three,f:-1\t1\t0\n"
    b"check:four,f:5,h:four,g:[0]:tag:2\t1\t11\n"
    b"check:five,f:2,h:five,g:[key]:tag:2\t1\t0\n"
    b"check:six,f:3\t1\tselected\n",
    b"",
)


def _recover(compiler: Compiler, source: str) -> str:
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"Optional compiler unavailable for {compiler.name}")
    chunk = compiler.compile(source)
    result = reconstruct(chunk)
    result.require_strict()
    assert result.generated_functions == 0
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
    return result.source


@pytest.mark.parametrize(("family", "release"), PROFILES)
@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_guarded_call_return(family: str, release: str, mode: str) -> None:
    compiler = Compiler(family, release, mode)
    recovered = _recover(compiler, SOURCE)
    assert "skip_to" not in recovered
    assert " and " in recovered and recovered.count(" or ") == 2
    cmd = [*runtime(compiler)[:-1], "-e", DRIVER]
    assert execute(cmd, SOURCE.encode()) == execute(cmd, recovered.encode()) == EXPECTED


@pytest.mark.parametrize(
    "args",
    [
        "a or '',tag,2",
        "a and '',tag,2",
        "h(a) or '',h(n) and false,2",
        "h(a) or '',h(n)",
        "h(a) or '',...",
    ],
)
def test_argument_windows(args: str) -> None:
    source = SOURCE.replace("function(a)", "function(a,...)").replace("h(a) or '',tag,2", args)
    recovered = _recover(Compiler("lnum", "lnum32", "strip"), source)
    assert "skip_to" not in recovered


@pytest.mark.parametrize("explicit_return", [True, False])
def test_explicit_statement_arms(explicit_return: bool) -> None:
    prefix = SOURCE.split("    return (n")[0]
    arms = (
        """if n then local value=f(n-1); if value then return value end end
        return g(h(a) or '',tag,2)"""
        if explicit_return
        else """local result
        if n then result=f(n-1) end
        if not result then result=g(h(a) or '',tag,2) end
        return result"""
    )
    source = prefix + arms + "\nend"
    compiler = Compiler("lnum", "lnum32", "strip")
    recovered = _recover(compiler, source)
    assert recovered.count("if ") == 2
    expected = EXPECTED
    if explicit_return:
        rows = expected[0].splitlines(keepends=True)
        expected = (
            b"".join(row.replace(b"\t1\t", b"\t2\t") if b",g:" in row else row for row in rows),
            b"",
        )
    cmd = [*runtime(compiler)[:-1], "-e", DRIVER]
    assert execute(cmd, source.encode()) == execute(cmd, recovered.encode()) == expected


def test_open_fallback_argument_keeps_holes_and_arity() -> None:
    source = SOURCE.replace("function(a)", "function(a,...)").replace(
        "h(a) or '',tag,2", "h(a) or '',..."
    )
    compiler = Compiler("lnum", "lnum32", "strip")
    recovered = _recover(compiler, source)
    driver = """
    local build = assert(loadstring(io.read("*a")))
    local function args(...)
        print(select('#', ...), ...)
        return nil,false,0
    end
    local original = build(function() return 3 end, function() return false,99 end,
                           args, function() return false,99 end, "tag")
    local function count(...) print(select('#', ...), ...) end
    count(original(8,nil,0,nil))
    count(original(8))
    """
    cmd = [*runtime(compiler)[:-1], "-e", driver]
    assert (
        execute(cmd, source.encode())
        == execute(cmd, recovered.encode())
        == (
            b"4\t\tnil\t0\tnil\n1\tnil\n1\t\n1\tnil\n",
            b"",
        )
    )


def test_callee_read_precedes_argument_callback() -> None:
    source = SOURCE + ", function(next_g,next_tag) g=next_g; tag=next_tag end"
    compiler = Compiler("lnum", "lnum32", "strip")
    recovered = _recover(compiler, source)
    driver = """
    local build = assert(loadstring(io.read("*a")))
    local original, replace
    local function first(k,t,v)
        print("first", k, t, v)
        return 0,99
    end
    local function second(k,t,v)
        print("second", k, t, v)
        return false,99
    end
    original, replace = build(
        function() return nil end,
        function() error("selected") end,
        first,
        function(a) replace(second,"new"); return a,99 end,
        "old"
    )
    print(original("one"))
    print(original("two"))
    """
    cmd = [*runtime(compiler)[:-1], "-e", driver]
    assert (
        execute(cmd, source.encode())
        == execute(cmd, recovered.encode())
        == (
            b"first\tone\tnew\t2\n0\nsecond\ttwo\tnew\t2\nfalse\n",
            b"",
        )
    )
