"""Exercise nested LuaJIT calls across lazy initializer joins."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from pattern_compilers import Compiler
from validate import execute

from luavibes import decompile
from luavibes.comparison import changes

PREFIX = "local util,strings=...; return function(o,t) "
CALL = "util.f(strings.g(t.field or '', 'tag', ''))"
SUFFIX = "; if x=='' then x=nil end; local y=t.other or 'n'; return x,y end"
LAZY = f"local x=t.key or {CALL}"
EXPLICIT = f"local x=t.key; if not x then x={CALL} end"
CAPTURED = f"local x; o(function() return x end); x=t.key; if not x then x={CALL} end"
SNAPSHOT = (
    "local x=t.key; if not x then local a=strings.g(t.field or '', 'tag', ''); x=util.f(a) end"
)

# A returned function is called with observable table reads and callbacks.
# The inner callback changes the outer field after it should have been looked up.
# It can return zero values or three including a nil hole.
DRIVER = """
local function run(key, field, other, mode)
    local trace, saved = {}
    local function log(s) trace[#trace+1] = s end
    local function show(...)
        local out = {}
        for i=1,select('#', ...) do local v=select(i,...); out[i]=tostring(v) end
        return select('#', ...)..':'..table.concat(out, ',')
    end
    local function observe(f) saved = f end
    local util = setmetatable({}, {__index=function(_, k)
        log('lookup:'..k)
        return function(...)
            log('f:'..show(...))
            if saved then log('cell:'..show(saved())) end
            return field == 'empty' and '' or 'computed'
        end
    end})
    local strings = setmetatable({}, {__index=function(_, k)
        log('lookup:'..k)
        return function(...)
            log('g:'..show(...))
            util.f = function() log('replacement'); return 'replacement' end
            if mode ~= 'zero' then return 'first', nil, 'third' end
        end
    end})
    local t = setmetatable({}, {__index=function(_, k)
        log('t:'..k)
        if k=='key' then return key elseif k=='field' then return field else return other end
    end})
    local f = make(util, strings)
    log('return:'..show(f(observe, t)))
    if saved then log('after:'..show(saved())) end
    print(table.concat(trace, '|'))
end
run('key', 'unused', 'other', 'many')
run(false, false, false, 'many')
run(nil, 'field', nil, 'zero')
run(false, 'empty', 'other', 'many')
"""


@pytest.fixture(params=["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
def compiler(request: pytest.FixtureRequest) -> Compiler:
    release = request.param
    if not (OUT / release / "luajit").is_file():
        pytest.skip("Pinned LuaJIT compiler is unavailable")
    writer = Compiler("luajit", release, "strip")
    writer.provenance()
    return writer


def _run(compiler: Compiler, source: str) -> bytes:
    cmd = [str(OUT / compiler.release / "luajit"), "-joff", "-"]
    wrapper = "local function make(...)\n" + source + "\nend\n"
    stdout, stderr = execute(cmd, (wrapper + DRIVER).encode())
    assert not stderr
    return stdout


@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize(
    ("body", "suffix"),
    [
        pytest.param(LAZY, SUFFIX, id="or-nil-update"),
        pytest.param(LAZY, SUFFIX.replace("x=nil", "return"), id="or-early-return"),
        pytest.param(LAZY.replace("t.key or", "t.key and"), SUFFIX, id="and"),
        pytest.param(LAZY.replace("'tag'", "t.tag or 'tag'"), SUFFIX, id="two-lazy-arguments"),
    ],
)
def test_open_argument_fallback_exact(
    compiler: Compiler, mode: str, body: str, suffix: str
) -> None:
    source = PREFIX + body + suffix
    reader = Compiler("luajit", compiler.release, mode)
    original = reader.compile(source)
    recovered = decompile(original)
    rebuilt = reader.compile(recovered)
    for (left_path, left), (right_path, right) in zip(
        original.main.walk(), rebuilt.main.walk(), strict=True
    ):
        assert left_path == right_path
        assert not changes(left, right), left_path
    assert compiler.dump(source) == compiler.dump(recovered)
    assert _run(compiler, source) == _run(compiler, recovered)
    if body == LAZY and suffix == SUFFIX:
        assert _run(compiler, recovered).decode().splitlines() == [
            "t:key|t:other|return:2:key,other",
            "t:key|lookup:f|lookup:g|t:field|g:3:,tag,|f:3:first,nil,third"
            "|t:other|return:2:computed,n",
            "t:key|lookup:f|lookup:g|t:field|g:3:field,tag,|f:0:|t:other|return:2:computed,n",
            "t:key|lookup:f|lookup:g|t:field|g:3:empty,tag,|f:3:first,nil,third"
            "|t:other|return:2:nil,other",
        ]


@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize(
    "body", [EXPLICIT, CAPTURED, SNAPSHOT], ids=["update", "capture", "snapshot"]
)
def test_explicit_open_call_update_exact(compiler: Compiler, mode: str, body: str) -> None:
    source = PREFIX + body + SUFFIX
    recovered = decompile(Compiler("luajit", compiler.release, mode).compile(source))
    assert "if not " in recovered
    assert compiler.dump(source) == compiler.dump(recovered)
    actual = _run(compiler, recovered)
    assert actual == _run(compiler, source)
    if body == CAPTURED:
        assert b"|cell:1:false|" in actual


@pytest.mark.parametrize(
    ("body", "argument_count"),
    [
        pytest.param(
            LAZY.replace(CALL, "util.f((strings.g(t.field or '', 'tag', '')))"), 1, id="adjusted"
        ),
        pytest.param(
            LAZY.replace(CALL, "util.f('fixed', strings.g(t.field or '', 'tag', ''))"),
            4,
            id="prefix",
        ),
        pytest.param(
            LAZY.replace(CALL, "util.f(strings.g(t.field or '', 'tag', ''), 'fixed')"),
            2,
            id="suffix",
        ),
    ],
)
def test_other_argument_modes_keep_arity(
    compiler: Compiler, body: str, argument_count: int
) -> None:
    source = PREFIX + body + SUFFIX
    recovered = decompile(compiler.compile(source))
    actual = _run(compiler, recovered)
    assert actual == _run(compiler, source)
    assert f"|f:{argument_count}:".encode() in actual.splitlines()[1]
