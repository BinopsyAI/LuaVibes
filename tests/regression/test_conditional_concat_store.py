"""Preserve receiver evaluation and lazy operands of a concatenated field assignment."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

EXPR = '(target.key and target.key .. ":" or "")'
HARNESS = """
local run = (function()
SOURCE
end)()
local function receiver(label, value)
    return setmetatable({}, {
        __index = function(t, key) print("read",label,key); return value end,
        __newindex = function(t, key, v) print("store",label,key,v) end
    })
end
for _, v in ipairs({false, "yes", "", 12}) do
    target = receiver("first", v)
    local function make()
        print("rhs")
        target = receiver("next", "changed")
        return "tail", "extra"
    end
    print("start",v)
    local keep = run(make)
    if keep then print("after", keep()) end
end
"""


@pytest.mark.parametrize(
    ("family", "version"),
    [
        ("puc", "5.1.5"),
        ("puc", "5.2.4"),
        ("puc", "5.3.6"),
        ("puc", "5.4.9"),
        ("puc", "5.5.0"),
        ("lnum", "lnum32"),
        ("luajit", "luajit-fr1"),
        ("luajit", "luajit-v2.0"),
        ("luajit", "luajit-v2.1"),
    ],
)
@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize("saved", (False, True))
def test_concat_assignment_window(family, version, mode, saved):
    p = Compiler(family, version, mode)
    try:
        p.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler")
    body = f"target.key={EXPR} .. make()"
    if saved:
        body = (
            f"local prefix = {EXPR};target.key=prefix .. make();return function() return prefix end"
        )
    source = f"return function(make) if make then {body} end end"
    original = p.compile(source)
    result = reconstruct(original, strict=True)
    if not saved:
        assert compare_chunks(original, p.compile(result.source)).status == "exact"
    else:
        assert "prefix" in result.source or "function()" in result.source
    expected = execute(runtime(p), HARNESS.replace("SOURCE", source).encode())
    assert b"store\tfirst" in expected[0] and b"store\tnext" not in expected[0]
    assert expected[0].count(b"rhs") == 4
    assert expected[0].count(b"after\t") == (4 if saved else 0)
    assert execute(runtime(p), HARNESS.replace("SOURCE", result.source).encode()) == expected
