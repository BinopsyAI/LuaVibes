"""LuaJIT can store copied assignment operands right to left."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import load, reconstruct

FIELDS = """
return function(t, a, b, c)
    t.x, t.y, t.z = a, b, c
    return t
end
"""


@pytest.fixture(params=["luajit-v2.0", "luajit-v2.1", "luajit-fr1"])
def writer(request: pytest.FixtureRequest) -> Compiler:
    compiler = Compiler("luajit", request.param, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional LuaJIT compiler")
    return compiler


@pytest.mark.parametrize(
    ("source", "keys"),
    [
        (FIELDS, ("x", "y", "z")),
        (
            """
return function(a, b, c)
    local t = make({}, {key = u})
    t.x, t.y, t.z = a, b, c
    return t
end
""",
            ("x", "y", "z"),
        ),
        (
            """
local t = {}
local function f() return 3 end
t.x, t.y, t.z = f, f, f
return t
""",
            ("x", "y", "z"),
        ),
        (
            """
return function(t, a, b, c)
    t.x, t.y = a, b
    t.z = c
    return t
end
""",
            ("x", "y"),
        ),
        (
            "return function(t, a, b, c, d) t.w, t.x, t.y, t.z = a, b, c, d; return t end",
            ("w", "x", "y", "z"),
        ),
    ],
    ids=["parameters", "call-result", "closure-local", "following-store", "wide-assignment"],
)
def test_copied_field_values_round_trip(
    writer: Compiler, source: str, keys: tuple[str, ...]
) -> None:
    raw = writer.dump(source)
    result = reconstruct(load(raw), strict=True)
    assert writer.dump(result.source) == raw
    lines = [
        line
        for line, text in enumerate(result.source.splitlines(), 1)
        if " = " in text
        and tuple(part.rsplit(".", 1)[-1] for part in text.split(" = ")[0].split(", ")) == keys
    ]
    (line,) = lines
    assert result.source_map
    site = next(entry for entry in result.source_map["lines"] if entry["generated_line"] == line)
    # Exactly one MOVE per non-final value, then one TSETS per field.
    assert site["end_pc"] - site["start_pc"] + 1 == len(keys) * 2 - 1


@pytest.mark.parametrize(
    "body",
    [
        "local x, y = a, b; t.z = c; t.y = y; t.x = x; return t",
        "if probe then return t.x, t.y, t.z end; t.x, t.y, t.z = a, b, c; return t",
        "local x, y = a, b; t.z = c; t.y = y; t.x = x; return t, x",
    ],
    ids=["separate-stores", "reused-keys", "live-local"],
)
def test_copied_field_values_need_reverse_key_evidence(writer: Compiler, body: str) -> None:
    raw = writer.dump(f"return function(t, a, b, c) {body} end")
    result = reconstruct(load(raw), strict=True)
    assert writer.dump(result.source) == raw
    stores = [text.strip() for text in result.source.splitlines() if " = " in text and "." in text]
    assert [text.split(" = ")[0].rsplit(".", 1)[-1] for text in stores] == ["z", "y", "x"]


def test_copied_field_values_keep_newindex_order(writer: Compiler) -> None:
    result = reconstruct(writer.compile(FIELDS), strict=True)
    # The nil value still triggers a store and must be seen by __newindex.
    script = f"""
local parallel = (function() {result.source} end)()
local got = {{}}
local t = setmetatable({{}}, {{
    __newindex = function(_, key, value)
        got[#got + 1] = key .. ":" .. tostring(value)
    end,
}})
assert(parallel(t, 11, nil, 33) == t)
assert(table.concat(got, ",") == "z:33,y:nil,x:11")
"""
    assert execute(runtime(writer), script.encode()) == (b"", b"")


def test_captured_table_can_change_between_stores(writer: Compiler) -> None:
    source = """
return function(t, a, b, c)
    publish(function(replacement) t = replacement end)
    t.x, t.y, t.z = a, b, c
    return t
end
"""
    result = reconstruct(writer.compile(source), strict=True)
    script = f"""
local change
function publish(fn) change = fn end
local function trial(fn)
    local replacement = {{}}
    local first = setmetatable({{}}, {{
        __newindex = function(_, key, value)
            assert(key == "z" and value == 33)
            change(replacement)
        end,
    }})
    assert(fn(first, 11, 22, 33) == replacement)
    assert(replacement.x == 11 and replacement.y == 22 and replacement.z == nil)
end
trial((function() {source} end)())
trial((function() {result.source} end)())
"""
    assert execute(runtime(writer), script.encode()) == (b"", b"")
