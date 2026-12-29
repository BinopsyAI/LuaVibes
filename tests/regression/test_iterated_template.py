"""Old LuaJIT dumps can lose hash reservations observed through pairs."""

from __future__ import annotations

from itertools import pairwise

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import assemble, assembly, listing, load, reconstruct

EARLY = "luajit-2.0-2024-01-fr1"
SOURCE = """
return function(a, f)
    local t = {x=a.i, y=f(a.j), z=a.j, w=a.k}
    for k,v in pairs(t) do consume(k,v) end
end
"""


def _compiler(profile: str) -> Compiler:
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("build the optional LuaJIT compiler and historical writer")
    compiler = Compiler("luajit", profile, "strip")
    compiler.provenance()
    return compiler


def test_resident_iteration_uses_dumped_reservations() -> None:
    raw = _compiler(EARLY).dump(SOURCE)
    current = _compiler("luajit-v2.0")
    chunk = load(raw)
    result = reconstruct(chunk, strict=True)
    assert assemble(assembly(raw)) == raw
    assert result.source == reconstruct(chunk, source_map=False).source
    native = listing(chunk)["functions"][1]["instructions"]
    tdup = next(i["pc"] for i in native if i["name"] == "TDUP")
    assert [d.pc for d in result.diagnostics if d.code == "iterated-template"] == [tdup]
    assert result.source_map
    lines = result.source_map["lines"]
    assert (lines[1]["start_pc"], lines[1]["end_pc"]) == (tdup, tdup)
    assert [r["pc"] for r in lines[2:6]] == [i["pc"] for i in native if i["name"] == "TSETS"]
    assert all(r["end_pc"] + 1 == s["start_pc"] for r, s in pairwise(lines[1:6]))

    # Compare only these hand-written fixtures. Re-interning a field before
    # its value can shift operand indexes, so do not assert byte identity.
    original = "".join(f"\\{b:03d}" for b in raw)
    harness = f"""
local original = assert(loadstring("{original}"))()
local restored = (function() {result.source} end)()
local function trial(fn, a, y)
    local events = {{}}
    function consume(k,v) events[#events+1] = k .. "=" .. tostring(v) end
    local function make(j)
        events[#events+1] = "called " .. tostring(j)
        return y, "discard"
    end
    fn(a, make)
    assert(events[1] == "called " .. tostring(a.j))
    return table.concat(events, ",")
end
for i=0,15 do
    local a = {{ i=i%2==1 and 2 or nil, j=i%4>=2 and "a" or nil, k=i%8>=4 and 5 or nil }}
    local y = i>=8 and -1 or nil
    assert(trial(original,a,y) == trial(restored,a,y))
end
"""
    assert execute(runtime(current), harness.encode()) == (b"", b"")


@pytest.mark.parametrize(
    ("writer", "source"),
    [
        ("luajit-v2.0", SOURCE),
        (EARLY, SOURCE.replace("pairs(t)", "ipairs(t)")),
        (EARLY, SOURCE.replace("pairs(t)", "pairs(a)")),
        (EARLY, SOURCE.replace("pairs(t)", "f(t)")),
        (EARLY, SOURCE.replace("{x=", "{n=1, x=")),
        (EARLY, SOURCE.replace("for k,v", "t = a; for k,v")),
        (EARLY, SOURCE.replace("f(a.j)", "function() return a.j end")),
    ],
)
def test_require_empty_template_and_matching_iterator(writer: str, source: str) -> None:
    chunk = _compiler(writer).compile(source)
    result = reconstruct(chunk, strict=True)
    assert not any(d.code == "iterated-template" for d in result.diagnostics)
