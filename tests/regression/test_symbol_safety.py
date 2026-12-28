"""Use ordinary synthetic sources to exercise symbol lifetimes and line provenance."""

from __future__ import annotations

from typing import Any

import pytest
from build_dialects import OUT
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import LuaError, apply_symbols, decompile, load, symbol_map
from luavibes.chunk.prototype import Chunk

VERSIONS = [*RELEASES, "luajit-v2.0", "luajit-v2.1", "luajit-fr1"]
CAPTURE = b"""local x=1
local function read()
  return x
end
x=2
print(read())
"""


def pair(version: str, source: bytes) -> tuple[Chunk, Chunk]:
    def build(strip: bool) -> Chunk:
        if version.startswith("luajit"):
            exe = OUT / version / "luajit"
            if not exe.is_file():
                pytest.skip("Optional LuaJIT compiler is unavailable")
            flag = str(strip).lower()
            command = [
                str(exe),
                "-joff",
                "-e",
                f'local f=assert(loadstring(io.read("*a"),"=test"));io.write(string.dump(f,{flag}))',
            ]
        else:
            exe = ARTIFACTS / "x86_64" / version / "luac"
            command = [str(exe), *(["-s"] if strip else []), "-o", "-", "-"]
        return load(execute(command, source)[0])

    return build(True), build(False)


@pytest.fixture(params=VERSIONS)
def capture(request: pytest.FixtureRequest) -> tuple[Chunk, dict[str, Any]]:
    target, debug = pair(request.param, CAPTURE)
    return target, symbol_map(target, debug)


def test_local_must_cover_writes_after_capture(capture: tuple[Chunk, dict[str, Any]]) -> None:
    target, data = capture
    source = decompile(apply_symbols(target, data), strict=True)
    assert "return x" in source and "x = 2" in source
    x, read = data["functions"][0]["locals"]
    # Ending x right before the assignment used to redirect the write to
    # 'read'. The generated closure would then return 1 instead of 2.
    x["end_pc_exclusive"] = read["start_pc"]
    with pytest.raises(LuaError, match="captured local lifetime"):
        apply_symbols(target, data)
    assert not target.main.locals and not target.main.lines and target.symbols is None


def test_disagreeing_capture_names(capture: tuple[Chunk, dict[str, Any]]) -> None:
    target, data = capture
    data["functions"][1]["upvalues"][0].update(name="different", name_hex=None)
    with pytest.raises(LuaError, match="capture name"):
        apply_symbols(target, data)


def test_line_table_uses_real_definition_bounds(capture: tuple[Chunk, dict[str, Any]]) -> None:
    target, data = capture
    donor = data["functions"][1]
    first, last = donor["reference_definition_ranges"][0]
    for invalid in (first - 1, last + 1, 0):
        donor["candidate_line_by_pc"][0] = invalid
        with pytest.raises(LuaError, match="source line"):
            apply_symbols(target, data)
    donor["candidate_line_by_pc"][0] = first
    donor["reference_definition_ranges"].append([first, last + 1])
    with pytest.raises(LuaError, match="ranges disagree"):
        apply_symbols(target, data)


def test_reject_misordered_or_crossing_scopes(capture: tuple[Chunk, dict[str, Any]]) -> None:
    target, data = capture
    variables = data["functions"][0]["locals"]
    variables.reverse()
    with pytest.raises(LuaError, match="unordered"):
        apply_symbols(target, data)
    variables.reverse()
    variables[0]["end_pc_exclusive"] -= 1
    with pytest.raises(LuaError, match="crossing"):
        apply_symbols(target, data)


@pytest.mark.parametrize("version", VERSIONS)
def test_recursive_bindings_and_nested_scopes(version: str) -> None:
    source = b"""
    local function inactive(z)
        local function unused() return unused, z end
    end
    local saved = {}
    for i=1,3 do
        local value = i
        local function read(n)
            if n > 0 then return read(n - 1) end
            return function() return value end
        end
        saved[i] = read(2)
        value = value + 1
    end
    for _, item in ipairs(saved) do print(item()) end
    """
    target, debug = pair(version, source)
    for donor in (debug, symbol_map(target, debug)):
        assisted = apply_symbols(target, donor)
        assert decompile(assisted) == decompile(debug)
    data = symbol_map(target, debug)
    data["functions"][1]["locals"][0]["start_pc"] += 1
    with pytest.raises(LuaError, match="parameter lifetimes"):
        apply_symbols(target, data)
    data = symbol_map(target, debug)
    grandchild = next(f for f in data["functions"] if f["path"] == "main.1.0")
    grandchild["upvalues"][0].update(name="other", name_hex=None)
    with pytest.raises(LuaError, match="capture name"):
        apply_symbols(target, data)


@pytest.mark.parametrize("version", VERSIONS)
def test_loop_bindings_begin_at_body_entry(version: str) -> None:
    source = b"""
    local total=0
    for i=1,3 do total=total+i end
    for _, amount in ipairs({1,2,3}) do total=total+amount end
    print(total)
    """
    target, debug = pair(version, source)
    assert decompile(apply_symbols(target, debug)) == decompile(debug)
    for name in ("i", "amount"):
        data = symbol_map(target, debug)
        local = next(v for v in data["functions"][0]["locals"] if v["name"] == name)
        local["start_pc"] += 1
        with pytest.raises(LuaError, match="loop variable"):
            apply_symbols(target, data)


@pytest.mark.parametrize("version", VERSIONS)
def test_reused_register_cannot_extend_a_capture(version: str) -> None:
    source = b"""
    local read
    do
        local x = 1
        read = function() return x end
    end
    local y = 2
    print(read(), y)
    """
    target, debug = pair(version, source)
    data = symbol_map(target, debug)
    assert decompile(apply_symbols(target, data)) == decompile(debug)
    read, x, _ = data["functions"][0]["locals"]
    # The VM closes x before assigning y in the same register. Extending
    # x to the end of the function otherwise makes read() return 2.
    x["end_pc_exclusive"] = read["end_pc_exclusive"]
    with pytest.raises(LuaError, match="outlives"):
        apply_symbols(target, data)


@pytest.mark.parametrize("begin,end", [("for j=1,3 do", "end"), ("repeat", "until i>=3")])
def test_jump_to_a_closing_label(begin: str, end: str) -> None:
    source = f"""
    local saved = {{}}
    local i = 0
    {begin}
        i = i + 1
        local x = i
        saved[i] = function() return x end
        if i == 2 then goto cont end
        ::cont::
    {end}
    return saved
    """
    target, debug = pair("5.5", source.encode())
    assert apply_symbols(target, symbol_map(target, debug)).main.locals == debug.main.locals
