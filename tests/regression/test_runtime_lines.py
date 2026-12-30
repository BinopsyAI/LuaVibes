"""Exercise synthetic PC lines with the trusted compilers and VMs."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from runtime_extract import extract_function
from runtime_lines import with_pc_lines
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, load
from luavibes.errors import ChunkError
from luavibes.jit.reader import STRIP

PROFILES = [
    *(Compiler("target", RELEASES[v][0], "debug") for v in ("5.1", "5.2", "5.3", "5.4", "5.5")),
    *(Compiler("lnum", variant, "debug") for variant in ("lnum32", "lnum64", "lnum32-float")),
    *(
        Compiler("luajit", variant, "debug")
        for variant in ("luajit-v2.0", "luajit-fr1", "luajit-v2.1")
    ),
]

SYNTHETIC = """
local offset = 1
return function(select_first)
    offset = offset + 1
    local result = 0
    if select_first then
        result = offset + 30
    else
        result = offset + 40
    end
    return result, function() return offset end
end
"""


@pytest.fixture(params=PROFILES, ids=lambda compiler: compiler.name)
def compiler(request: pytest.FixtureRequest) -> Compiler:
    writer = request.param
    try:
        writer.provenance()
    except OSError:
        pytest.skip(f"optional compiler unavailable for {writer.name}")
    return writer


def _startup(b: bytes) -> str:
    # Decimal escapes also work in Lua 5.1. The only embedded bytes are trusted
    # synthetic fixture dumps compiled by the profile under test.
    literal = '"' + "".join(f"\\{value:03}" for value in b) + '"'
    return f"local target = assert((loadstring or load)({literal}))\n"


def test_window_retains_absolute_pc_numbers(compiler: Compiler) -> None:
    # Cross the short-delta and single-byte line table boundaries.
    source = "return function(x)\n" + "x=x+1\n" * 310 + "return x end"
    original = extract_function(compiler.dump(source), "main.0")
    marked = with_pc_lines(original, window=(153, 281))
    before, after = load(original), load(marked)
    assert compare_chunks(before, after).status == "exact"
    assert after.main.lines == [
        pc if 153 <= pc <= 281 else 0 for pc in range(1, len(before.main.code) + 1)
    ]
    script = (
        _startup(marked)
        + """
    local observed = 0
    debug.sethook(function(_,line)
      if line and line > 0 and debug.getinfo(2,"f").func == target then
        assert(153 <= line and line <= 281)
        observed = observed + 1
      end
    end, "l")
    local value = target(5)
    debug.sethook()
    assert(value == 315 and observed > 0)
    """
    )
    assert execute(runtime(compiler), script.encode()) == (b"", b"")
    for window in [(0, 1), (3, 2), (1, len(before.main.code) + 1), (True, 1)]:
        with pytest.raises(ValueError, match="PC window"):
            with_pc_lines(original, window=window)


def test_native_line_events(compiler: Compiler) -> None:
    data = extract_function(compiler.dump(SYNTHETIC), "main.0", allow_captures=True)
    before = load(data)
    marked = with_pc_lines(data)
    after = load(marked)
    assert marked != data
    assert compare_chunks(before, after).status == "exact"
    assert before.main.lines == []
    assert after.main.lines == list(range(1, len(before.main.code) + 1))
    assert after.main.children[0].lines == []
    assert after.main.children[0].code == before.main.children[0].code
    assert after.header.dump_flags == before.header.dump_flags & ~STRIP

    pc_count = len(before.main.code)
    code = (
        _startup(marked)
        + f"""
        assert(debug.setupvalue(target, 1, 10))
        local lines = {{}}
        local function hook(event, line)
            if debug.getinfo(2, "f").func == target then
                assert(event == "line" and line >= 1 and line <= {pc_count})
                lines[line] = true
            end
        end
        debug.sethook(hook, "l")
        local first, child = target(true)
        assert(first == 41 and child() == 11)
        debug.sethook()
        assert(lines[1])
        local first_lines = lines
        lines = {{}}
        debug.sethook(hook, "l")
        local second = target(false)
        debug.sethook()
        assert(second == 52 and lines[1])
        local differs = false
        for pc in pairs(first_lines) do
            if not lines[pc] then differs = true end
        end
        assert(differs)
    """
    )
    assert execute(runtime(compiler), code.encode()) == (b"", b"")


@pytest.mark.parametrize(
    "profile",
    [
        Compiler("target", RELEASES["5.4"][0], "debug"),
        Compiler("target", RELEASES["5.5"][0], "debug"),
        Compiler("luajit", "luajit-v2.0", "debug"),
        Compiler("luajit", "luajit-v2.1", "debug"),
    ],
    ids=lambda compiler: compiler.name,
)
def test_pc_lines_past_short_encoding(profile: Compiler) -> None:
    try:
        profile.provenance()
    except OSError:
        pytest.skip(f"optional compiler unavailable for {profile.name}")
    original = extract_function(
        profile.dump("return function(x)\n" + "x = x + 1\n" * 300 + "return x\nend"), "main.0"
    )
    marked = with_pc_lines(original)
    parsed = load(marked)
    assert len(parsed.main.code) > 256
    assert parsed.main.lines == list(range(1, len(parsed.main.code) + 1))
    code = (
        _startup(marked)
        + """
        local max = 0
        debug.sethook(function(_, line)
            if debug.getinfo(2, "f").func == target and line > max then max = line end
        end, "l")
        assert(target(5) == 305)
        debug.sethook()
        assert(max > 256)
    """
    )
    assert execute(runtime(profile), code.encode()) == (b"", b"")


def test_compact_header_is_preserved() -> None:
    writer = Compiler("compact", RELEASES["5.4"][0], "debug")
    try:
        writer.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable for compact-header fixture")
    compact = extract_function(writer.dump("return function(x) return x + 7 end"), "main.0")
    marked = with_pc_lines(compact)
    p = load(marked)
    assert p.header.variant == "compact54-le"
    assert marked[: p.header.length] == compact[: p.header.length]
    assert p.main.lines == list(range(1, len(p.main.code) + 1))

    stock = Compiler("target", RELEASES["5.4"][0], "debug")
    standard = extract_function(stock.dump("return function(x) return x + 7 end"), "main.0")
    standard_header = standard[: load(standard).header.length]
    normalized = standard_header + compact[p.header.length :]
    marked_normalized = with_pc_lines(normalized)
    assert marked_normalized == standard_header + marked[p.header.length :]
    driver = _startup(marked_normalized) + "assert(target(35) == 42)\n"
    assert execute(runtime(stock), driver.encode()) == (b"", b"")


def test_refuses_existing_lines_or_trailing_data(compiler: Compiler) -> None:
    raw = compiler.dump("return function() return 2 end")
    with pytest.raises(ChunkError, match="stripped standalone"):
        with_pc_lines(raw)
    stripped = extract_function(raw, "main.0")
    with pytest.raises(ChunkError, match="trailing data"):
        with_pc_lines(stripped + b"x")
    with pytest.raises(ChunkError, match="stripped standalone"):
        with_pc_lines(with_pc_lines(stripped))
