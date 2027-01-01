"""Static checks for extracting a complete original prototype tree."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from runtime_extract import Extractor, extract_function

from luavibes import load
from luavibes.chunk.prototype import Prototype
from luavibes.errors import ChunkError, LuaError
from luavibes.jit.reader import STRIP, JitPrototype

ROOT = Path(__file__).resolve().parents[2]
FACTORY = b"""
local function before() return "before" end
local function factory(seed)
    local function first() return seed, "before" end
    local function second()
        local function nested() return seed, 3.25, "before", "child-only" end
        return nested
    end
    return first, second, {7, key = "value"}, 4.75, "before"
end
local function after() return "after" end
return before, factory, after
"""


def _assert_same_subtree(
    original: Prototype, extracted: Prototype, *, synthetic_names: bool = False
) -> None:
    source_frames = list(original.walk())
    result_frames = list(extracted.walk())
    assert [path for path, _ in source_frames] == [path for path, _ in result_frames]
    for (_, source), (_, result) in zip(source_frames, result_frames, strict=True):
        assert (source.params, source.flags, source.stack) == (
            result.params,
            result.flags,
            result.stack,
        )
        assert source.constants == result.constants
        assert source.code == result.code
        assert [(u.instack, u.index, u.kind) for u in source.upvalues] == [
            (u.instack, u.index, u.kind) for u in result.upvalues
        ]
        if isinstance(source, JitPrototype):
            assert isinstance(result, JitPrototype)
            assert result.objects == source.objects
        else:
            assert (source.line_defined, source.last_line) == (
                result.line_defined,
                result.last_line,
            )
        assert result.source is None and not result.lines and not result.locals
        if synthetic_names and result is extracted:
            assert [u.name for u in result.upvalues] == [
                f"__synthetic_upvalue_{i + 1}".encode() for i in range(len(source.upvalues))
            ]
        else:
            assert all(u.name is None for u in result.upvalues)


@pytest.mark.parametrize("strip", [False, True])
@pytest.mark.parametrize(
    "version",
    [
        "luajit-v2.0",
        "luajit-v2.1",
        "luajit-fr1",
        "jit-mips64",
    ],
)
def test_tracked_luajit_fixture(fixtures: Path, version: str, strip: bool) -> None:
    mode = "strip" if strip else "debug"
    data = (fixtures / "dialects" / f"{version}-{mode}.luac").read_bytes()
    original = load(data)
    standalone = extract_function(data, "0_1")
    result = load(standalone)
    assert result.length == len(standalone)
    assert result.stripped
    assert result.header.dump_flags == original.header.dump_flags | STRIP
    _assert_same_subtree(original.main.children[1], result.main)


@pytest.mark.parametrize(
    "fixture",
    [
        "chunks/x86_64-5.1-debug.luac",
        "chunks/mips64-5.1-debug.luac",
        "dialects/lnum32-debug.luac",
        "dialects/lnum64-debug.luac",
    ],
)
def test_tracked_puc_fixture(fixtures: Path, fixture: str) -> None:
    raw = (fixtures / fixture).read_bytes()
    original = load(raw)
    standalone = extract_function(raw, "main")
    result = load(standalone)
    assert result.length == len(standalone)
    assert result.header == original.header
    assert result.stripped
    _assert_same_subtree(original.main, result.main)


@pytest.mark.parametrize(
    "name",
    [
        "5.1",
        "5.2",
        "5.3",
        "5.4",
        "5.5",
        "lnum32",
        "lnum64",
        "compact54-le",
        "luajit-v2.0",
        "luajit-v2.1",
        "luajit-fr1",
    ],
)
def test_extract_factory_with_captured_descendants(name: str) -> None:
    jit = name.startswith("luajit")
    if jit:
        compiler = ROOT / ".cache/dialects" / name / "luajit"
        dump = "local f = assert(loadstring(io.read('*a'))); io.write(string.dump(f, %s))"
    else:
        compiler = (
            ROOT / ".cache/dialects" / name / "luac"
            if name.startswith("lnum")
            else ROOT / "artifacts/x86_64" / ("5.4" if name == "compact54-le" else name) / "luac"
        )
    if not compiler.is_file():
        pytest.skip(f"fixture compiler unavailable for {name}")

    extracted = []
    for strip in (False, True):
        args = (
            ["-e", dump % ("true" if strip else "false")]
            if jit
            else [*(["-s"] if strip else []), "-o", "-", "-"]
        )
        raw = subprocess.run(
            [str(compiler), *args], input=FACTORY, capture_output=True, check=True
        ).stdout
        if name == "compact54-le":
            header = load(raw).header
            raw = raw[: header.length - 17] + b"\0" + raw[header.length - 1 :]
        extractor = Extractor(raw)
        assert extractor.chunk.sha256 == load(raw).sha256
        original = dict(extractor.chunk.main.walk())["main.1"]
        assert len(original.children) == 2
        assert any(child.upvalues for child in original.children)
        assert any(child.children for child in original.children)
        standalone = extractor.extract("main.1")
        assert standalone == extractor.extract("0_1")
        assert standalone == extract_function(raw, "main.1")
        result = load(standalone)
        _assert_same_subtree(original, result.main)
        assert result.length == len(standalone)
        assert result.stripped
        for path, child in original.walk("main.1"):
            if child.upvalues:
                with pytest.raises(LuaError, match="has upvalues"):
                    extractor.extract(path)
                captured = load(extractor.extract(path, allow_captures=True))
                synthetic_names = extractor.chunk.version == "5.1"
                assert captured.stripped != synthetic_names
                _assert_same_subtree(child, captured.main, synthetic_names=synthetic_names)
                if result.header.main_upvalues is not None:
                    assert captured.header.main_upvalues == len(child.upvalues)
        extracted.append(standalone)
    assert extracted[0] == extracted[1]


@pytest.mark.parametrize("path", ["main.0", "main.2.0"])
def test_rejects_selected_root_with_captures(fixtures: Path, path: str) -> None:
    raw = (fixtures / "dialects/luajit-v2.1-debug.luac").read_bytes()
    with pytest.raises(LuaError, match="has upvalues"):
        extract_function(raw, path)


def test_rejects_invalid_input(fixtures: Path) -> None:
    raw = (fixtures / "dialects/luajit-v2.1-debug.luac").read_bytes()
    with pytest.raises(LuaError, match="not found"):
        extract_function(raw, "main.99")
    with pytest.raises(ChunkError, match="truncated"):
        extract_function(raw[:-1], "main.1")
    with pytest.raises(ChunkError, match="trailing data"):
        extract_function(raw + b"\0", "main.1")
    unsupported = (fixtures / "legacy/x86_64-5.0.3-strip.luac").read_bytes()
    with pytest.raises(ChunkError, match="unsupported extraction"):
        extract_function(unsupported, "main")
    damaged = bytearray(raw)
    function = load(raw).main.children[1]
    damaged[function.code_offset] = 255  # Low opcode byte on this little-endian dump.
    with pytest.raises(ChunkError, match="unknown LuaJIT opcode"):
        extract_function(bytes(damaged), "main.1")


@pytest.mark.parametrize("name", ["5.1", "lnum32", "lnum64"])
def test_lua51_synthetic_names_allow_native_capture_initialization(name: str) -> None:
    base = ROOT / ("artifacts/x86_64" if name == "5.1" else ".cache/dialects") / name
    compiler, interpreter = base / "luac", base / "lua"
    if not compiler.is_file() or not interpreter.is_file():
        pytest.skip(f"fixture toolchain unavailable for {name}")
    source = b"local x, y = 1, 2; return function(n) x=x+n; return x,y,function() return x end end"
    original = subprocess.run(
        [compiler, "-o", "-", "-"], input=source, capture_output=True, check=True
    ).stdout
    standalone = extract_function(original, "main.0", allow_captures=True)
    literal = '"' + "".join(f"\\{value:03}" for value in standalone) + '"'
    driver = (
        f"local f=assert(loadstring({literal}))\n"
        "assert(debug.setupvalue(f,1,40)=='__synthetic_upvalue_1')\n"
        "assert(debug.setupvalue(f,2,41)=='__synthetic_upvalue_2')\n"
        "local x,y,child=f(2)\n"
        "assert(x==42 and y==41 and child()==42)\n"
    )
    subprocess.run([interpreter, "-"], input=driver.encode(), capture_output=True, check=True)
