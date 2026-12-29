"""Verify runtime guest engines and their pinned local build receipts."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import runtime_engines as engines
from check_patterns import runtime
from pattern_compilers import native_compilers
from targets import digest

from luavibes import Chunk, load, reconstruct, verify
from luavibes.patterns.signatures import profile
from luavibes.verify import _Failure, _program


def test_missing_engine_does_not_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_fetch(*args: object) -> None:
        pytest.fail("engine_path must not fetch source archives")

    monkeypatch.setattr(engines, "OUT", tmp_path)
    monkeypatch.setattr(engines, "fetch", fail_fetch)
    with pytest.raises(FileNotFoundError, match=r"build.json"):
        engines.engine_path("luajit-fr1")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("profile", "filename"), [("luajit-fr1", "luajit"), ("lua51-st32", "luac")]
)
def test_engine_rejects_modified_binary(
    profile: str, filename: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engines, "OUT", tmp_path)
    path = engines.dialect_path(profile)
    path.parent.mkdir()
    path.write_bytes(b"original")
    inputs, flags = engines.dialect_recipe(profile)
    checksum = engines.sums("SHA512SUMS")[engines.TARGET.directory.name + ".tgz"]
    receipt = engines.dialect_metadata(profile, inputs, flags, checksum)
    receipt["sha256"] = digest(path)
    if profile in engines.WIRE_VARIANTS:
        compiler = path.with_name("luac")
        compiler.write_bytes(b"original compiler")
        receipt["luac_sha256"] = digest(compiler)
    path.with_name("build.json").write_text(json.dumps(receipt))
    path.with_name(filename).write_bytes(b"modified")

    with pytest.raises(ValueError, match="checksum or build metadata mismatch"):
        engines.engine_path(profile)


def test_reject_dynamically_linked_engine() -> None:
    path = engines.CACHE / "dialects" / "luajit-fr1" / "luajit"
    if not path.is_file() or shutil.which("readelf") is None:
        pytest.skip("native dynamic LuaJIT and readelf are required")
    with pytest.raises(ValueError, match="expected a static executable"):
        engines.check_static(path)


@pytest.mark.parametrize(
    ("profile", "version", "fr2"),
    [
        ("luajit-v2.0", 1, False),
        ("luajit-fr1", 2, False),
        ("luajit-v2.1", 2, True),
        *(
            (profile, writer.dump_revision, fr2)
            for profile, (writer, fr2) in engines.HISTORICAL.items()
        ),
    ],
)
def test_static_jit_dump_profile(profile: str, version: int, fr2: bool) -> None:
    if not engines.dialect_path(profile).is_file() or shutil.which("readelf") is None:
        pytest.skip("prepare static LuaJIT runtime engines and install readelf")
    path = engines.engine_path(profile)
    dump = subprocess.check_output(
        [path, "-joff", "-e", "io.write(string.dump(function() return 42 end, true))"],
        env={},
        timeout=10,
    )
    assert dump[:4] == b"\x1bLJ" + bytes([version])
    assert bool(dump[4] & 8) is fr2


@pytest.mark.parametrize("bits", [32, 64])
def test_static_lnum_numeric_profile(bits: int) -> None:
    profile = f"lnum{bits}"
    if not engines.dialect_path(profile).is_file() or shutil.which("readelf") is None:
        pytest.skip("prepare static LNUM runtime engines and install readelf")
    output = subprocess.check_output(
        [engines.engine_path(profile), "-v", "-e", "print(6*7)"],
        stderr=subprocess.STDOUT,
        env={},
        timeout=10,
    )
    assert f"(double int{bits})".encode() in output
    assert output.endswith(b"42\n")


@pytest.mark.parametrize(
    ("profile", "header", "rounding"),
    [
        ("lua51-st32", "1b4c75615100010404040800", b"0.5"),
        ("lnum32-float", "1b4c75615100010404040404", b"0"),
    ],
)
def test_static_lua51_wire_profile(profile: str, header: str, rounding: bytes) -> None:
    if not engines.dialect_path(profile).is_file() or shutil.which("readelf") is None:
        pytest.skip("prepare the static Lua 5.1 wire engines and install readelf")
    compiler = engines.compiler_path(profile)
    vm = engines.engine_path(profile)
    source = (
        rb'''
        local large = 16777216.0
        local function embedded()
            return "one\000two"
        end
        assert(#embedded() == 7 and embedded():byte(4) == 0)
        local s = "'''
        + b"x" * 300
        + rb""""
        assert(#s == 300 and s:sub(300) == "x")
        print(embedded():sub(5), 16777217, (large + 0.5) - large)
    """
    )
    for args in ([], ["-s"]):
        chunk = subprocess.check_output(
            [compiler, *args, "-o", "-", "-"], input=source, env={}, timeout=10
        )
        assert chunk[:12] == bytes.fromhex(header)
        output = subprocess.check_output([vm, "-"], input=chunk, env={}, timeout=10)
        assert output == b"two\t16777217\t" + rounding + b"\n"


@pytest.fixture
def lnum_float_chunk() -> Chunk:
    if not engines.dialect_path("lnum32-float").is_file() or shutil.which("readelf") is None:
        pytest.skip("prepare the static LNUM32 float runtime and install readelf")
    return load(
        subprocess.check_output(
            [engines.compiler_path("lnum32-float"), "-s", "-o", "-", "-"],
            input=b"local d=16777216.0; return 16777217, 1.25, (d + .5) - d",
            env={},
            timeout=10,
        )
    )


def test_verify_selects_single_precision_compiler(
    lnum_float_chunk: Chunk, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUAVIBES_COMPILER_ROOT", str(engines.ARTIFACTS.parent))
    result = verify(lnum_float_chunk, reconstruct(lnum_float_chunk))
    assert result.status == "exact"
    assert result.compiler == str(engines.compiler_path("lnum32-float").resolve())
    assert profile(lnum_float_chunk) == "Lua 5.1 lnum32 float32/i32"


def test_missing_single_precision_compiler_never_falls_back(
    lnum_float_chunk: Chunk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUAVIBES_COMPILER_ROOT", str(tmp_path))
    fallback = tmp_path / "luac"
    fallback.touch(mode=0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(_Failure, match="missing LNUM32 float compiler"):
        _program(lnum_float_chunk, None)
    assert _program(lnum_float_chunk, fallback) == fallback
    unsupported = replace(lnum_float_chunk, header=replace(lnum_float_chunk.header, size_t=8))
    with pytest.raises(_Failure, match="unsupported compiler layout"):
        _program(unsupported, None)


def test_verify_rejects_invalid_single_precision_receipt(
    lnum_float_chunk: Chunk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUAVIBES_COMPILER_ROOT", str(tmp_path))
    actual = engines.compiler_path("lnum32-float")
    directory = tmp_path / ".cache/runtime7/engines/lnum32-float"
    directory.mkdir(parents=True)
    shutil.copy2(actual, directory / "luac")
    receipt = json.loads(actual.with_name("build.json").read_text())
    receipt["luac_sha256"] = "0" * 64
    (directory / "build.json").write_text(json.dumps(receipt))
    with pytest.raises(_Failure, match="checksum differs"):
        _program(lnum_float_chunk, None)


@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_single_precision_pattern_producer(mode: str, lnum_float_chunk: Chunk) -> None:
    producer = next(c for c in native_compilers() if c.name == f"lnum/lnum32-float/x86_64/{mode}")
    stamp = producer.provenance()
    assert stamp["source"] == engines.RELEASES["5.1"][1]
    assert stamp["number_bits"] == stamp["integer_bits"] == 32
    assert "-DLNUM_FLOAT" in stamp["flags"].split()
    source = "local n=16777216.0; print((n + 0.5) - n)"
    chunk = producer.compile(source)
    assert chunk.header == lnum_float_chunk.header
    assert chunk.stripped is (mode == "strip")
    assert profile(chunk) == "Lua 5.1 lnum32 float32/i32"
    cmd = runtime(producer)
    assert cmd == [str(engines.engine_path("lnum32-float")), "-"]
    assert subprocess.check_output(cmd, input=source.encode(), env={}, timeout=10) == b"0\n"
