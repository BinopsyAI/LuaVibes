from __future__ import annotations

import json
from pathlib import Path

import build_dialects
import pytest
from pattern_compilers import Compiler
from targets import digest


@pytest.mark.parametrize("profile", build_dialects.HISTORICAL)
def test_historical_pattern_writer_provenance(
    profile: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_dialects, "OUT", tmp_path)
    writer, fr2 = build_dialects.HISTORICAL[profile]
    directory = tmp_path / profile
    directory.mkdir()
    exe = directory / "luajit"
    exe.write_bytes(b"synthetic writer contents")
    receipt = directory / "build.json"
    stamp = {
        "version": f"LuaJIT {writer.version} -- synthetic writer receipt",
        "flags": writer.flags(fr2),
        "inputs": {writer.name: writer.sha256},
        "files": {"luajit": digest(exe)},
    }
    receipt.write_text(json.dumps(stamp))
    compiler = Compiler("luajit", profile, "strip")
    assert compiler.version == writer.lua_version.removeprefix("LuaJIT ")
    assert compiler.provenance() == {
        "family": "luajit",
        "release": profile,
        "target": "x86_64",
        "mode": "strip",
        "source": writer.sha256,
        "flags": writer.flags(fr2),
    }

    for mismatch in (
        {"version": "LuaJIT 0.0.0"},
        {"flags": "invalid flags"},
        {"inputs": {writer.name: "invalid archive checksum"}},
        {"files": {"luajit": "invalid compiler checksum"}},
    ):
        receipt.write_text(json.dumps(stamp | mismatch))
        with pytest.raises(ValueError, match="unverified dialect compiler"):
            compiler.provenance()


@pytest.mark.parametrize("profile", build_dialects.HISTORICAL)
@pytest.mark.parametrize("mode", ("debug", "strip"))
def test_historical_pattern_writer_respects_dump_mode(profile: str, mode: str) -> None:
    compiler = Compiler("luajit", profile, mode)
    if not (build_dialects.OUT / profile / "build.json").is_file():
        pytest.skip("build optional reference writers with --jit-history")
    compiler.provenance()
    chunk = compiler.compile("local n = 1; return n")
    assert chunk.stripped == (mode == "strip")
