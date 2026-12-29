"""Compare identical text with several genuine LuaJIT 2.1 dump writers."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import assemble, assembly, compare_chunks, load, reconstruct, verify
from luavibes.cli import main
from luavibes.decompiler.jit_order import physical_order
from luavibes.jit.profiles import HISTORY, Writer
from luavibes.jit.reader import FR2
from luavibes.verify import _historical_program

WRITERS = [(w, fr2) for w in HISTORY if w.dump_revision == 2 for fr2 in w.frame_modes]
ARGUMENT = "local keep,f=...; return keep({a=1,zz=f(2),foo=3})"
DUPLICATE = (
    'local f,g=...; return {m=1,a=2,["x.y"]=3,zulu=f(4),retained=g(5),retained=f(14),zulu=f(13)}'
)


@pytest.fixture(params=WRITERS, ids=lambda v: v[0].variant(v[1]))
def writer(request: pytest.FixtureRequest) -> tuple[Writer, bool]:
    profile, fr2 = request.param
    if not (OUT / profile.variant(fr2) / "build.json").is_file():
        pytest.skip("build optional reference writers with --jit-history")
    _historical_program(profile, fr2)
    return profile, fr2


def _dump(writer: tuple[Writer, bool], src: str) -> bytes:
    profile, fr2 = writer
    # Compiler.dump parses and dumps text without invoking the loaded function.
    return Compiler("luajit", profile.variant(fr2), "strip").dump(src)


@pytest.mark.parametrize(
    "source",
    [
        ARGUMENT,
        DUPLICATE,
        "local f,g=...; return nil,{a=1,zz=f(2),foo=3,zz=g(4)}",
        "local f,g=...; return nil,{a=1,zz=f(2),foo=3},(g(4))",
        "local f,g=...; return {a=1,bb=2,p=3,first={x=nil,y=f(4)},second={x=nil,y=f(4)}},f",
        "local f,g=...; return {a=1,bb=2,p=3,first={x=f(3),x=g(4)},second={x=f(3),x=g(4)}},f",
        "local f,g=...; return {q=1,bb=f(2),qz=g(3),n=f(4),alias=5,p=6,red=7,"
        "bar=8,g3=9,n=nil,qz=nil}",
        "return {foo=1,bar=x,baz=3}",
        "return {one=1,two=2,three=3,four=4,five=5}",
        r'return {["\000"]=false,[""]=true,["end"]=7,d=8,["\255"]=4}',
        'return {["a-b"]=1,foo=false,["end"]=2,aa=33,bc=44}',
        "return {name=x,active=enabled(),color=y}",
        "return function(flag) local t={first=1,second=2};t.flag=flag;return t end",
    ],
)
def test_same_writer_round_trip(writer: tuple[Writer, bool], source: str) -> None:
    raw = _dump(writer, source)
    chunk = load(raw)
    assert bool(chunk.header.dump_flags & FR2) == writer[1]
    result = reconstruct(chunk)
    result.require_strict()
    assert result.source == reconstruct(chunk, source_map=False).source
    assert result.source_map
    assert compare_chunks(chunk, load(_dump(writer, result.source))).status == "exact"
    assert assemble(assembly(raw)) == raw
    if writer[0].name == "luajit-2024-01":
        assert not physical_order(chunk)
    elif source == "return {foo=1,bar=x,baz=3}":
        assert physical_order(chunk)
        assert any(d.code == "template-order" and d.pc == 1 for d in result.diagnostics)
    if source == ARGUMENT:
        assert "return " in result.source and ".zz =" not in result.source


def test_runtime_field_order(writer: tuple[Writer, bool]) -> None:
    # Only the synthetic program above is run, using the current trusted VM.
    vm = Compiler("luajit", "luajit-v2.1" if writer[1] else "luajit-fr1", "strip")
    vm.provenance()
    harness = """
        local function f(x) print("first",x); return x,nil,7 end
        local function g(x) print("second",x); return x end
        local t=(function(...) %s end)(f,g)
        print(t.m,t.a,t["x.y"],t.retained,t.zulu)
    """
    result = reconstruct(load(_dump(writer, DUPLICATE)))
    expected = execute(runtime(vm), (harness % DUPLICATE).encode())[0]
    assert expected.endswith(b"1\t2\t3\t14\t13\n")
    assert execute(runtime(vm), (harness % result.source).encode())[0] == expected


def test_history_report(
    writer: tuple[Writer, bool], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile, fr2 = writer
    src, dst = tmp_path / "input.luac", tmp_path / "source.lua"
    report, sidecar = tmp_path / "report.json", tmp_path / "map.json"
    src.write_bytes(_dump(writer, ARGUMENT))
    original = load(src)
    result = reconstruct(original)
    primary = verify(original, result)
    assert primary.status == "structural"
    assert "jit_history" not in primary.details
    assert (
        main(
            [
                "--strict",
                "--verify-jit-history",
                "--json",
                "--verify-report",
                str(report),
                "--source-map",
                str(sidecar),
                "-o",
                str(dst),
                str(src),
            ]
        )
        == 0
    )
    info = json.loads(report.read_text())
    assert info == json.loads(capsys.readouterr().out)
    assert info["status"] == "exact" and not info["executed"]
    assert info["source_sha256"] == hashlib.sha256(dst.read_bytes()).hexdigest()
    assert dst.read_text() == result.source + "\n"
    assert json.loads(sidecar.read_text())["verification"]["details"] == info["details"]
    h = info["details"]["jit_history"]
    assert h["selected"] == profile.variant(fr2)
    assert h["writers"][0] == {"profile": "default", **primary.as_dict()}
    other = next(row for row in h["writers"] if row["profile"] == h["selected"])
    assert other["revision"] == profile.revision and other["archive_sha256"] == profile.sha256
    assert other["compiler"] == info["compiler"]
    assert (
        other["compiler_sha256"] == hashlib.sha256(Path(info["compiler"]).read_bytes()).hexdigest()
    )
    assert other["status"] == "exact"
    assert all(not w["executed"] for w in h["writers"])
    assert verify(original, result.source, jit_history=True).status == "exact"
    # Removing the callback is a real discrepancy, independent of writer order.
    assert not verify(original, "return {}", jit_history=True).passed


def test_references_are_optional_and_protected(
    writer: tuple[Writer, bool], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, fr2 = writer
    raw = _dump(writer, ARGUMENT)
    src = tmp_path / "test.luac"
    src.write_bytes(raw)
    chunk, recovered = load(raw), reconstruct(load(raw))
    dialects = tmp_path / ".cache" / "dialects"
    primary = "luajit-v2.1" if fr2 else "luajit-fr1"
    shutil.copytree(OUT / primary, dialects / primary)
    monkeypatch.setenv("LUAVIBES_COMPILER_ROOT", str(tmp_path))
    initial = verify(chunk, recovered, jit_history=True)
    assert initial.status == "structural"
    assert all(w["status"] == "unavailable" for w in initial.details["jit_history"]["writers"][1:])
    folder = dialects / profile.variant(fr2)
    missing = folder / "luajit"
    for option in ("--verify-report", "--source-map"):
        assert main(["--verify-jit-history", str(src), option, str(missing / "report.json")]) == 1
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "test.luac").write_bytes(raw)
    assert main(["--verify-jit-history", "--recursive", str(inputs), "-o", str(missing)]) == 1
    assert not missing.exists()
    shutil.copytree(OUT / folder.name, folder)
    binary, receipt = folder / "luajit", folder / "build.json"
    assert verify(chunk, recovered, jit_history=True).status == "exact"
    alias = tmp_path / "alias"
    alias.hardlink_to(binary)
    assert not verify(chunk, recovered, jit_history=True, protected=(alias,)).passed
    for target in (receipt, binary, alias):
        before = target.read_bytes()
        for option in ("-o", "--verify-report"):
            assert main(["--verify-jit-history", str(src), option, str(target)]) == 1
        assert target.read_bytes() == before
    record = json.loads(receipt.read_text())
    receipt.write_text(json.dumps({**record, "version": "LuaJIT 2.0"}))
    assert verify(chunk, recovered, jit_history=True).status == "structural"
    receipt.write_text(json.dumps({**record, "inputs": {profile.name: "bad pin"}}))
    rejected = verify(chunk, recovered, jit_history=True)
    assert rejected.status == "structural"
    assert "incompatible" in {w["status"] for w in rejected.details["jit_history"]["writers"]}
    receipt.write_text(json.dumps({**record, "files": {"luajit": "bad checksum"}}))
    rejected = verify(chunk, recovered, jit_history=True)
    assert rejected.status == "structural"
    assert any("checksum" in w["message"] for w in rejected.details["jit_history"]["writers"])
    assert src.read_bytes() == raw


def test_history_rejects_explicit_compiler(binary: bytes) -> None:
    with pytest.raises(SystemExit):
        main(["--verify-jit-history", "--compiler", "custom", "input"])
    with pytest.raises(ValueError):
        verify(load(binary), "return 1", compiler="custom", jit_history=True)


@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_revision_one_history_preserves_only_compatible_writers(
    mode: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    v1 = next(w for w in HISTORY if w.dump_revision == 1)
    profile = v1.variant(False)
    with pytest.raises(ValueError, match="FR2"):
        v1.variant(True)
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("build optional LuaJIT reference writers with --jit-history")
    _historical_program(v1, False)
    raw = Compiler("luajit", profile, mode).dump("local a,b,c=...;sink({x=a,y=b,z=c})")
    chunk = load(raw)
    assert chunk.version == "LuaJIT 2.0"
    recovered = reconstruct(chunk)
    assert verify(chunk, recovered).status == "structural"
    result = verify(chunk, recovered, jit_history=True)
    assert result.status == "exact"
    check = result.details["jit_history"]
    assert check["selected"] == profile
    assert [(w["profile"], w["status"]) for w in check["writers"]] == [
        ("default", "structural"),
        (profile, "exact"),
    ]
    assert all(not w["executed"] for w in check["writers"])
    assert not verify(chunk, "return 42", jit_history=True).passed
    path = tmp_path / "case.luac"
    path.write_bytes(raw)
    assert main(["--strict", "--verify-jit-history", "--json", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["details"]["jit_history"] == check
    assert path.read_bytes() == raw


def test_path_probe_checks_frame_layout_before_selecting_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    module = importlib.import_module("luavibes.verify")
    profiles = ("luajit-fr1", "luajit-v2.1")
    for profile in profiles:
        if not (OUT / profile / "build.json").is_file():
            pytest.skip("build the LuaJIT frame variants")
        Compiler("luajit", profile, "strip").provenance()
    chunk = Compiler("luajit", profiles[0], "strip").compile("return 42")
    result = reconstruct(chunk)
    wrong, correct = tmp_path / "luajit-2.1", tmp_path / "luajit"
    wrong.symlink_to(OUT / profiles[1] / "luajit")
    correct.symlink_to(OUT / profiles[0] / "luajit")
    monkeypatch.setattr(module, "_compiler_root", lambda: None)
    monkeypatch.setenv("PATH", str(tmp_path))
    found = verify(chunk, result)
    assert found.status == "exact" and found.compiler == str(correct.resolve())
    assert verify(chunk, result, compiler=wrong).status == "incompatible"
    refused = verify(chunk, result, protected=(correct,))
    assert refused.status == "unavailable" and refused.compiler == str(correct.resolve())
    correct.unlink()
    assert verify(chunk, result).status == "incompatible"
