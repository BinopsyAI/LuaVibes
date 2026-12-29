"""Native smoke and behavioral regression suite. Full target grid is in tools/validate.py."""

from __future__ import annotations

import pytest
from targets import ARTIFACTS, RELEASES
from validate import check_opcodes, execute, signature, trusted
from validation_worker import process

from luavibes import decompile, load

CASES = trusted()


@pytest.mark.parametrize("version", RELEASES)
def test_opcodes_match_pinned_sources(version: str) -> None:
    assert check_opcodes(version)


@pytest.mark.parametrize(
    "version,name",
    [(v, name) for v in RELEASES for name, (minimum, _) in CASES.items() if minimum <= v],
)
def test_roundtrip(version: str, name: str, tmp_path) -> None:
    base = ARTIFACTS / "x86_64" / version
    if not (base / "luac").exists():
        pytest.fail("Build pinned compilers with python tools/build_lua.py --arch x86_64")
    original = CASES[name][1]
    compiler = str(base / "luac")
    lua = [str(base / "lua"), "-"]
    expected = execute(lua, original)
    for stripped in (False, True):
        cmd = [compiler, *(["-s"] if stripped else []), "-o", "-", "-"]
        bytecode = execute(cmd, original)[0]
        oracle = execute([compiler, "-p", "-l", "-l", "-"], bytecode)[0]
        file = tmp_path / "test.luac"
        file.write_bytes(bytecode)
        _, text = process(file, version, signature(oracle), stripped, "little", 64)
        recovered = execute([compiler, "-o", "-", "-"], text.encode())[0]
        assert execute(lua, recovered) == expected, f"{version} {name} strip={stripped}\n{text}"


@pytest.mark.parametrize("version", RELEASES)
def test_generated_syntax(version: str) -> None:
    def recover(key: str) -> str:
        raw = execute(
            [str(ARTIFACTS / "x86_64" / version / "luac"), "-o", "-", "-"], CASES[key][1]
        )[0]
        return decompile(load(raw))

    program = recover("control_flow")
    for keyword in ["function classify", "for i =", "while ", "repeat", "until", "elseif"]:
        assert keyword in program
    assert " in " in recover("scope")
    assert "..." in recover("multivalues")
    assert ":run(" in recover("side_effects")
    if version >= "5.4":
        assert "<close>" in recover("close_54")
    if version == "5.5":
        assert "...rest" in recover("vararg_55")


@pytest.mark.parametrize("version", ["5.2", "5.3", "5.4", "5.5"])
def test_extended_opcodes(version: str, tmp_path) -> None:
    from extended import extended_constant

    from luavibes import disassemble

    base = ARTIFACTS / "x86_64" / version
    compiler = str(base / "luac")
    data = CASES["extended_constants"][1]
    binary = extended_constant(execute([compiler, "-o", "-", "-"], data)[0])
    text = disassemble(load(binary))
    assert all(k in text for k in ("LOADKX", "EXTRAARG", 'K1="extended"'))
    path = tmp_path / "extended.luac"
    path.write_bytes(binary)
    listing = execute([compiler, "-l", "-l", "-p", "-"], binary)[0]
    _, source = process(path, version, signature(listing), False, "little", 64)
    cmd = [str(base / "lua"), "-"]
    assert execute(cmd, source.encode()) == execute(cmd, data)


@pytest.mark.parametrize("version", ["5.3", "5.4", "5.5"])
def test_large_line_deltas(version: str) -> None:
    data = b"local x = 0\n" + b"x=x+1\n" * 150 + b"\n" * 600 + b"print(x)"
    base = ARTIFACTS / "x86_64" / version
    compiler = str(base / "luac")
    binary = execute([compiler, "-o", "-", "-"], data)[0]
    p = load(b"12345" + binary, 5).main
    assert len(p.lines) > 150
    assert p.lines[-1] == 752
    assert p.lines == sorted(p.lines)


@pytest.mark.parametrize("version", RELEASES)
def test_large_slot_capture_and_unreachable_source(version: str) -> None:
    compiler = str(ARTIFACTS / "x86_64" / version / "luac")
    for name, text in (("after_return", "preserve this closure"), ("high_capture", "retained")):
        for strip in (False, True):
            cmd = [compiler, *(["-s"] if strip else []), "-o", "-", "-"]
            ch = load(execute(cmd, CASES[name][1])[0])
            source = decompile(ch)
            assert text in source
            if name == "after_return":
                assert "Unreachable code after return" in source
            regenerated = load(execute(cmd, source.encode())[0])
            assert len(list(ch.main.walk())) == len(list(regenerated.main.walk()))


def test_52_adjacent_label_regression() -> None:
    from stress import check

    assert check((596, "loop", "5.2")) == 2


@pytest.mark.parametrize("version", RELEASES)
@pytest.mark.parametrize("seed", [727, 826, 935])
def test_shared_loop_arm_keeps_incoming_edges(version: str, seed: int) -> None:
    from stress import check

    assert check((seed, "loop", version)) == 2
