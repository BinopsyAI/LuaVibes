"""Independent checks for LNUM and LuaJIT literal handling and closure factories."""

from __future__ import annotations

from pathlib import Path

import pytest
from build_dialects import NATIVE_JIT, OUT
from targets import ARTIFACTS, RELEASES
from validate import execute

from luadec import load, reconstruct, verify


def compiler(path: Path, stripped: bool) -> list[str]:
    if path.name == "luajit":
        driver = (
            'local f=assert(loadstring(io.read("*a"),"=case")); io.write(string.dump(f,'
            + str(stripped).lower()
            + "))"
        )
        return [str(path), "-joff", "-e", driver]
    return [str(path), *(["-s"] if stripped else []), "-o", "-", "-"]


def roundtrip(path: Path, src: bytes, strip: bool) -> None:
    if not path.is_file():
        pytest.skip("Optional dialect compiler is unavailable")
    command = compiler(path, strip)
    original = execute(command, src)[0]
    chunk = load(original)
    recovered = reconstruct(chunk)
    report = verify(chunk, recovered, compiler=path)
    assert report.passed, report
    built = execute(command, recovered.source.encode())[0]
    engine = (
        [str(path), "-joff", "-"] if path.name == "luajit" else [str(path.with_name("lua")), "-"]
    )
    assert execute(engine, built) == execute(engine, original)


@pytest.mark.parametrize("version", RELEASES)
def test_returned_closure_keeps_fixed_width(version: str) -> None:
    source = b"""
    local function make(t)
      do local x=t; if x then return function() return x end end end
    end
    print(make("x")())
    """
    roundtrip(ARTIFACTS / "x86_64" / version / "luac", source, True)


@pytest.mark.parametrize("kind", ("lnum32", "lnum64"))
@pytest.mark.parametrize("stripped", [True, False])
def test_generated_index_respects_numeric_pool(kind: str, stripped: bool) -> None:
    source = b"""
    local f
    do local x=7; f=function() return x end end
    local n=1.0
    print(f(), ((n*2)^60+1)==((n*2)^60))
    """
    roundtrip(OUT / kind / "luac", source, stripped)


@pytest.mark.parametrize("kind", NATIVE_JIT)
@pytest.mark.parametrize("strip", [False, True])
@pytest.mark.parametrize(
    "program",
    [
        b'local t={v="old",z=42};t.v=select(1,...);print(t.v,t.z)',
        b"local function f(x) local b;if x then b=true else b=false end;return b end;print(f(2),f(nil))",
        b'local t={one="x",two="y",abc=nil,other=nil}; print(t.one,t.two)',
        (
            "local t={" + ",".join(f'[{i}.0]="{i}"' for i in range(1, 46)) + "} print(t[2],t[45])"
        ).encode(),
    ],
    ids=["template-overwrite", "boolean-pair", "nil-keys", "array-keys"],
)
def test_jit_template_values_and_truth(kind: str, strip: bool, program: bytes) -> None:
    roundtrip(OUT / kind / "luajit", program, strip)
