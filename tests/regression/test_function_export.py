"""Exercise closure factories using only the short sources below."""

from __future__ import annotations

import pytest
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import load, reconstruct, verify


@pytest.mark.parametrize("version", RELEASES)
@pytest.mark.parametrize("strip", [False, True])
def test_exported_closure_keeps_semantics(version: str, strip: bool) -> None:
    d = ARTIFACTS / "x86_64" / version
    s = b"local step=7;return function(v) step=step+v;return step end"
    raw = execute([str(d / "luac"), *(["-s"] if strip else []), "-o", "-", "-"], s)[0]
    c = load(raw)
    result = reconstruct(c, function="main.0", annotate=True)
    assert len(result.captures) == 1
    check = verify(c, result, compiler=d / "luac")
    assert check.passed and check.details["selected_function"] == "main.0"
    source = f"local make=(function()\n{result.source}\nend)();local f=make(7); print(f(2),f(3))"
    assert execute([str(d / "lua"), "-"], source.encode()) == (b"9\t12\n", b"")


@pytest.mark.parametrize("version", ("5.2", "5.3", "5.4", "5.5"))
def test_export_very_wide_environment(version: str) -> None:
    d = ARTIFACTS / "x86_64" / version
    up = [f"u{i}" for i in range(181)]
    src = f"local {','.join(up)};return function() return {'+'.join(up)} end"
    c = load(execute([str(d / "luac"), "-s", "-o", "-", "-"], src.encode())[0])
    r = reconstruct(c, function="0_0")
    assert len(r.captures) == 1 and r.capture_table
    text = f"local make=(function()\n{r.source}\nend)();local t={{}};for i=1,181 do t[i]=1 end;print(make(t)())"
    assert execute([str(d / "lua"), "-"], text.encode()) == (b"181\n", b"")
