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


@pytest.mark.parametrize("version", ("5.2", "5.3", "5.4", "5.5"))
@pytest.mark.parametrize("strip", [False, True])
def test_wide_export_owns_its_capture_cells(version: str, strip: bool) -> None:
    d = ARTIFACTS / "x86_64" / version
    up = [f"u{i}" for i in range(181)]
    total = "+".join(f"({u} or 0)" for u in up)
    src = f"""
local {",".join(up)}
return function()
  local function add(value) u0 = (u0 or 0) + value end
  local function read() return {total}, u0, u1, u180 end
  return add, read
end
"""
    raw = execute([str(d / "luac"), *(["-s"] if strip else []), "-o", "-", "-"], src.encode())[0]
    c = load(raw)
    r = reconstruct(c, function="0_0")
    assert len(r.captures) == 1 and r.capture_table
    assert r.source_map and r.source_map["capture_table"]
    check = verify(c, r, compiler=d / "luac")
    assert check.passed and check.details["selected_function"] == "main.0"
    lines = r.source.splitlines()
    rows = r.source_map["lines"]
    assert len(lines) == len(rows)
    copy_row = next(row for line, row in zip(lines, rows, strict=True) if "for " in line)
    assert copy_row["kind"] == "wrapper" and copy_row["pc"] is None
    text = f"""
local make=(function()
{r.source}
end)()
local values={{}}
for i=3,181 do values[i]=1 end
local add_a,read_a=make(values)()
local add_b,read_b=make(values)()
add_a(10)
add_b(3)
add_a(4)
print(read_a())
print(read_b())
print(values[1],values[2],values[181])
"""
    assert execute([str(d / "lua"), "-"], text.encode()) == (
        b"193\t14\tnil\t1\n182\t3\tnil\t1\nnil\tnil\t1\n",
        b"",
    )
