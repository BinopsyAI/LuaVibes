"""Labels must preserve code and avoid choosing one of several incompatible uses."""

from __future__ import annotations

import pytest
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import decompile, difference, load, reconstruct


def compile_only(version: str, source: bytes, strip: bool = True):
    command = [
        str(ARTIFACTS / "x86_64" / version / "luac"),
        *(["-s"] if strip else []),
        "-o",
        "-",
        "-",
    ]
    return load(execute(command, source)[0])


@pytest.mark.parametrize("version", RELEASES)
def test_module_and_field_hints(version: str) -> None:
    source = b"""local p=require("ui.settings")
local c=p.color
local s=p.size
print(c,s)
return c,s,p"""
    binary = compile_only(version, source)
    ordinary = reconstruct(binary)
    labels = reconstruct(binary, infer_names=True)
    assert not ordinary.inferred_names and "local settings" not in ordinary.source
    assert {h.name for h in labels.inferred_names} == {"settings", "size", "color"}
    assert labels.source_map and {h["reason"] for h in labels.source_map["inferred_names"]} == {
        "module import",
        "reused field",
    }
    assert all(
        h.function == "main" and h.pc <= len(binary.main.code) for h in labels.inferred_names
    )
    assert difference(
        compile_only(version, ordinary.source.encode()),
        compile_only(version, labels.source.encode()),
    )["decoded_equal"]
    original = compile_only(version, source, False)
    assert decompile(original) == decompile(original, infer_names=True)
    assert not reconstruct(original, infer_names=True).inferred_names


@pytest.mark.parametrize("version", RELEASES)
def test_shadowing_keywords_and_assignment_order(version: str) -> None:
    example = b"""local a = require("module.zebra")
local b = require("module.apple")
local c = require("module.apple")
local d = require("a.end")
local e = require("unsafe path")
local function f() return a,b,c,d,e end
print(a,b,c,d,e)
return f"""
    c = compile_only(version, example)
    r = reconstruct(c, infer_names=True)
    names = [h.name for h in r.inferred_names]
    assert len(set(names)) == len(names) and {"zebra", "apple", "apple_2", "end_value"} <= set(
        names
    )
    assert "local unsafe" not in r.source
    assert difference(
        compile_only(version, decompile(c).encode()), compile_only(version, r.source.encode())
    )["decoded_equal"]


@pytest.mark.parametrize("version", RELEASES)
def test_ambiguous_reused_slot_stays_unnamed(version: str) -> None:
    src = b"""do local x=require("first"); print(x,x) end
do local y=require("second"); print(y,y) end"""
    c = compile_only(version, src)
    assert not reconstruct(c, infer_names=True).inferred_names
