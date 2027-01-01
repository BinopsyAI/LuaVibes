"""Compiler evidence for reverse stores to literal fields of one receiver."""

from __future__ import annotations

import pytest
from runtime_engines import compiler_path, engine_path
from validate import execute

from luavibes import Chunk, compare_chunks, decompile, load

PROFILES = ("lua51", "lua52", "lua53", "lua54", "lua55", "lnum32-float")


def _compile(profile: str, source: str, stripped: bool = True) -> Chunk:
    compiler = compiler_path(profile)
    flags = ["-s"] if stripped else []
    data, _ = execute([str(compiler), *flags, "-o", "-", "-"], source.encode())
    return load(data)


def _run(profile: str, source: str, harness: str) -> None:
    program = f"local f = (function()\n{source}\nend)()\n{harness}"
    assert execute([str(engine_path(profile)), "-"], program.encode()) == (b"", b"")


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("stripped", (False, True), ids=("debug", "stripped"))
@pytest.mark.parametrize(
    "body, fields",
    [
        ("t.left, t.right = 1, 1; return t", ("left", "right")),
        ("t.left, t.mid, t.right = {}, 1, 0", ("left", "mid", "right")),
        ("t.left, t.mid, t.right = {kind=1}, {}, false; return t", ("left", "mid", "right")),
    ],
)
def test_literal_field_stores_recompile_exactly(
    profile: str, stripped: bool, body: str, fields: tuple[str, ...]
) -> None:
    original = _compile(profile, f"return function(t) {body} end", stripped)
    source = decompile(original, strict=True)
    table = "arg1" if stripped else "t"
    lhs = ", ".join(f"{table}.{field}" for field in fields)
    assert f"{lhs} =" in source
    assert compare_chunks(original, _compile(profile, source, stripped)).status == "exact"


@pytest.mark.parametrize("profile", PROFILES)
def test_literal_field_stores_preserve_setter_order(profile: str) -> None:
    original = "return function(t) t.left, t.mid, t.right = {value=2}, 1, 0 end"
    recovered = decompile(_compile(profile, original), strict=True)
    harness = """
        local history = {}
        local target = setmetatable({}, {__newindex = function(t, k, v)
            history[#history + 1] = k
            rawset(t, k, v)
        end})
        f(target)
        assert(table.concat(history, ",") == "right,mid,left")
        assert(target.left.value == 2 and target.mid == 1 and target.right == 0)
    """
    for source in (original, recovered):
        _run(profile, source, harness)


@pytest.mark.parametrize("profile", PROFILES)
def test_captured_receiver_can_change_between_field_stores(profile: str) -> None:
    original = """
        return function(t, replacement, remember)
            remember(function() t = replacement end)
            t.left, t.right = 1, 1
            return t
        end
    """
    recovered = decompile(_compile(profile, original), strict=True)
    assert "arg1.left, arg1.right" not in recovered
    harness = """
        local rebind
        local history = {}
        local replacement = setmetatable({}, {__newindex = function(t, k, v)
            history[#history + 1] = "replacement:" .. k
            rawset(t, k, v)
        end})
        local target = setmetatable({}, {__newindex = function(t, k, v)
            history[#history + 1] = "target:" .. k
            rawset(t, k, v)
            rebind()
        end})
        assert(f(target, replacement, function(fn) rebind = fn end) == replacement)
        assert(table.concat(history, ",") == "target:right,replacement:left")
        assert(target.right == 1 and replacement.left == 1)
    """
    for source in (original, recovered):
        _run(profile, source, harness)


@pytest.mark.parametrize("profile", PROFILES)
def test_sequential_field_stores_keep_their_constant_order(profile: str) -> None:
    original = _compile(
        profile, "return function(t) local x = {}; t.right = 1; t.left = x; return t end"
    )
    source = decompile(original, strict=True)
    assert source.index("arg1.right =") < source.index("arg1.left =")
    assert compare_chunks(original, _compile(profile, source)).status == "exact"
