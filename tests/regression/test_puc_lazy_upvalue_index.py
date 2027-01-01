"""Exercise Lua 5.1 indexed stores with short-circuit keys."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from build_dialects import OUT
from runtime_engines import compiler_path, engine_path
from validate import execute

from luavibes import load, reconstruct, verify

PROFILES = ("lua51", "lnum32", "lnum64", "lnum32-float")


def _recover(profile: str, source: str, *, strip: bool = True) -> tuple[bytes, str]:
    try:
        compiler = (
            OUT / profile / "luac" if profile in ("lnum32", "lnum64") else compiler_path(profile)
        )
    except FileNotFoundError:
        pytest.skip(f"optional {profile} compiler")
    if not compiler.is_file():
        pytest.skip(f"optional {profile} compiler")
    command = [str(compiler), *(["-s"] if strip else []), "-o", "-", "-"]
    binary, _ = execute(command, source.encode())
    chunk = load(binary)
    result = reconstruct(chunk)
    report = verify(chunk, result)
    assert report.status == "exact", report
    return binary, result.source


def _execute_both(tmp_path: Path, profile: str, binary: bytes, source: str, harness: str) -> None:
    try:
        engine = engine_path(profile)
    except FileNotFoundError:
        pytest.skip(f"optional {profile} interpreter")
    original = tmp_path / "original.luac"
    recovered = tmp_path / "recovered.lua"
    driver = tmp_path / "exercise.lua"
    original.write_bytes(binary)
    recovered.write_text(source, encoding="utf-8")
    driver.write_text(harness + '\nprint("passed")\n', encoding="utf-8")
    for path in (original, recovered):
        assert execute([str(engine), str(driver), str(path)]) == (b"passed\n", b"")


@pytest.mark.parametrize("profile", PROFILES)
def test_lazy_index_store_releases_slots(profile: str, tmp_path: Path) -> None:
    binary, recovered = _recover(
        profile,
        """local size, target, count = ...
return function(item)
    local n = (item.num < size + 1 and item.num) or item.num % size
    target[n == 0 and size or n] = item
    count = count - 1
end, function() return count end
""",
    )
    assert "[(((" in recovered
    _execute_both(
        tmp_path,
        profile,
        binary,
        recovered,
        """local target = {}
local store, count = assert(loadfile(arg[1]))(5, target, 10)
for _, case in ipairs({{0, 5}, {2, 2}, {10, 5}, {13, 3}}) do
    local item = {num = case[1]}
    store(item)
    assert(target[case[2]] == item)
end
assert(count() == 6)
""",
    )


@pytest.mark.parametrize("profile", PROFILES)
def test_lazy_index_store_reads_table_before_key_and_value_afterward(
    profile: str, tmp_path: Path
) -> None:
    binary, recovered = _recover(
        profile,
        """local target = ...
return function(item, flag, yes, no)
    local function update(value) item = value end
    target[flag and yes(update) or no(update)] = item
    return type(item)
end, function(new) target = new end
""",
    )
    assert "[((arg2 and " in recovered
    _execute_both(
        tmp_path,
        profile,
        binary,
        recovered,
        """local make = assert(loadfile(arg[1]))
local function check(flag, left, key, trace)
    local old, new = {}, {}
    local store, swap = make(old)
    local calls = ""
    local function yes(update)
        calls = calls .. "Y"
        swap(new)
        update("yes")
        return left, "ignored"
    end
    local function no(update)
        calls = calls .. "N"
        swap(new)
        update("no")
        return "fallback", "ignored"
    end
    assert(store({}, flag, yes, no) == "string")
    assert(calls == trace and old[key] == (trace == "Y" and "yes" or "no"))
    assert(next(new) == nil and old.ignored == nil)
end
check(true, 0, 0, "Y")
check(true, false, "fallback", "YN")
check(false, true, "fallback", "N")
""",
    )


@pytest.mark.parametrize(
    ("source", "check", "debug"),
    (
        pytest.param(
            """local target, replacement = ...
return function(item, flag, yes, no)
    local saved = target
    local key = flag and yes() or no()
    saved[key] = item
    saved = replacement
    return type(item), saved
end
""",
            """local replacement = {}
local store = make(target, replacement)
local kind, saved = store(item, true, yes, no)
assert(kind == "table" and saved == replacement and target.key == item)
""",
            False,
            id="overwritten-alias",
        ),
        pytest.param(
            """local target = ...
return function(item, flag, yes, no)
    local stable = target
    do
        local saved = stable
        local key = flag and yes() or no()
        saved[key] = item
    end
    return type(item), stable
end
""",
            """local store = make(target)
local kind, stable = store(item, true, yes, no)
assert(kind == "table" and stable == target and target.key == item)
""",
            True,
            id="scoped-copy",
        ),
        pytest.param(
            """local target = ...
return function(item, flag, yes, no)
    local key = flag and yes() or no()
    target[key] = item
    return type(item)
end, function(new) target = new end
""",
            """local replacement = {}
local store, swap = make(target)
assert(store(item, true, function() swap(replacement) return "key" end, no) == "table")
assert(next(target) == nil and replacement.key == item)
""",
            False,
            id="key-before-table",
        ),
        pytest.param(
            """local target = ...
return function(item, flag, yes, no, values)
    target[flag and yes() or no()], item.name = values()
    return type(item)
end
""",
            """local store = make(target)
assert(store(item, true, yes, no, function() return "one", "two" end) == "table")
assert(target.key == "one" and item.name == "two")
""",
            False,
            id="parallel-results",
        ),
    ),
)
def test_lazy_index_store_preserves_separate_bindings(
    source: str, check: str, debug: bool, tmp_path: Path
) -> None:
    binary, recovered = _recover("lua51", source, strip=not debug)
    assert re.search(r"\b\w+\[\w+\](?:,|\s*=)", recovered)
    _execute_both(
        tmp_path,
        "lua51",
        binary,
        recovered,
        """local make = assert(loadfile(arg[1]))
local target, item = {}, {}
local function yes() return "key" end
local function no() error("unexpected fallback") end
"""
        + check,
    )
