"""Recover a private computed record before later LuaJIT method arguments."""

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, load, reconstruct

BASIC = """
return function(value, key, flag)
  store = lib.make()
  store:update("v", {[key] = flag and 1 or 0}, {name = value})
  log.tick(true)
end
"""

WITH_CALLBACKS = """
return function(value, key, flag, side, fallback)
  local function rebind(next_value) CAPTURED = next_value end
  store = lib.make()
  store:update("v", {[key] = flag(rebind) and 1 or fallback()}, {name = side(value)})
  log.tick(true)
end
"""

CHECK_ORDER = """
for _, enabled in ipairs({true, false}) do
  local events = {}
  local function note(event) events[#events + 1] = event end
  local rebind
  local original
  original = setmetatable({}, {__index = function(_, key)
    assert(key == "update")
    note("lookup")
    return function(self, ...)
      local tag, record, other = ...
      assert(self == original and select("#", ...) == 3 and tag == "v")
      assert(next(record) == EXPECTED_KEY)
      assert(record[EXPECTED_KEY] == (enabled and 1 or 0))
      assert(other.name == EXPECTED_VALUE)
      note("update")
    end
  end})
  lib = {make = function() note("make"); return original end}
  log = {tick = function(ok) assert(ok == true); note("tick") end}
  local function flag(set)
    note("flag")
    rebind = set
    rebind("changed")
    store = {}
    original.update = function() error("the method was looked up twice") end
    return enabled
  end
  local function side(value)
    note("side")
    rebind("later")
    return value, "extra"
  end
  local function fallback() note("fallback"); return 0, "extra" end
  run("first", "entry", flag, side, fallback)
  local expected = enabled and "make,lookup,flag,side,update,tick"
    or "make,lookup,flag,fallback,side,update,tick"
  assert(table.concat(events, ",") == expected)
end
"""


@pytest.fixture(params=(*NATIVE_JIT, "luajit-2.0-2024-01-fr1"))
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    writer = Compiler("luajit", request.param, mode)
    try:
        writer.provenance()
    except OSError:
        pytest.skip("local LuaJIT compiler unavailable")
    return writer


def recover(compiler: Compiler, source: str, *, exact: bool = True) -> tuple[bytes, str]:
    raw = compiler.dump(source)
    original = load(raw)
    rebuilt = reconstruct(original, strict=True).source
    if exact:
        assert compare_chunks(original, compiler.compile(rebuilt)).status == "exact"
        if compiler.mode == "strip":
            assert compiler.dump(rebuilt) == raw
    return raw, rebuilt


@pytest.mark.parametrize("mode", ("strip", "debug"))
def test_computed_record_between_method_arguments(compiler: Compiler) -> None:
    _, rebuilt = recover(compiler, BASIC)
    assert 'store:update("v", {[' in rebuilt


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize(
    ("captured", "expected_key", "expected_value"),
    [("value", "entry", "changed"), ("key", "changed", "first")],
)
def test_computed_record_preserves_callback_order(
    compiler: Compiler, captured: str, expected_key: str, expected_value: str
) -> None:
    source = WITH_CALLBACKS.replace("CAPTURED", captured)
    raw, rebuilt = recover(compiler, source, exact=captured == "value")
    if captured == "value":
        assert 'store:update("v", {[' in rebuilt
    else:
        assert "{[" not in rebuilt
    checks = CHECK_ORDER.replace("EXPECTED_KEY", f'"{expected_key}"').replace(
        "EXPECTED_VALUE", f'"{expected_value}"'
    )
    binary = "".join(f"\\{byte:03d}" for byte in raw)
    for run in (f'assert(loadstring("{binary}"))()', f"(function() {rebuilt} end)()"):
        assert execute(runtime(compiler), f"local run = {run}\n{checks}".encode()) == (b"", b"")


@pytest.mark.parametrize("mode", ("strip", "debug"))
def test_saved_table_write_stays_separate(compiler: Compiler) -> None:
    source = BASIC.replace(
        'store:update("v", {[key] = flag and 1 or 0}, {name = value})',
        """local record = {}
  record[key] = flag and 1 or 0
  store:update("v", record, {name = value})""",
    )
    _, rebuilt = recover(compiler, source)
    assert "{[" not in rebuilt
