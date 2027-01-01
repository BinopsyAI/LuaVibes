"""Recovery of LuaJIT byte-indexed stores with lazy values."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, load, reconstruct

STORES = """
result[3] = old
result[4] = pick(name)
result[5] = settings.left or ''
result[6] = settings.right or ''
result[7] = suffix or ''
return result
"""

TEMPLATE = """
local t = {x, tonumber(get(x, 'a')) or 0, y, 5, z, get(x, 'b') or ''}
return t
"""

EXPOSED = """
local t = {x, tonumber(get(x, 'a')) or 0, y, 5}
expose(t)
t[5] = z
t[6] = get(x, 'b') or ''
return t
"""

SAVED = """
local receiver = result
local value = settings.left or ''
receiver[5] = value
observe(receiver, value)
return result
"""


@pytest.fixture(params=["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
def compiler(request: pytest.FixtureRequest) -> Compiler:
    kind = request.param
    if not (OUT / kind / "luajit").exists():
        pytest.skip(f"optional native compiler {kind}")
    cc = Compiler("luajit", kind, "strip")
    cc.provenance()
    return cc


@pytest.mark.parametrize(("source", "stores"), [(STORES, 5), (TEMPLATE, 5)])
def test_lazy_byte_stores_roundtrip(compiler: Compiler, source: str, stores: int) -> None:
    original = compiler.compile(source)
    ops = listing(original)["functions"][0]["instructions"]
    assert sum(op["name"] == "TSETB" for op in ops) == stores
    recovered = reconstruct(original, strict=True)
    assert recovered.generated_functions == 0
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    assert recovered.source_map
    assignments = [row for row in recovered.source_map["lines"] if row["kind"] == "assign"]
    for op in ops:
        if op["name"] == "TSETB":
            assert any(row["start_pc"] <= op["pc"] <= row["end_pc"] for row in assignments)
    if source == TEMPLATE:
        assert len(recovered.source.splitlines()) == 2
        assert 'get(x, "a")) or 0, y, 5, [5] = z, [6] = (get(x, "b") or "")' in recovered.source
    else:
        assert 'result[5] = settings.left or ""' in recovered.source
        assert 'result[6] = settings.right or ""' in recovered.source


def trace(compiler: Compiler, source: str, setup: str, inspect: str) -> bytes:
    native = compiler.dump(source)
    recovered = reconstruct(load(native), strict=True)
    rebuilt = compiler.dump(recovered.source)
    driver = (
        "local fn = assert(loadstring(io.read('*a')))\n"
        + setup
        + "\nsetfenv(fn, env)\nlocal result = fn()\n"
        + inspect
    )
    cmd = [*runtime(compiler)[:-1], "-e", driver]
    expected = execute(cmd, native)
    assert execute(cmd, rebuilt) == expected
    return expected[0]


RECEIVER_SETUP = """
local env = {old = 12, name = 'N', suffix = false}
local function tracked(label)
  return setmetatable({}, {__newindex = function(t, key, value)
    print(label, key, value)
    rawset(t, key, value)
  end})
end
local a, b = tracked('a'), tracked('b')
env.result = a
env.pick = function(name)
  print('pick', name)
  env.result = b
  return 13
end
env.settings = setmetatable({}, {__index = function(_, key)
  print('lookup', key)
  env.result = key == 'left' and a or b
  return key == 'right' and 15
end})
env.observe = function(t, value)
  print('saved', t == a, value)
end
"""


def test_receiver_is_read_before_lazy_rhs(compiler: Compiler) -> None:
    output = trace(compiler, STORES, RECEIVER_SETUP, "print(result == b)")
    assert output == (
        b"a\t3\t12\npick\tN\na\t4\t13\nlookup\tleft\nb\t5\t\n"
        b"lookup\tright\na\t6\t15\nb\t7\t\ntrue\n"
    )


def test_live_temporary_is_retained(compiler: Compiler) -> None:
    original = compiler.compile(SAVED)
    recovered = reconstruct(original, strict=True)
    assert recovered.source.count("settings.left") == 1
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    output = trace(compiler, SAVED, RECEIVER_SETUP, "print(result == a)")
    assert output == b"lookup\tleft\na\t5\t\nsaved\ttrue\t\ntrue\n"


TEMPLATE_SETUP = """
local env = {x = 11, y = 12, z = 13, tonumber = tonumber}
env.get = function(x, key)
  print('get', x, key)
  if key == 'a' then
    env.x, env.y, env.z = 21, 22, 23
    return 'invalid'
  end
  return false
end
env.expose = function(t)
  print('expose', t[1], t[2], t[3], t[4], t[5])
  setmetatable(t, {__newindex = function(target, key, value)
    print('write', key, value)
    rawset(target, key, value)
  end})
end
"""


def test_template_keeps_lazy_field_evaluation_order(compiler: Compiler) -> None:
    output = trace(compiler, TEMPLATE, TEMPLATE_SETUP, "print(unpack(result, 1, 6))")
    assert output == b"get\t11\ta\nget\t21\tb\n11\t0\t22\t5\t23\t\n"


def test_template_escapes_before_later_byte_stores(compiler: Compiler) -> None:
    output = trace(compiler, EXPOSED, TEMPLATE_SETUP, "print(unpack(result, 1, 6))")
    assert output == (
        b"get\t11\ta\nexpose\t11\t0\t22\t5\tnil\nwrite\t5\t23\n"
        b"get\t21\tb\nwrite\t6\t\n11\t0\t22\t5\t23\t\n"
    )
