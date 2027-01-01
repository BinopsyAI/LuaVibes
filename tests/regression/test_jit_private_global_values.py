import luavibes  # isort: split

import pytest
from pattern_compilers import Compiler, build_dialects, execute

TABLE = """
for k, row in pairs(rows) do
  key = lib.fetch("x", row.name)
  vals = {f(key), f(row.a or ""), f(row.b)}
  lib.publish(other.pack(vals, ","))
end
"""

CLOSED = TABLE.replace("f(row.b)}", "(f(row.b))}")

PREDICATE = """
ok = false
value = get()
if value then
  ok = transform(value) == wanted
  if not ok then fail() end
end
return ok
"""


@pytest.fixture(params=["debug", "strip"])
def compiler(request):
    writer = Compiler("luajit", "luajit-v2.0", request.param)
    writer.provenance()
    return writer


def round_trip(compiler, source):
    original = compiler.compile(source)
    result = luavibes.decompile(original)
    rebuilt = compiler.compile(result)
    verification = luavibes.compare_chunks(original, rebuilt)
    assert verification.status == "exact", verification
    if compiler.mode == "strip":
        assert compiler.dump(source) == compiler.dump(result)
    return result


@pytest.mark.parametrize("source", [TABLE, CLOSED], ids=["open", "closed"])
def test_table_store(compiler, source):
    result = round_trip(compiler, source)
    row = "row" if compiler.mode == "debug" else "r4"
    tail = f"f({row}.b)"
    if source == CLOSED:
        tail = f"({tail})"
    assert f'  vals = {{f(key), f({row}.a or ""), {tail}}}' in result
    assert 'lib.publish(other.pack(vals, ","))' in result


def test_materialized_boolean_store(compiler):
    result = round_trip(compiler, PREDICATE)
    assert "  ok = transform(value) == wanted\n  if not ok then" in result


@pytest.mark.parametrize(
    ("source", "global_name"),
    [
        (
            TABLE.replace("vals = {", "local saved = {").replace(
                '  lib.publish(other.pack(vals, ","))',
                '  vals = saved\n  lib.publish(other.pack(saved, ","))',
            ),
            "vals",
        ),
        (
            PREDICATE.replace("ok = transform", "local saved = transform").replace(
                "  if not ok",
                "  ok = saved\n  if not saved",
            ),
            "ok",
        ),
    ],
    ids=["table", "comparison"],
)
def test_saved_local(compiler, source, global_name):
    result = round_trip(compiler, source)
    name = ("r5" if global_name == "vals" else "r0") if compiler.mode == "strip" else "saved"
    assert f"local {name} =" in result
    assert f"{global_name} = {name}" in result


def test_debug_local_survives_slot_reuse():
    compiler = Compiler("luajit", "luajit-v2.0", "debug")
    compiler.provenance()
    saved = PREDICATE.replace(
        "  ok = transform(value) == wanted",
        "  do local saved = transform(value) == wanted; ok = saved end",
    )
    result = round_trip(compiler, saved)
    assert "local saved = transform(value) == wanted" in result
    assert "ok = saved" in result


def test_captured_local(compiler):
    source = """
local saved
local function read() return saved end
value = get()
if value then
  saved = transform(value) == wanted
  ok = saved
  if not ok then fail() end
end
return ok, read
"""
    result = round_trip(compiler, source)
    name = "saved" if compiler.mode == "debug" else "r0"
    assert f"ok = {name}" in result
    assert f"return {name}" in result


def test_external_entry_at_next_global_lookup(compiler):
    source = """
if enabled then
  vals = {f(first), f(row.a or ""), f(last)}
end
lib.publish(vals)
"""
    result = round_trip(compiler, source)
    assert "local r0 = {" in result
    assert "vals = r0" in result


def test_constructor_followed_by_global_closure(compiler):
    source = """
vals = {f(first), f(row.a or ""), f(last)}
function publish() return vals end
"""
    result = round_trip(compiler, source)
    assert 'vals = {f(first), f(row.a or ""), f(last)}' in result
    assert "function publish()" in result


TABLE_RUNTIME = """
local base = {
  pairs = pairs,
  rows = {
    {name = "A", a = false, b = "endA"},
    {name = "B", a = "given", b = "endB"},
  },
}
base.lib = {
  fetch = function(marker, name)
    event("fetch", marker, name)
    return name
  end,
  publish = function(packed) event("publish", packed) end,
}
base.other = {pack = function(t, sep) return table.concat(t, sep) end}
base.f = function(arg)
  event("f", arg, saved.vals and saved.vals[1] or "unpublished")
  return "[" .. arg .. "]", "extra"
end
local env = setmetatable(base, {
  __index = function(_, key)
    if key == "vals" then event("read", key) end
    return saved[key]
  end,
  __newindex = function(_, key, value)
    event("write", key)
    saved[key] = value
  end,
})
setfenv(chunk, env)()
"""

BOOLEAN_RUNTIME = """
local base = {
  get = function() event("get", input); return input end,
  transform = function(value) event("transform", value); return value end,
  fail = function() event("fail") end,
  wanted = "hit",
}
local env = setmetatable(base, {
  __index = function(_, key)
    if key == "ok" then event("read", saved.ok) end
    return saved[key]
  end,
  __newindex = function(_, key, value)
    event("write", key, value)
    if key == "ok" and saved.value then value = not value end
    saved[key] = value
  end,
})
event("return", setfenv(chunk, env)())
"""


def observe(compiler, source, driver, input_value=None):
    command = build_dialects.OUT / compiler.release / "luajit"
    if input_value is None:
        input_expr = "nil"
    else:
        input_expr = f'"{input_value}"'
    program = f"""
local input = {input_expr}
local saved = {{}}
local function event(...)
  local fields = {{}}
  for i = 1, select("#", ...) do
    fields[i] = tostring(select(i, ...))
  end
  print(table.concat(fields, "|"))
end
local chunk = assert(loadstring([==[
{source}
]==]))
{driver}
"""
    output, errors = execute([str(command), "-joff", "-"], program.encode())
    assert not errors
    return output.decode().splitlines()


@pytest.mark.parametrize("source", [TABLE, CLOSED], ids=["open", "closed"])
def test_table_store_order_and_results(compiler, source):
    result = round_trip(compiler, source)
    expected = [
        "fetch|x|A",
        "write|key",
        "f|A|unpublished",
        "f||unpublished",
        "f|endA|unpublished",
        "write|vals",
        "read|vals",
        "publish|[A],[],[endA]",
        "fetch|x|B",
        "write|key",
        "f|B|[A]",
        "f|given|[A]",
        "f|endB|[A]",
        "write|vals",
        "read|vals",
        "publish|[B],[given],[endB]",
    ]
    if source == TABLE:
        expected[7] += ",extra"
        expected[15] += ",extra"
    assert observe(compiler, source, TABLE_RUNTIME) == expected
    assert observe(compiler, result, TABLE_RUNTIME) == expected


@pytest.mark.parametrize("input_value", [None, "hit", "miss"])
def test_boolean_store_and_reread_order(compiler, input_value):
    result = round_trip(compiler, PREDICATE)
    expected = [
        "write|ok|false",
        f"get|{input_value or 'nil'}",
        f"write|value|{input_value or 'nil'}",
    ]
    if input_value is None:
        expected += ["read|false", "return|false"]
    else:
        comparison = "true" if input_value == "hit" else "false"
        published = "false" if input_value == "hit" else "true"
        expected += [f"transform|{input_value}", f"write|ok|{comparison}", f"read|{published}"]
        if published == "false":
            expected.append("fail")
        expected += [f"read|{published}", f"return|{published}"]
    assert observe(compiler, PREDICATE, BOOLEAN_RUNTIME, input_value) == expected
    assert observe(compiler, result, BOOLEAN_RUNTIME, input_value) == expected
