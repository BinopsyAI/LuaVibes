"""Exercise LuaJIT fixed return ranges split by conditional expressions."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, load, reconstruct

PRODUCERS = [
    Compiler("luajit", release, mode)
    for release in ("luajit-v2.0", "luajit-fr1", "luajit-v2.1")
    for mode in ("debug", "strip")
]

SOURCE = """
local base = ...
return function(o, k, want, n, first, last)
  local value, err = o:get(k)
  if {guard} then
    {body}
  end
  return true
end
"""

DRIVER = """
local run = assert(loadstring(io.read("*a")))()
local value, err, first_value, calls
local obj = {}
function obj:get(key)
  assert(self == obj and key == "key")
  calls = calls .. "get;"
  return value, err, "discard"
end
local function first(n)
  assert(n == 7)
  calls = calls .. "first;"
  return first_value, "discard"
end
local function last(n)
  assert(n == 7)
  calls = calls .. "last;"
  return "last", "extra"
end
function obj:first(n)
  assert(self == obj)
  return first(n)
end
function obj:last(n)
  assert(self == obj)
  return last(n)
end
local function pack(...)
  return {n = select("#", ...), ...}
end
local function verify(v, e, picked, expected, trace)
  value, err, first_value, calls = v, e, picked, ""
  local actual = pack(run(obj, "key", 42, 7, first, last))
  assert(actual.n == expected.n, actual.n .. " ~= " .. expected.n)
  for i = 1, expected.n do
    assert(actual[i] == expected[i], "result " .. i)
  end
  assert(calls == trace, calls)
end
"""


@pytest.fixture(params=PRODUCERS, ids=lambda c: c.name)
def compiler(request: pytest.FixtureRequest) -> Compiler:
    writer = request.param
    writer.provenance()
    return writer


@pytest.mark.parametrize(
    ("guard", "body", "checks"),
    (
        pytest.param(
            "value == want or err",
            "return false, nil, nil, err or ('bad=%s'):format(n)",
            """
            verify(42, nil, nil, pack(false, nil, nil, "bad=7"), "get;")
            verify(42, false, nil, pack(false, nil, nil, "bad=7"), "get;")
            verify(1, "", nil, pack(false, nil, nil, ""), "get;")
            verify(1, 0, nil, pack(false, nil, nil, 0), "get;")
            verify(1, nil, nil, pack(true), "get;")
            """,
            id="literal-method",
        ),
        pytest.param(
            "value ~= want or not err",
            "return false, nil, nil, (not err) and first(n)",
            """
            verify(42, nil, "one", pack(false, nil, nil, "one"), "get;first;")
            verify(42, false, nil, pack(false, nil, nil, nil), "get;first;")
            verify(1, "err", "one", pack(false, nil, nil, false), "get;")
            verify(42, "err", "one", pack(true), "get;")
            """,
            id="negated-callback",
        ),
        pytest.param(
            "value == want or err",
            "return false, nil, nil, err and o:first(n) or o:last(n)",
            """
            verify(42, nil, "one", pack(false, nil, nil, "last"), "get;last;")
            verify(1, "err", "", pack(false, nil, nil, ""), "get;first;")
            verify(1, "err", false, pack(false, nil, nil, "last"), "get;first;last;")
            verify(1, 0, nil, pack(false, nil, nil, "last"), "get;first;last;")
            verify(1, false, nil, pack(true), "get;")
            """,
            id="method-alternatives",
        ),
        pytest.param(
            "value == want or err",
            "return n, nil, nil, err or first(n), 1, nil, nil, last(n)",
            """
            verify(42, nil, nil, pack(7, nil, nil, nil, 1, nil, nil, "last", "extra"),
                   "get;first;last;")
            verify(1, 0, nil, pack(7, nil, nil, 0, 1, nil, nil, "last", "extra"),
                   "get;last;")
            """,
            id="expanding-tail",
        ),
        pytest.param(
            "value == want or err",
            "return false, nil, nil, err or first(n), (last(n))",
            """
            verify(42, nil, nil, pack(false, nil, nil, nil, "last"), "get;first;last;")
            verify(1, "", nil, pack(false, nil, nil, "", "last"), "get;last;")
            """,
            id="fixed-tail",
        ),
        pytest.param(
            "value == want or err",
            "local picked = err or first(n); return false, nil, nil, picked",
            """
            verify(42, nil, nil, pack(false, nil, nil, nil), "get;first;")
            verify(1, "err", nil, pack(false, nil, nil, "err"), "get;")
            """,
            id="stored-result",
        ),
        pytest.param(
            "value == want or err",
            "local a, b; local seen = function() return a, b end; "
            "return false, nil, nil, err or first(n), seen",
            """
            value, err, first_value, calls = 42, nil, "chosen", ""
            local result = pack(run(obj, "key", 42, 7, first, last))
            assert(result.n == 5 and result[1] == false)
            assert(result[2] == nil and result[3] == nil and result[4] == "chosen")
            local captured = pack(result[5]())
            assert(captured.n == 2 and captured[1] == nil and captured[2] == nil)
            assert(calls == "get;first;")
            """,
            id="captured-bindings",
        ),
    ),
)
def test_guarded_return_list(compiler: Compiler, guard: str, body: str, checks: str) -> None:
    source = SOURCE.format(guard=guard, body=body)
    data = compiler.dump(source)
    original = load(data)
    result = reconstruct(original, strict=True)
    rebuilt = compiler.dump(result.source)
    report = compare_chunks(original, load(rebuilt))
    assert report.status == "exact", (result.source, report.details)
    if body.startswith("return "):
        assert "    return " in result.source
        assert "    local " not in result.source
    elif body.startswith("local picked"):
        assert "    local " in result.source
    else:
        assert " = nil" in result.source
    driver = [*runtime(compiler)[:-1], "-e", DRIVER + checks]
    execute(driver, data)
    execute(driver, rebuilt)
