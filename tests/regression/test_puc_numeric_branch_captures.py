"""Compiler recovery of distinct captured bindings in numeric loop arms."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import listing, reconstruct

SOURCE = """
local keys, values, n, test, read, hook = ...
local buf = {}
for i = 1, n do
 local k = keys[i]
 if test(k) then
  local x = read(k)
  hook('yes', function(next_value)
   if next_value then x = next_value end
   return x
  end)
 else
  local x = values[i+1]
  local flag = false
  hook('no', function(next_value)
   if next_value then x = next_value end
   flag = true
   return x
  end)
  if not flag then buf[#buf+1] = x end
 end
 CAPTURE
end
return buf
"""

DRIVER = """
local saved, pairs = {}, {}
local function hook(arm, cb)
 if arm == 'pair' then
  pairs[#pairs+1] = cb
  return
 end
 local i = #saved + 1
 assert(arm == (i % 2 == 0 and 'no' or 'yes'))
 saved[i] = cb
 if i == 2 then
  assert(cb(200) == 200)
 elseif i == 3 then
  assert(saved[1](100) == 100)
 end
end
local result = run(
 {11, 22, 33, 44}, {0, 0, 32, 0, 54}, 4,
 function(k) return k % 2 ~= 0 end,
 function(k) return k + 1 end,
 hook
)
assert(#saved == 4 and #result == 1 and result[1] == 54)
assert(saved[1]() == 100 and saved[2]() == 200)
assert(saved[3]() == EXPECTED_X and saved[4]() == 54)
assert(saved[4](400) == 400 and saved[2]() == 200 and result[1] == 54)
assert(saved[3](300) == 300 and saved[1]() == 100)
assert(#pairs == EXPECTED_PAIRS)
for i = 1, #pairs do
 local k, index = pairs[i]()
 assert(k == i * 11 and index == i)
end
"""


@pytest.fixture(params=[("puc", "5.1.5"), ("lnum", "lnum32")], ids=["puc51", "lnum32"])
def profile(request):
    return request.param


def check_runtime(compiler, source, rebuilt, pair_count, expected_x=34):
    checks = DRIVER.replace("EXPECTED_PAIRS", str(pair_count)).replace(
        "EXPECTED_X", str(expected_x)
    )
    for body in (source, rebuilt.source):
        script = f"local function run(...)\n{body}\nend\n{checks}"
        assert execute(runtime(compiler), script.encode()) == (b"", b"")


@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("pair", [False, True], ids=["arms", "close-ladder"])
def test_reused_capture_in_numeric_for_arms(profile, mode, pair):
    compiler = Compiler(*profile, mode)
    compiler.provenance()
    source = SOURCE.replace("CAPTURE", "hook('pair', function() return k, i end)" if pair else "")
    original = compiler.compile(source)
    code = listing(original)["functions"][0]["instructions"]
    closes = [op["a"] for op in code if op["name"] == "CLOSE"]
    assert len(closes) == (4 if pair else 2)
    assert closes[0] == closes[1]
    assert not pair or closes[1] > closes[2] > closes[3]

    rebuilt = reconstruct(original, strict=True)
    assert rebuilt.generated_functions == 0, rebuilt.source
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    check_runtime(compiler, source, rebuilt, 4 if pair else 0)


def test_unproven_numeric_for_capture_retains_boxing(profile):
    compiler = Compiler(*profile, "strip")
    compiler.provenance()
    source = SOURCE.replace("CAPTURE", "").replace(
        "local x = read(k)",
        "local x = read(k)\n  if k > 30 then x = read(k - 1) + 7 end",
    )
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert rebuilt.generated_functions > 0, rebuilt.source
    assert grade(compiler, original, rebuilt) == "structural", rebuilt.source
    check_runtime(compiler, source, rebuilt, 0, expected_x=40)
