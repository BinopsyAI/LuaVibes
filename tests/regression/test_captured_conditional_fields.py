import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

import luavibes

DIRECT_STORES = """
local t, defaults = ...
bind(function(other) t = other end)
t.value = (tonumber(t.value) ~= 0 and t.value) or defaults[t.key].value
t.n = (tonumber(t.n) ~= 0 and t.n) or defaults[t.key].n
note(t)
return t
"""

CALL_STORE = """
local t = ...
bind(function(other) t = other end)
t.value = (choose() and yes()) or no()
note(t)
return t
"""

METAMETHOD_STORE = """
local t = ...
bind(function(other) t = other end)
t.value = (t.flag and t.old) or t.fallback
note(t)
return t
"""

SAVED_TABLE_STORE = """
local t = ...
bind(function(other) t = other end)
t.child.value = (choose() and yes()) or no()
note(t)
return t
"""

UPVALUE_STORE = """
local t = ...
bind(function(other) t = other end)
return function()
  t.value = (choose() and yes()) or no()
  note(t)
  return t
end
"""

LIVE_RESULT_STORE = """
local t = ...
bind(function(other) t = other end)
local result = (choose() and yes()) or no()
t.value = result
result = reset()
note(t, result)
return t, result
"""

LATE_CAPTURE_STORE = """
local t = ...
local result
bind(function(other) t = other end)
result = (choose() and yes()) or no()
t.value = result
bindresult(function() return result end)
result = reset()
note(t, result)
return t, result
"""

REGISTER_KEY_STORE = """
local t, key = ...
bind(function(other) t = other end)
t[key] = (choose() and yes()) or no()
note(t)
return t
"""

CALL_PRELUDE = """
local function setter(other) end
function bind(cb) setter = cb end
local old, new = {}, {}
function choose() setter(new); io.write("choose,"); return true end
function yes() io.write("yes,"); return 71 end
function no() error("unexpected fallback") end
function note(t, result)
  assert(t == new)
  io.write("note,", tostring(result), ",")
end
function reset() io.write("reset,"); return 81 end
"""

METAMETHOD_PRELUDE = """
local function setter(other) end
function bind(cb) setter = cb end
local old = setmetatable({}, {
  __index = function(t, key)
    assert(key == "flag")
    io.write("index,")
    setter(_G.rebound)
    return true
  end,
})
local new = setmetatable({old = 71}, {
  __newindex = function(t, key, value)
    assert(t == _G.rebound and key == "value" and value == 71)
    rawset(t, key, value)
    io.write("newindex,")
  end,
})
_G.rebound = new
function note(t)
  assert(t == new)
  io.write("note,")
end
"""

DIRECT_PRELUDE = """
local function setter(other) end
function bind(cb) setter = cb end
local new = {key = "profile", n = 0}
local old = setmetatable({}, {
  __index = function(t, key)
    assert(key == "value")
    setter(new)
    io.write("value,")
    return 0
  end,
})
local defaults = {profile = {value = 71, n = 81}}
function note(t)
  assert(t == new)
  io.write("note,")
end
"""

CASES = [
    pytest.param(
        DIRECT_STORES,
        DIRECT_PRELUDE,
        "assert(run(old, defaults) == new and new.value == 71 and new.n == 81)\n"
        'assert(rawget(old, "value") == nil)',
        b"value,note,",
        ".value = ((tonumber(",
        id="two-adjacent-named-fields",
    ),
    pytest.param(
        CALL_STORE,
        CALL_PRELUDE,
        "assert(run(old) == new and new.value == 71 and old.value == nil)",
        b"choose,yes,note,nil,",
        ".value = (choose()",
        id="call-rebinds-direct-slot",
    ),
    pytest.param(
        CALL_STORE,
        CALL_PRELUDE
        + """
function choose() io.write("choose,"); return false end
function no() setter(new); io.write("no,"); return 71 end
""",
        "assert(run(old) == new and new.value == 71 and old.value == nil)",
        b"choose,no,note,nil,",
        ".value = (choose()",
        id="fallback-rebinds-direct-slot",
    ),
    pytest.param(
        METAMETHOD_STORE,
        METAMETHOD_PRELUDE,
        'assert(run(old) == new and new.value == 71 and rawget(old, "value") == nil)',
        b"index,newindex,note,",
        ".value = (",
        id="index-metamethod-rebinds-direct-slot",
    ),
    pytest.param(
        SAVED_TABLE_STORE,
        CALL_PRELUDE + "old.child, new.child = {}, {}\n",
        "assert(run(old) == new and old.child.value == 71 and new.child.value == nil)",
        b"choose,yes,note,nil,",
        ".child.value = (choose()",
        id="saved-child-address",
    ),
    pytest.param(
        UPVALUE_STORE,
        CALL_PRELUDE,
        "assert(run(old)() == new and old.value == 71 and new.value == nil)",
        b"choose,yes,note,nil,",
        ".value = (choose()",
        id="saved-upvalue-address",
    ),
    pytest.param(
        LIVE_RESULT_STORE,
        CALL_PRELUDE,
        "local t, result = run(old)\n"
        "assert(t == new and result == 81 and new.value == 71 and old.value == nil)",
        b"choose,yes,reset,note,81,",
        " = (choose()",
        id="overwritten-live-result",
    ),
    pytest.param(
        LATE_CAPTURE_STORE,
        CALL_PRELUDE
        + """
local getter
function bindresult(cb)
  getter = cb
  assert(cb() == 71)
end
""",
        "local t, result = run(old)\n"
        "assert(t == new and result == 81 and getter() == 81 and new.value == 71)",
        b"choose,yes,reset,note,81,",
        " = (choose()",
        id="result-captured-after-store",
    ),
    pytest.param(
        REGISTER_KEY_STORE,
        CALL_PRELUDE,
        'assert(run(old, "value") == new and new.value == 71 and old.value == nil)',
        b"choose,yes,note,nil,",
        " = (choose()",
        id="captured-receiver-with-register-key",
    ),
]


@pytest.fixture(
    params=[
        ("5.1.1", "debug"),
        ("5.1.1", "strip"),
        ("5.1.2", "debug"),
        ("5.1.2", "strip"),
        ("5.1.3", "debug"),
        ("5.1.3", "strip"),
        ("5.1.4", "debug"),
        ("5.1.4", "strip"),
        ("5.1.5", "debug"),
        ("5.1.5", "strip"),
    ]
)
def compiler(request):
    release, mode = request.param
    compiler = Compiler("puc", release, mode)
    compiler.provenance()
    return compiler


@pytest.mark.parametrize(("source", "prelude", "postlude", "expected", "expected_fragment"), CASES)
def test_captured_receiver_recovery(
    compiler, source, prelude, postlude, expected, expected_fragment
):
    chunk = compiler.compile(source)
    reconstructed = luavibes.reconstruct(chunk)
    assert grade(compiler, chunk, reconstructed) == "exact", reconstructed.source
    assert expected_fragment in reconstructed.source
    if source in (LIVE_RESULT_STORE, LATE_CAPTURE_STORE):
        assert ".value = (choose()" not in reconstructed.source
    if source == REGISTER_KEY_STORE:
        assert "] = (choose()" not in reconstructed.source
    for body in (source, reconstructed.source):
        code = f"{prelude}\nlocal function run(...)\n{body}\nend\n{postlude}\n"
        stdout, stderr = execute(runtime(compiler), code.encode())
        assert not stderr
        assert stdout == expected
