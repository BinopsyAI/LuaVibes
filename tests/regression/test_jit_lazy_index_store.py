"""LuaJIT can reuse a computed table's slot after evaluating a lazy key."""

from __future__ import annotations

import pytest
from build_dialects import HISTORICAL, NATIVE_JIT, OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

BRANCHES = """
local config = ...
return function(arg)
    if arg.value == nil then
        arg.value = config.options[find_config("config").name() or "default"]
    else
        arg.other = config.options[find_config("config").name() or "default"]
    end
end
"""

BRANCH_PROBE = """
local function check(seed, name, key, field)
    local trace = {}
    local function note(value) trace[#trace + 1] = value end
    local options = setmetatable({}, {__index = function(_, index)
        note("lookup:" .. index)
        return "original:" .. index
    end})
    local config = setmetatable({}, {__index = function(_, index)
        note("config:" .. index)
        return options
    end})
    find_config = function(index)
        note("find:" .. index)
        options = setmetatable({}, {__index = function() error("late options read") end})
        return setmetatable({}, {__index = function(_, method)
            note("member:" .. method)
            return function()
                note("name")
                return name, "unexpected second key"
            end
        end}), "unexpected second module"
    end
    local arg = setmetatable({}, {
        __index = function(_, index)
            note("arg:" .. index)
            return seed
        end,
        __newindex = function(self, index, value)
            note("set:" .. index)
            rawset(self, index, value)
        end,
    })
    local call = load_target(config)
    assert(select("#", call(arg)) == 0)
    assert(rawget(arg, field) == "original:" .. key)
    assert(table.concat(trace, ",") ==
        "arg:value,config:options,find:config,member:name,name,lookup:" .. key .. ",set:" .. field)
end
check(nil, "chosen", "chosen", "value")
check(nil, false, "default", "value")
check("present", "chosen", "chosen", "other")
check("present", nil, "default", "other")
"""

NESTED_KEY = """
return function(arg)
    arg.value = holder()[gate() and pick() or "default"]
end
"""

NESTED_PROBE = """
local function check(take_key, key, expected)
    local trace = {}
    local function note(value) trace[#trace + 1] = value end
    local options = setmetatable({}, {__index = function(_, index)
        note("lookup:" .. index)
        return index
    end})
    holder = function() note("holder"); return options, false end
    gate = function() note("gate"); return take_key, true end
    pick = function() note("pick"); return key, "unexpected second key" end
    local arg = {}
    load_target()(arg)
    assert(arg.value == (take_key and key or "default"))
    assert(trace[1] == "holder" and trace[2] == "gate" and #trace == #expected + 2)
    for i, event in ipairs(expected) do assert(trace[i + 2] == event) end
end
check(true, "chosen", {"pick", "lookup:chosen"})
check(true, false, {"pick", "lookup:default"})
check(false, "chosen", {"lookup:default"})
"""

SAVED_RECEIVER = """
return function(arg, options)
    local function replace(value) options = value end
    if arg.value == nil then
        local saved = options
        local key = choose(replace) or "default"
        saved = saved[key]
        arg.value = saved
    end
end
"""

SAVED_PROBE = """
choose = function(replace)
    replace({default = "new"})
    return false
end
local arg = {}
load_target()(arg, {default = "saved"})
assert(arg.value == "saved")
"""

EXPLICIT_BINDINGS = """
local config = ...
return function(arg)
    local options = config.options
    local key = find_config("config").name() or "default"
    arg.value = options[key]
end
"""

LIVE_RESULT = """
local config = ...
return function(arg)
    local result = config.options[find_config("config").name() or "default"]
    arg.value = result
    arg.other = result
end
"""

LATE_FIELD = """
local config = ...
return function(arg)
    local options = config.options
    local key = find_config("config").name() or "default"
    options = options[key]
    arg.value = options
end
"""


@pytest.fixture(scope="module", params=[*NATIVE_JIT, *HISTORICAL])
def jit(request: pytest.FixtureRequest) -> Compiler:
    if not (OUT / request.param / "build.json").is_file():
        pytest.skip("optional LuaJIT writer")
    compiler = Compiler("luajit", request.param, "strip")
    compiler.provenance()
    return compiler


def check_runtime(jit: Compiler, source: str, recovered: str, probe: str) -> None:
    for text in (source, recovered):
        script = f"local load_target = assert(loadstring([=[{text}]=]))\n{probe}"
        assert execute(runtime(jit), script.encode()) == (b"", b"")


def test_recovers_conditional_index_in_both_arms(jit: Compiler) -> None:
    original = jit.compile(BRANCHES)
    recovered = reconstruct(original, strict=True).source
    assert recovered.count('.options[(find_config("config").name() or "default")]') == 2
    assert jit.dump(recovered) == jit.dump(BRANCHES)
    check_runtime(jit, BRANCHES, recovered, BRANCH_PROBE)


def test_recovers_nested_key_with_single_results(jit: Compiler) -> None:
    original = jit.compile(NESTED_KEY)
    recovered = reconstruct(original, strict=True).source
    assert 'holder()[((gate() and pick()) or "default")]' in recovered
    assert jit.dump(recovered) == jit.dump(NESTED_KEY)
    check_runtime(jit, NESTED_KEY, recovered, NESTED_PROBE)


def test_preserves_copied_receiver_when_key_replaces_original(jit: Compiler) -> None:
    recovered = reconstruct(jit.compile(SAVED_RECEIVER), strict=True).source
    assert "= arg2\n" in recovered
    check_runtime(jit, SAVED_RECEIVER, recovered, SAVED_PROBE)


@pytest.mark.parametrize(
    ("source", "lines"),
    [
        (EXPLICIT_BINDINGS, ("local r1 = r0.options", "arg1.value = r1[r2]")),
        (LIVE_RESULT, ("arg1.value = r1", "arg1.other = r1")),
    ],
)
def test_preserves_other_register_windows(
    jit: Compiler, source: str, lines: tuple[str, ...]
) -> None:
    recovered = reconstruct(jit.compile(source), strict=True).source
    assert set(lines) <= {line.strip() for line in recovered.splitlines()}
    assert jit.dump(recovered) == jit.dump(source)


def test_keeps_lookup_separate_if_field_was_interned_later(jit: Compiler) -> None:
    recovered = reconstruct(jit.compile(LATE_FIELD), strict=True).source
    assert "arg1.value = r1[r2]" in recovered
