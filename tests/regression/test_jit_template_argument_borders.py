"""Preserve the dumped array capacity in a recovered LuaJIT call argument."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import load, reconstruct


@pytest.mark.parametrize("release", ("luajit-v2.0", "luajit-v2.1", "luajit-2.0-2024-01-fr1"))
@pytest.mark.parametrize("jit_live_tables", (False, True), ids=("default", "live"))
@pytest.mark.parametrize(
    "tail",
    (
        "a, b, c",
        "[3] = a, [4] = b, [5] = c",
        "a, (b()), c",
    ),
    ids=("positional", "keyed", "callback"),
)
def test_tdup_call_argument_preserves_dumped_array_border(release, jit_live_tables, tail):
    source = f"""
return function(read, probe, a, b, c)
    return read({{probe.flag and "L" or "R", "middle", {tail}}})
end
"""
    compiler = Compiler("luajit", release, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"optional compiler unavailable for {compiler.name}")
    raw = compiler.dump(source)
    recovered = reconstruct(
        load(raw), strict=True, use_patterns=False, jit_live_tables=jit_live_tables
    ).source
    assert compiler.dump(recovered) == raw, recovered
    assert all(f"[{slot}] =" in recovered for slot in (3, 4, 5)), recovered

    input_b = "function() record('value'); return nil, 'discarded' end" if "b()" in tail else "nil"
    calls = "probe,value,read" if "b()" in tail else "probe,read"
    driver = f"""
local events = {{}}
local function record(value)
    events[#events + 1] = value
end
local probe = setmetatable({{}}, {{__index = function(_, field)
    assert(field == "flag")
    record("probe")
    return false
end}})
local function read(values)
    record("read")
    assert(values[1] == "R" and values[2] == "middle")
    assert(values[3] == false and values[4] == nil and values[5] == false)
    return #values
end
assert(make()(read, probe, false, {input_b}, false) == 3)
assert(table.concat(events, ",") == "{calls}")
"""
    binary = "".join(f"\\{byte:03d}" for byte in raw)
    from_dump = f'local make = assert(loadstring("{binary}"))\n{driver}'
    from_text = f"local function make(...)\n{recovered}\nend\n{driver}"
    for program in (from_dump, from_text):
        assert execute(runtime(compiler), program.encode()) == (b"", b"")


@pytest.mark.parametrize("release", ("luajit-v2.0", "luajit-v2.1", "luajit-fr1"))
@pytest.mark.parametrize("jit_live_tables", (False, True))
def test_returned_template_keeps_the_border_chosen_by_the_dump_reader(release, jit_live_tables):
    source = """
return function(flag, a, b, c)
    return {flag and "L" or "R", "middle", a.x, b.x, c.x}
end
"""
    compiler = Compiler("luajit", release, "strip")
    compiler.provenance()
    raw = compiler.dump(source)
    rec = reconstruct(load(raw), strict=True, jit_live_tables=jit_live_tables)
    assert compiler.dump(rec.source) == raw
    binary = "".join(f"\\{byte:03d}" for byte in raw)
    driver = f"""
local original = assert(loadstring("{binary}"))()
local recovered = (function()
{rec.source}
end)()
for flags = 0, 7 do
    local function field(divisor)
        if math.floor(flags/divisor) % 2 == 0 then return {{x=false}} end
        return {{}}
    end
    local a,b,c=field(1),field(2),field(4)
    local x,y=original(false,a,b,c),recovered(false,a,b,c)
    assert(#x == #y)
    for i=1,5 do assert(x[i] == y[i]) end
end
"""
    assert execute(runtime(compiler), driver.encode()) == (b"", b"")
