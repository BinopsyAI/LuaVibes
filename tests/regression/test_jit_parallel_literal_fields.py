import pytest
from pattern_compilers import Compiler, build_dialects, execute

import luavibes

COMPILER = Compiler("luajit", "luajit-v2.0", "strip")


@pytest.mark.parametrize(
    ("args", "base", "prefix", "values"),
    [
        ("t", "arg1", "", "0, 0, 0"),
        ("a,b,c,d,e,f,t,u", "arg7", 'mark("other", "earlier"); ', "7, 8, 9"),
    ],
)
def test_exact(args, base, prefix, values):
    source = f"return function({args}) {prefix}t.x,t.y,t.z={values}; sink(t);return t end"
    recovered = luavibes.decompile(COMPILER.compile(source))
    assert f"{base}.x, {base}.y, {base}.z = {values}" in recovered
    assert COMPILER.dump(recovered) == COMPILER.dump(source)
    assert luavibes.verify(COMPILER.compile(source), recovered).status == "exact"


@pytest.mark.parametrize(
    "body",
    [
        "mark(t.x,t.y,t.z); t.x,t.y,t.z=1,2,3; sink(t)",
        "do local x,y,z=1,2,3; t.z=z; t.y=y; t.x=x end; sink(t)",
        "local alias=t; do local x,y,z=1,2,3; t.z=z; alias.y=y; t.x=x end; sink(t,alias)",
        "mark(t.x,t.y,t.z); local x,y,z=1,2,3; t.z=z; t.y=y; t.x=x; sink(t,x,y,z)",
    ],
)
def test_keeps_ambiguous_or_live_slots(body):
    source = f"return function(t) {body}; return t end"
    recovered = luavibes.decompile(COMPILER.compile(source))
    assert "arg1.x, arg1.y, arg1.z =" not in recovered
    assert COMPILER.dump(recovered) == COMPILER.dump(source)


@pytest.mark.parametrize(
    ("body", "expected", "parallel"),
    [
        ("t.x,t.y,t.z=1,2,3; sink(t)", "z=3,y=2,x=1,sink", True),
        ("t.x,u.y,t.z=1,2,3; sink(t)", "z=3,y=2,x=1,sink", False),
        (
            "t.x,t.y,t.z=read(1),read(2),(read(3)); sink(t)",
            "read1,read2,read3,z=3,y=2,x=1,sink",
            False,
        ),
        (
            "mark(function(v) t=v end); t.x,t.y,t.z=1,2,3; sink(t)",
            "z=3,sink",
            False,
        ),
    ],
)
def test_metamethod_order_and_side_effects(body, expected, parallel):
    source = f"return function(t,u) {body}; return t end"
    recovered = luavibes.decompile(COMPILER.compile(source))
    assert ("arg1.x, arg1.y, arg1.z =" in recovered) is parallel
    COMPILER.provenance()
    interpreter = build_dialects.OUT / COMPILER.release / "luajit"
    driver = """
        local order, redirect = {}, nil
        local function append(event) order[#order + 1] = event end
        function mark(move) redirect = move end
        function read(i) append("read" .. i); return i, -i end
        function sink(t) append("sink") end
        local t = setmetatable({}, {__newindex = function(_, k, v)
            append(k .. "=" .. v)
            if redirect then redirect({}) end
        end})
        local run = assert(loadstring(io.read("*a")))()
        local result = run(t, t)
        if redirect then assert(result ~= t and result.x == 1 and result.y == 2) end
        io.write(table.concat(order, ","))
    """
    for program in (source, recovered):
        output, stderr = execute([str(interpreter), "-joff", "-e", driver], program.encode())
        assert not stderr
        assert output.decode() == expected
