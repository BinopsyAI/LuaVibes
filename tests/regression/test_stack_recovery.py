"""Use the historical VMs only for these short, fixed text programs."""

from __future__ import annotations

import pytest
from build_legacy import DEST, matches
from check_legacy import compile_source, modes
from targets import TARGETS
from validate import execute

from luavibes import compare_chunks, lifetimes, load, reconstruct, verify
from luavibes.stack.numbers import decimal_value, spelling

EARLY = ("2.4", "2.5", "3.0")
THREE = ("3.1", "3.2.1", "3.2.2")
FOUR = ("4.0", "4.0.1")


def check(version: str, text: str) -> None:
    t = TARGETS["x86" if version == "2.4" else "x86_64"]
    if not matches(version, t):
        pytest.skip("optional historical tools are unavailable")
    directory = DEST / t.name / version
    exe = [*t.runner, str(directory / "lua"), "-"]
    original = execute(exe, text.encode(), seconds=4)
    assert original[1] == b""
    for flags in modes(version).values():
        c = load(compile_source(version, t, text.encode(), flags)[0])
        r = reconstruct(c, annotate=True, infer_names=True)
        assert r.source_map and len(r.source_map["lines"]) == r.source.count("\n") + 1
        assert {f["function"] for f in r.source_map["lines"]} == {k for k, _ in c.main.walk()}
        assert execute(exe, r.source.encode(), seconds=4) == original
        report = verify(c, r, compiler=directory / "luac")
        assert report.passed, report
        assert "custom-opcodes" not in report.details["differences"]


@pytest.mark.parametrize("version", EARLY)
@pytest.mark.parametrize(
    "source",
    [
        "function a(x) return x end\nlocal n=0\nwhile n<4 and a(n) do n=n+1 end\nprint(n)",
        "local x=9\nfunction f() return 3 end\nlocal y=5\nprint(y)",
        "local f\nfunction f() return 3 end\nprint(1)",
        "t={goto=8,for=2,break=5,true=4,false=3,in=1}\nprint(t.goto,t.for,t.break,t.true,t.false,t.in)",
        "t={}\nfunction t:f(x) return x end\nlocal a,b=5,7\nprint(a,b,a+b,t:f(8))",
        "function h("
        + ",".join(f"p{i}" for i in range(31))
        + ") while p0<4 and p1<3 do p0=p0+1 end return p0 end\nprint(h(1,1))",
    ],
)
def test_early_sections(version: str, source: str) -> None:
    check(version, source)


@pytest.mark.parametrize("version", THREE + FOUR)
@pytest.mark.parametrize(
    "source",
    [
        "function h(x)return x,8 end\nfunction g(a) local x=h(a) return 7,x end\nlocal a,b,c=g(5)\nprint(a,b,c)",
        "function h(x)return x,8 end\nfunction g("
        + ",".join(f"a{i}" for i in range(31))
        + ") a0,a1=h(a2);return a0,a1 end\nlocal x,y=g(1,2,3)\nprint(x,y)",
        "local "
        + ",".join(f"a{i}" for i in range(30))
        + "="
        + ",".join(map(str, range(30)))
        + "\nlocal f=function() return %a1+%a3 end\nprint(f())",
        "function m(x)return x end\nlocal t={"
        + ",".join(f"k{i}=m({i})" for i in range(32))
        + "}\nprint(t.k1,t.k21,t.k31)",
    ],
)
def test_fixed_results_and_copied_captures(version: str, source: str) -> None:
    check(version, source)


@pytest.mark.parametrize("version", THREE)
def test_distinct_order_tag_methods(version: str) -> None:
    check(
        version,
        """local t=newtag()
settagmethod(t,"lt",function(a,b) return 1 end)
settagmethod(t,"gt",function(a,b) return nil end)
settagmethod(t,"le",function(a,b) return nil end)
settagmethod(t,"ge",function(a,b) return 1 end)
local x=settag({},t)
local y=settag({},t)
print(x>y,x<y,x>=y,x<=y)
if x>y then print(5) else print(6) end
""",
    )


@pytest.mark.parametrize("version", FOUR)
@pytest.mark.parametrize(
    "source",
    [
        'local t={["for"]=5,["break"]=9};print(t["for"],t["break"])',
        "local x=0; for k,v in {3,4} do x=x+v;break end;print(x)",
        "local x=0; for i=1,2 do x=x+i;break end;print(x)",
        "local k=0; if k<1 then k=2; for i=2,1 do print(k,i);break end else k=9 end; print(k)",
        "function f()local k=0;while k<3 do k=k+1; for i=2,1 do return k,i end end;return k end;print(f())",
        "function f()local k=0;while k<3 do k=k+1; for k,v in {} do return k,v end end;return k end;print(f())",
        "local k=0;while k<6 do k=k+1; while k<4 do k=k+1; while k<3 do k=k+1 end end end; print(k)",
        "local i,n=0,0; while i<6 do i=i+1; if i==2 then i=i+1 else while i<4 do i=i+1; n=n+1;break end end end; print(i,n)",
        "if nil then local x=9; f=function()return %x end else g=function()return 3 end end;print(g())",
        "function f() do return 5 end local g=function(x) return x end end;print(f())",
        "function f()return 4,5 end;function g(...)return arg.n end;function h(p,q)local x=p();return q(x) end;print(h(f,g))",
        'local tag=newtag(); settagmethod(tag,"add",function(x,y) return 7 end); settagmethod(tag,"sub",function(x,y) return 9 end); local a,b=settag({},tag),3;print(a-b)',
    ],
)
def test_lua4_control_and_values(version: str, source: str) -> None:
    check(version, source)


@pytest.mark.parametrize("version", THREE + FOUR)
def test_stack_truth_values(version: str) -> None:
    t = TARGETS["x86_64"]
    if not matches(version, t):
        pytest.skip("optional historical compiler")
    c = load(
        compile_source(version, t, b"local a=nil;local b=not a;local d=not b;print(b,d)", [])[0]
    )
    facts = lifetimes(c, ssa=True)["functions"][0]["values"]
    known = [v["constant"] for v in facts if "constant" in v]
    assert {"type": "number", "value": 1.0} in known
    assert {"type": "nil", "value": None} in known
    assert not any(x["type"] == "boolean" for x in known)


@pytest.mark.parametrize(
    "token",
    [
        "1e-7",
        "0.0000002",
        "1.23456789e-10",
        "1.000000000000001e-24",
        "8.021e-22",
        "9.047e-23",
        "7.205e-14",
    ],
)
@pytest.mark.parametrize("version", THREE)
def test_decimal_wire_value(version: str, token: str) -> None:
    t = TARGETS["x86_64"]
    if not matches(version, t):
        pytest.skip("optional historical compiler")
    source = f'local x={token};print(format("%.18g",x))'.encode()
    v = version[:3]
    expected = decimal_value(token, v)
    assert decimal_value(spelling(expected, v), v) == expected
    for flags in modes(version).values():
        c = load(compile_source(version, t, source, flags)[0])
        r = reconstruct(c)
        flags2 = ["-n"] if v == "3.2" else []
        native = load(compile_source(version, t, r.source.encode(), flags2)[0])
        assert [f for f in c.main.constants if type(f) is float] == [
            f for f in native.main.constants if type(f) is float
        ]
        ok = verify(c, r)
        assert ok.passed, ok
        if c.header.variant == "stack32-text":
            assert ok.details["native_number_status"] in ("exact", "structural")
            if ok.details["text_redump_status"] == "mismatch":
                assert ok.status == "structural"
        wrong = load(compile_source(version, t, b'local x=6;print(format("%.18g",x))', flags)[0])
        assert not compare_chunks(c, wrong).passed


@pytest.mark.parametrize("version", [*EARLY, *THREE, *FOUR])
@pytest.mark.parametrize("first,second", [("true", "false"), ("false", "true")])
def test_boolean_spellings_can_be_global_names(version: str, first: str, second: str) -> None:
    check(
        version,
        f"""true=41
false=73
function f(a)
 local r
 if a then r={first} else r={second} end
 return r
end
print(f(1),f(nil))""",
    )


@pytest.mark.parametrize("version", ["5.0", "5.0.1", "5.0.2", "5.0.3"])
def test_rotated_condition_is_not_the_skip_destination(version: str) -> None:
    check(
        version,
        """local n=0
while (n or 0)<4 do
 n=n+1
 if n==1 or n==3 then print(1) else print(2) end
end
print(n)""",
    )


@pytest.mark.parametrize("version", ["5.0", "5.0.1", "5.0.2", "5.0.3"])
def test_dead_transfer_does_not_wrap_live_return(version: str) -> None:
    check(version, "if false then if false then return 3 end else return end return 5")
