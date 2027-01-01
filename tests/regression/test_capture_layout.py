"""Compiler and runtime checks for detached capture layouts."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import reconstruct
from luavibes.errors import ReconstructionError
from luavibes.inspection.selection import resolve
from luavibes.verify import _comparison

COMPILERS = [
    Compiler(family, release, mode)
    for family, release in [
        *(("target", RELEASES[version][0]) for version in ("5.2", "5.3", "5.4", "5.5")),
        *(("luajit", release) for release in NATIVE_JIT),
    ]
    for mode in ("debug", "strip")
]


@pytest.fixture(params=COMPILERS, ids=lambda c: c.name)
def compiler(request: pytest.FixtureRequest) -> Compiler:
    producer = request.param
    try:
        producer.provenance()
    except OSError:
        pytest.skip(f"Optional compiler unavailable for {producer.name}")
    return producer


def _layout(compiler: Compiler, program: str, function: str = "main.0"):
    original = compiler.compile(program)
    recovered = reconstruct(original, function=function, capture_layout=True, strict=True)
    assert recovered.capture_layout
    assert recovered.source_map["capture_parameters"] == list(recovered.captures)
    assert recovered.source_map["capture_layout"] is True
    assert recovered.source_map["selected_function"] == function
    assert len(recovered.source_map["lines"]) == len(recovered.source.splitlines())
    rebuilt = compiler.compile(recovered.source)
    checked = _comparison(original, rebuilt, recovered, None)
    assert checked.status == "exact", (recovered.source, checked.details)
    _, selected = resolve(original, function)
    new_body = rebuilt.main.children[0].children[0].children[0]
    assert [(up.instack, up.index, up.kind) for up in new_body.upvalues] == [
        (up.instack, up.index, up.kind) for up in selected.upvalues
    ]
    return recovered


def test_capture_layout_preserves_mixed_slots_and_argument_order(compiler: Compiler) -> None:
    program = """
      local a,b,c,d=10,20,30,40
      return function(p)
        local gap=d+b+c
        local q=50
        return function() return q,a,c,d,p end
      end
    """
    original = compiler.compile(program)
    default = reconstruct(original, function="main.0.0", strict=True)
    assert not default.capture_layout
    assert (
        default.source
        == reconstruct(original, function="main.0.0", capture_layout=False, strict=True).source
    )
    assert "capture_layout" not in default.source_map
    assert (
        _comparison(original, compiler.compile(default.source), default, None).status
        == "structural"
    )

    recovered = _layout(compiler, program, "main.0.0")
    harness = """
      local parent=(function() %s end)()
      local export=(function() %s end)()
      local a,b,c,d,e=parent(60)()
      local r,s,t,u,v=export(50,10,30,40,60)()
      assert(a==r and b==s and c==t and d==u and e==v)
    """
    assert execute(runtime(compiler), (harness % (program, recovered.source)).encode()) == (
        b"",
        b"",
    )


def test_capture_layout_preserves_global_access_and_name_collisions(compiler: Compiler) -> None:
    program = """
      local pad,capture_order,capture_0=0,11,22
      return function()
        return capture_order,capture_0,unused_slot_0,unused_capture_0,capture_1
      end
    """
    recovered = _layout(compiler, program)
    args = "11,22" if compiler.family == "luajit" else "11,22,_G"
    harness = """
      unused_slot_0,unused_capture_0,capture_1=33,44,55
      local export=(function() %s end)()
      local a,b,c,d,e=export(%s)()
      assert(a==11 and b==22 and c==33 and d==44 and e==55)
    """
    assert execute(runtime(compiler), (harness % (recovered.source, args)).encode()) == (b"", b"")


@pytest.mark.parametrize("compiler", [c for c in COMPILERS if c.family != "luajit"], indirect=True)
def test_capture_layout_keeps_environment_argument_at_its_original_slot(compiler: Compiler) -> None:
    program = """
      local a,b,c=10,20,30
      return function(p)
        local gap=c+b+a
        return function() return p,reading,b end
      end
    """
    recovered = _layout(compiler, program, "main.0.0")
    harness = """
      local export=(function() %s end)()
      local a,b,c=export(40,{reading=50},20)()
      assert(a==40 and b==50 and c==20)
    """
    assert execute(runtime(compiler), (harness % recovered.source).encode()) == (b"", b"")


def test_capture_layout_shares_cells_with_siblings_and_isolates_factory_calls(
    compiler: Compiler,
) -> None:
    program = """
      local a,b,c=10,20,30
      return function(p)
        local gap=c+b+a
        return function()
          local function write(next_p, next_b) p=next_p; b=next_b end
          local function read() return p,b end
          return write,read
        end
      end
    """
    recovered = _layout(compiler, program, "main.0.0")
    harness = """
      local export=(function() %s end)()
      local first=export(false,20)
      local second=export(false,20)
      local write,read=first()
      local another_write,another_read=first()
      local independent_write,independent_read=second()
      write(nil,40)
      local a,b=read()
      assert(a==nil and b==40)
      local c,d=another_read()
      assert(c==nil and d==40)
      local e,f=independent_read()
      assert(e==false and f==20)
      independent_write(true,nil)
      another_write(false,50)
      local g,h=independent_read()
      local i,j=read()
      assert(g==true and h==nil and i==false and j==50)
    """
    assert execute(runtime(compiler), (harness % recovered.source).encode()) == (b"", b"")


def test_capture_layout_preserves_read_only_body_with_reassigned_binding(
    compiler: Compiler,
) -> None:
    program = """
      local x=10
      local f=function() return x end
      x=20
      return f
    """
    _layout(compiler, program)


def test_capture_layout_preserves_a_high_stack_slot(compiler: Compiler) -> None:
    locals_ = ",".join(f"a{index}" for index in range(200))
    _layout(compiler, f"local {locals_}; return function() return a199 end")


def test_capture_layout_requires_captured_child(compiler: Compiler) -> None:
    original = compiler.compile("return function(p) return p end")
    for function in ("main", "main.0"):
        with pytest.raises(ReconstructionError, match="selected child"):
            reconstruct(original, function=function, capture_layout=True)


def test_capture_layout_near_parent_upvalue_limit(compiler: Compiler) -> None:
    count = 60 if compiler.family == "luajit" else 200
    outer = ",".join(f"a{index}" for index in range(count))
    reads = " ".join(f"x=a{index};" for index in range(count))
    program = (
        f"local {outer}; return function() local x; {reads} "
        f"return function() return a{count - 1},x end end"
    )
    _layout(compiler, program, "main.0.0")


@pytest.mark.parametrize(
    "compiler",
    [c for c in COMPILERS if c.family == "target" and c.release.startswith(("5.4.", "5.5."))],
    indirect=True,
)
@pytest.mark.parametrize("nested", [False, True])
def test_constant_capture_keeps_its_kind(compiler: Compiler, nested: bool) -> None:
    body = "return function() return item end"
    if nested:
        body = "return function() " + body + " end"
    source = "local item <const> = ...; " + body
    result = _layout(compiler, source, "main.0.0" if nested else "main.0")
    assert "<const>" in result.source
    harness = "local build=(function()\n" + result.source + "\nend)()\n"
    harness += "local state={}; assert(build(state)()==state and build(false)()==false)"
    assert execute(runtime(compiler), harness.encode()) == (b"", b"")


@pytest.mark.parametrize(
    "compiler",
    [c for c in COMPILERS if c.family == "target" and c.release.startswith(("5.4.", "5.5."))],
    indirect=True,
)
def test_to_be_closed_binding_is_not_closed_by_the_factory(compiler: Compiler) -> None:
    original = compiler.compile("local held <close> = ...; return function() return held end")
    with pytest.raises(ReconstructionError, match="cannot represent"):
        reconstruct(original, function="main.0", capture_layout=True)
