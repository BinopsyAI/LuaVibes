"""Independent checks for LNUM and LuaJIT literal handling and closure factories."""

from __future__ import annotations

from pathlib import Path

import pytest
from build_dialects import NATIVE_JIT, OUT
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import load, reconstruct, verify


def compiler(path: Path, stripped: bool) -> list[str]:
    if path.name == "luajit":
        driver = (
            'local f=assert(loadstring(io.read("*a"),"=case")); io.write(string.dump(f,'
            + str(stripped).lower()
            + "))"
        )
        return [str(path), "-joff", "-e", driver]
    return [str(path), *(["-s"] if stripped else []), "-o", "-", "-"]


def roundtrip(path: Path, src: bytes, strip: bool) -> None:
    if not path.is_file():
        pytest.skip("Optional dialect compiler is unavailable")
    command = compiler(path, strip)
    original = execute(command, src)[0]
    chunk = load(original)
    recovered = reconstruct(chunk)
    report = verify(chunk, recovered, compiler=path)
    assert report.passed, report
    built = execute(command, recovered.source.encode())[0]
    engine = (
        [str(path), "-joff", "-"] if path.name == "luajit" else [str(path.with_name("lua")), "-"]
    )
    assert execute(engine, built) == execute(engine, original)


@pytest.mark.parametrize("version", RELEASES)
def test_returned_closure_keeps_fixed_width(version: str) -> None:
    source = b"""
    local function make(t)
      do local x=t; if x then return function() return x end end end
    end
    print(make("x")())
    """
    roundtrip(ARTIFACTS / "x86_64" / version / "luac", source, True)


@pytest.mark.parametrize("kind", ("lnum32", "lnum64"))
@pytest.mark.parametrize("stripped", [True, False])
def test_generated_index_respects_numeric_pool(kind: str, stripped: bool) -> None:
    source = b"""
    local f
    do local x=7; f=function() return x end end
    local n=1.0
    print(f(), ((n*2)^60+1)==((n*2)^60))
    """
    roundtrip(OUT / kind / "luac", source, stripped)


@pytest.mark.parametrize("kind", NATIVE_JIT)
@pytest.mark.parametrize("strip", [False, True])
@pytest.mark.parametrize(
    "program",
    [
        b'local t={v="old",z=42};t.v=select(1,...);print(t.v,t.z)',
        b"local function f(x) local b;if x then b=true else b=false end;return b end;print(f(2),f(nil))",
        b'local t={one="x",two="y",abc=nil,other=nil}; print(t.one,t.two)',
        (
            "local t={" + ",".join(f'[{i}.0]="{i}"' for i in range(1, 46)) + "} print(t[2],t[45])"
        ).encode(),
    ],
    ids=["template-overwrite", "boolean-pair", "nil-keys", "array-keys"],
)
def test_jit_template_values_and_truth(kind: str, strip: bool, program: bytes) -> None:
    roundtrip(OUT / kind / "luajit", program, strip)


@pytest.mark.parametrize("version", ["2.4", "2.5", "3.0"])
@pytest.mark.parametrize(("name", "arity"), [("f", 2), ("t:f", 3)])
def test_arity_after_debug_lines(version: str, name: str, arity: int) -> None:
    from build_legacy import matches
    from check_legacy import compile_source
    from targets import TARGETS

    target = TARGETS["x86" if version == "2.4" else "x86_64"]
    if not matches(version, target):
        pytest.skip("optional historical compiler")
    s = f"function {name}(\na,\nb\n)\n return a+b\nend".encode()
    for flags in (["-d"], []):
        c = load(compile_source(version, target, s, flags)[0])
        assert c.main.children[0].params == arity


@pytest.mark.parametrize("version", ["5.0", "5.0.1", "5.0.2", "5.0.3"])
@pytest.mark.parametrize("stripped", [True, False])
@pytest.mark.parametrize(
    "source",
    [
        b"""local a,i={},1
while i<=3 and a[i]==nil do
    local k=i; a[i]=function() return k end; i=i+1
end
print(a[1](),a[2](),a[3](),i)""",
        b"""local function pass(i) print(i) return i==2 end
local i=1
while pass(i) or true do i=i+1; if i>3 then break end end
print(i)""",
        b"""local function mark(i) print(i); return i<3 end
local skip_guard,i=5,0
while (mark(i) or mark(i+1)) and (mark(i-1) or mark(i*2)) do
    i=i+1; if i>6 then break end
    local k=i
    local h=function() return k end
    skip_guard=skip_guard+h()
end
print(i,skip_guard)""",
    ],
)
def test_lua50_condition_with_intermediate_values(
    version: str, stripped: bool, source: bytes
) -> None:
    from build_legacy import DEST, matches
    from check_legacy import compile_source
    from targets import TARGETS

    target = TARGETS["x86_64"]
    if not matches(version, target):
        pytest.skip("optional historical compiler")
    c = load(compile_source(version, target, source, ["-s"] if stripped else [])[0])
    r = reconstruct(c, annotate=True)
    assert r.source_map and len(r.source_map["lines"]) == len(r.source.splitlines())
    folder = DEST / target.name / version
    cmd = [str(folder / "lua"), "-"]
    assert execute(cmd, source, seconds=3) == execute(cmd, r.source.encode(), seconds=3)
    assert verify(c, r, compiler=folder / "luac").passed


@pytest.mark.parametrize("stripped", [False, True])
@pytest.mark.parametrize(
    "loop",
    [
        "while false and i<3 do i=i+1 end",
        "while true or i+2>0 do i=i+1; if i==2 then break end end",
        "repeat i=i+1; if i==2 then break end until false and i+1>3",
    ],
)
def test_dead_loop_test_does_not_create_a_live_latch(loop: str, stripped: bool) -> None:
    from build_legacy import DEST, matches
    from check_legacy import compile_source
    from targets import TARGETS

    version = "5.0.3"
    target = TARGETS["x86_64"]
    if not matches(version, target):
        pytest.skip("optional historical compiler")
    s = f"local i=0; {loop}; print(i)".encode()
    c = load(compile_source(version, target, s, ["-s"] if stripped else [])[0])
    r = reconstruct(c, annotate=True, strict=True)
    assert any(d.code == "unreachable-condition" for d in r.diagnostics)
    assert r.source_map
    assert len([row for row in r.source_map["lines"] if row["kind"] == "annotation"]) == len(
        c.main.code
    )
    folder = DEST / target.name / version
    cmd = [str(folder / "lua"), "-"]
    assert execute(cmd, s, seconds=3) == execute(cmd, r.source.encode(), seconds=3)
    assert verify(c, r, compiler=folder / "luac").passed


@pytest.mark.parametrize("kind", NATIVE_JIT)
def test_repeatable_jit_compiler_driver(kind: str) -> None:
    from luavibes.verify import _compile

    compiler = OUT / kind / "luajit"
    if not compiler.is_file():
        pytest.skip("optional LuaJIT compiler")
    fields = ",".join(f"key{i}={i}" for i in range(64))
    text = f"local t={{{fields}}}; return t".encode()
    chunks = [_compile(compiler, text, True, 10) for _ in range(4)]
    assert len({c.sha256 for c in chunks}) == 1
    assert all(c.main.lines and c.main.locals for c in chunks)


@pytest.mark.parametrize("version", ["5.4", "5.5"])
def test_metamethod_destination_and_empty_local_scopes(version: str) -> None:

    from luavibes import lifetimes, listing, references
    from luavibes.inspection.locals import locals_text

    compiler = ARTIFACTS / "x86_64" / version / "luac"
    if not compiler.is_file():
        pytest.skip("optional Lua compiler")
    s = b"do local x,y,z=... end; local a,b=...; return a+b,a+1,a+1.5"
    c = load(execute([str(compiler), "-o", "-", "-"], s)[0])
    rows = listing(c)["functions"][0]["instructions"]
    companions = [r for r in rows if r["name"].startswith("MMBIN")]
    assert [r["name"] for r in companions] == ["MMBIN", "MMBINI", "MMBINK"]
    refs = references(c)["functions"][0]["references"]
    for row in companions:
        dest = rows[row["pc"] - 2]["a"]
        assert row["writes"] == (dest,)
        assert any(
            r["pc"] == row["pc"] and r["target"] == f"R{dest}" and r["role"] == "write"
            for r in refs
        )
    doc = lifetimes(c, ssa=True)
    slots = doc["functions"][0]["locals"]
    assert [item["register"] for item in slots] == [None, None, None, 0, 1]
    assert "RNone" not in locals_text(doc)
    instructions = [i for b in doc["functions"][0]["blocks"] for i in b["instructions"]]
    assert all(not i["writes"] for i in instructions if i["name"].startswith("MMBIN"))


@pytest.mark.parametrize("kind", NATIVE_JIT)
@pytest.mark.parametrize("expression", ["-zero", "negative*zero", "zero*negative"])
def test_jit_signed_zero_in_ssa(kind: str, expression: str) -> None:
    from math import copysign

    from luavibes import lifetimes
    from luavibes.analysis import dump_ssa

    exe = OUT / kind / "luajit"
    if not exe.is_file():
        pytest.skip("optional LuaJIT compiler")
    text = f"local negative,zero=-2,0;local z={expression};print(z,1/z)".encode()
    c = load(execute(compiler(exe, False), text)[0])
    values = lifetimes(c, ssa=True)["functions"][0]["values"]
    zeros = [v["constant"] for v in values if v["register"] == 2 and "constant" in v]
    assert zeros and zeros[0]["type"] == "number" and zeros[0]["value"] == 0
    assert copysign(1, zeros[0]["value"]) < 0
    assert "= -0.0" in dump_ssa(c)
    assert execute([str(exe), "-joff", "-"], text) == (b"-0\t-inf\n", b"")


@pytest.mark.parametrize("version", ["5.4", "5.5"])
@pytest.mark.parametrize("strip", [False, True])
def test_subtraction_by_zero_keeps_the_sign(version: str, strip: bool) -> None:
    from luavibes import compare_chunks

    base = ARTIFACTS / "x86_64" / version
    cmd = compiler(base / "luac", strip)
    first = b"local a,b=-0.0,0;print(1/(a-b))"
    second = b"local a=-0.0;print(1/(a-0))"
    original, immediate = (load(execute(cmd, s)[0]) for s in (first, second))
    assert not compare_chunks(original, immediate).passed
    for c, source in ((original, first), (immediate, second)):
        r = reconstruct(c)
        engine = [str(base / "lua"), "-"]
        output = execute(engine, source)
        assert output[0] == (b"-inf\n" if c is original else b"inf\n")
        assert execute(engine, r.source.encode()) == output
        assert verify(c, r, compiler=base / "luac").passed


@pytest.mark.parametrize("kind", ["5.1", "5.4", "luajit-v2.1"])
@pytest.mark.parametrize(
    "annotated,hints", [(False, False), (True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("early_exit", [False, True])
def test_string_verification_recognizes_generated_helpers(
    kind: str, annotated: bool, hints: bool, early_exit: bool
) -> None:
    from luavibes import decompile

    exe = OUT / kind / "luajit" if kind.startswith("lua") else ARTIFACTS / "x86_64" / kind / "luac"
    if not exe.is_file():
        pytest.skip("optional compiler")
    # A simple latch proves the per-iteration binding. A break before
    # the capture can bypass that close and still needs a wrapper.
    branch = b"if Stop(k) then break end; " if early_exit else b""
    s = (
        b"local f;for k=1,n do local x=3; " + branch + b"f=function()return x end x=x+1 end;"
        b'local y=require("example");print(f(),y,y)'
    )
    c = load(execute(compiler(exe, True), s)[0])
    r = reconstruct(c, annotate=annotated, infer_names=hints)
    assert r.generated_functions == int(early_exit)
    assert r.source == decompile(c, annotate=annotated, infer_names=hints)
    a = verify(c, r, compiler=exe)
    b = verify(c, r.source + "\n", compiler=exe)
    assert a.passed and a.status == b.status and a.details == b.details
    assert not verify(
        c, r.source + "\nlocal function extra(a,b) return a,b end\nprint(extra(1,2))", compiler=exe
    ).passed


@pytest.mark.parametrize("kind", ["5.1", "5.4", "luajit-v2.1"])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("region", [True, False])
@pytest.mark.parametrize("early_exit", [False, True])
def test_text_verification_tracks_capture_helpers_and_comparison(
    kind: str, enabled: bool, region: bool, early_exit: bool
) -> None:
    exe = OUT / kind / "luajit" if kind.startswith("lua") else ARTIFACTS / "x86_64" / kind / "luac"
    if not exe.is_file():
        pytest.skip("optional compiler")
    src = b"""local action
for k=1,n do local term=Value action=function() return term end term=Replacement end
local u=Modifier
return action, u, First() > Second()"""
    if early_exit:
        src = src.replace(b"term=Value ", b"term=Value if Stop(k) then break end ")
    if region:
        src = b"local ok=First()>Second()\n" + src
    c = load(execute(compiler(exe, True), src)[0])
    result = reconstruct(c, use_patterns=enabled)
    assert result.generated_functions == int(early_exit)
    assert bool(result.pattern_evidence) == (enabled and region)
    a = verify(c, result, compiler=exe)
    b = verify(c, result.source, compiler=exe)
    assert a.passed and a.status == b.status and a.details == b.details


@pytest.mark.parametrize("kind", ["5.1", "lnum32", "lnum64"])
@pytest.mark.parametrize("strip", [True, False])
@pytest.mark.parametrize("sign", ["-", ""])
@pytest.mark.parametrize(
    "fields,helpers", [("1,x=2", 0), ("1,[2]=2", 0), ("[2]=2,take and 1 or 1", 1)]
)
def test_open_flush_offset_preserves_signed_zero(
    kind: str, strip: bool, sign: str, fields: str, helpers: int
) -> None:
    root = ARTIFACTS / "x86_64" / kind if kind == "5.1" else OUT / kind
    if not (root / "luac").exists():
        pytest.skip("optional compiler")
    source = f"local t={{{fields},...}}\nprint(t[1],1/{sign}0.0)".encode()
    command = compiler(root / "luac", strip)
    c = load(execute(command, source)[0])
    result = reconstruct(c)
    assert result.generated_functions == helpers
    engine = [str(root / "lua"), "-"]
    before = execute(engine, source)
    assert before[0] == f"1\t{sign}inf\n".encode()
    assert before == execute(engine, result.source.encode())
    verdict = verify(c, result, compiler=root / "luac")
    assert verdict.passed
    if not helpers:
        assert verdict.status == "exact"


@pytest.mark.parametrize("kind", ["lnum32", "lnum64"])
@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("condition", ["X==Y", "_VERSION>_VERSION"])
def test_forward_label_does_not_change_float_arithmetic(
    kind: str, debug: bool, condition: str
) -> None:
    base = OUT / kind
    if not (base / "luac").exists():
        pytest.skip("optional compiler")
    engine = [str(base / "lua"), "-"]
    # A dead result no longer always needs a jump flag. Keep the original
    # examples and add a live result whose join occupies slot 8. At power
    # 18, adding one is visible to a 64-bit integer but rounds away in a double.
    for n, power, tail in ((7 if debug else 6, 22, ""), (8, 18, "\nreturn q")):
        source = (
            f"local q=a and (b or c) or {condition}\nlocal n={n}.0\n"
            f"print(n^{power}+1==n^{power}){tail}"
        ).encode()
        c = load(execute(compiler(base / "luac", not debug), source)[0])
        expected = execute(engine, source)
        assert expected == (b"true\n", b"")
        for enabled in (False, True):
            result = reconstruct(c, use_patterns=enabled)
            if enabled and tail:
                assert "skip_to = 8.0" in result.source and "skip_to == 8.0" in result.source
                if kind == "lnum64":
                    changed = result.source.replace("skip_to = 8.0", "skip_to = 8")
                    assert execute(engine, changed.encode()) == (b"false\n", b"")
            assert execute(engine, result.source.encode()) == expected
