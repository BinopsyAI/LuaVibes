"""Structural verification must distinguish observable call and return protocols."""

from __future__ import annotations

import pytest
from pattern_compilers import Compiler, native_compilers

from luavibes import compare_chunks, reconstruct, verify

PRODUCERS = [
    c
    for c in native_compilers()
    if (
        c.release
        in (
            "5.0.3",
            "5.1.5",
            "5.2.4",
            "5.3.6",
            "5.4.9",
            "5.5.1",
            "lnum32",
            "lnum64",
            "luajit-v2.0",
            "luajit-v2.1",
        )
        and c.mode == "strip"
    )
    or (c.revision in (1, 7, 8, 13, 14) and c.mode == "O1g0c0")
]


def checked(c: Compiler) -> None:
    try:
        c.provenance()
    except (OSError, ValueError) as exc:
        pytest.skip(f"optional compiler unavailable {exc}")


@pytest.mark.parametrize("c", PRODUCERS, ids=lambda c: c.name)
def test_iterator_and_return_loss(c: Compiler) -> None:
    checked(c)
    pairs = [
        ("for k in iter do end", "local fn=iter"),
        ("if x then return end return x", "return x"),
        ("return nil,F()", "return F()"),
        ("return nil,nil,F()", "return nil,F()"),
    ]
    if c.version != "5.0":
        pairs.append(("return nil,...", "return ..."))
    for original, altered in pairs:
        raw = c.compile(original)
        check = compare_chunks(raw, c.compile(altered))
        assert not check.passed, (c.name, original, check)
        assert compare_chunks(raw, c.compile(reconstruct(raw).source)).passed


@pytest.mark.parametrize("revision", [7, 8, 13, 14])
def test_template_or_extended_literal_changes(revision: int) -> None:
    c = next(c for c in PRODUCERS if c.revision == revision)
    checked(c)
    examples = [
        ("return {a=1}", "return {a=2}"),
        ("return {unit='hello'}", "return {unit='goodbye'}"),
        ("return {a=1}", "return {b=1}"),
    ]
    if revision == 8:
        examples.append(("return 1i", "return 2i"))
    for original, altered in examples:
        raw = c.compile(original)
        assert not compare_chunks(raw, c.compile(altered)).passed
        assert not verify(raw, altered, prefer_exact=True).passed
    source = c.compile("return {a=1,b=2}")
    assert compare_chunks(source, c.compile(reconstruct(source).source)).passed


@pytest.mark.parametrize("build", ["luajit-v2.0", "luajit-v2.1"])
@pytest.mark.parametrize(
    "text",
    [
        "if nil then return 1 end",
        "if false then A=B+C end return 32",
        "if false then return x+1 else return x end",
        "if false then f() end return 32",
        "local q=a and (b or c) or d return q",
    ],
)
def test_dead_arms_and_forward_skips(build: str, text: str) -> None:
    c = Compiler("luajit", build, "strip")
    checked(c)
    raw = c.compile(text)
    recovered = reconstruct(raw)
    assert compare_chunks(raw, c.compile(recovered.source)).passed


@pytest.mark.parametrize("c", PRODUCERS, ids=lambda c: c.name)
def test_aligned_function_calls_and_argument_counts(c: Compiler) -> None:
    checked(c)
    pairs = [
        ("return F(nil)", "return F()"),
        ("return F(G())", "return F((G()))"),
        ("return F(nil,G())", "return F(G())"),
        (
            "local a=f; local function g() f() end return g",
            "f(); local function g() local a=f end return g",
        ),
    ]
    if c.version != "5.0":
        pairs.append(("return F(...)", "return F((...))"))
    for source, altered in pairs:
        original = c.compile(source)
        result = compare_chunks(original, c.compile(altered))
        assert result.status == "mismatch", (c.name, source, result)
        assert "call" in result.message
        assert compare_chunks(original, c.compile(reconstruct(original).source)).passed


@pytest.mark.parametrize("revision", [7, 8, 13, 14])
def test_luau_initialized_fields_survive_optimization_changes(revision: int) -> None:
    compiler = next(c for c in PRODUCERS if c.revision == revision)
    checked(compiler)
    plain = next(c for c in native_compilers() if c.revision == revision and c.mode == "O0g0c0")
    examples = [
        ("return {a=3,b=9}", "return {a=9,b=3}"),
        ('return {a="yes"},"yes"', 'return {a="no"},"yes"'),
        ("return {a=true,b=false}", "return {a=false,b=true}"),
        ("return {a=3},{a=9}", "return {a=9},{a=3}"),
        ("return {a=3},{}", "return {a=6},3"),
    ]
    if revision == 8:
        examples.append(("return {a=1i,b=2i}", "return {a=2i,b=1i}"))
    for source, changed in examples:
        original = compiler.compile(source)
        assert compare_chunks(original, plain.compile(source)).passed
        assert not compare_chunks(original, plain.compile(changed)).passed
        assert not verify(original, changed, prefer_exact=True).passed
        assert verify(original, reconstruct(original)).passed


@pytest.mark.parametrize("revision", [7, 8, 14])
def test_luau_call_and_field_checks_allow_capture_helpers(revision: int) -> None:
    compiler = next(c for c in PRODUCERS if c.revision == revision)
    checked(compiler)
    raw = compiler.compile("local a,b=...;return function(x) return a({key=3, value=x},b) end")
    recovered = reconstruct(raw)
    assert recovered.generated_functions
    assert verify(raw, recovered).passed


@pytest.mark.parametrize("source", ["return {a=3},1i,2i", "return F({a=3},1i,2i)"])
def test_luau_integer_slots_with_different_constructor_layouts(source: str) -> None:
    plain = next(c for c in native_compilers() if c.revision == 8 and c.mode == "O0g0c0")
    optimized = next(c for c in PRODUCERS if c.revision == 8)
    checked(plain)
    original = plain.compile(source)
    changed = source.replace("1i,2i", "2i,1i")
    assert compare_chunks(original, optimized.compile(source)).passed
    assert not compare_chunks(original, optimized.compile(changed)).passed
    assert not verify(original, changed).passed


@pytest.mark.parametrize("revision", [1, 7, 8, 13, 14])
def test_captured_table_field_ownership_across_reloads(revision: int) -> None:
    compiler = next(c for c in PRODUCERS if c.revision == revision)
    checked(compiler)
    source = compiler.compile("local item={} item.width=25 item.height=12 return item")
    reload = "local cell={} cell[1]={} cell[1].width=25 cell[1].height=12 return cell[1]"
    assert compare_chunks(source, compiler.compile(reload)).passed
    swapped = reload.replace("width=25", "width=12").replace("height=12", "height=25")
    assert not compare_chunks(source, compiler.compile(swapped)).passed
    assert not verify(source, swapped, prefer_exact=True).passed


@pytest.mark.parametrize("revision", [1, 7, 8, 13, 14])
def test_luau_field_writes_with_unresolved_receivers(revision: int) -> None:
    compiler = next(c for c in PRODUCERS if c.revision == revision)
    checked(compiler)
    for prefix in ("local item=...", "local cell={{}} touch(cell) local item=cell[1]"):
        text = prefix + " item.width=25 item.height=12 return item"
        source = compiler.compile(text)
        altered = text.replace("width=25", "width=12").replace("height=12", "height=25")
        assert verify(source, reconstruct(source)).passed
        assert not compare_chunks(source, compiler.compile(altered)).passed
        assert not verify(source, altered, prefer_exact=True).passed


@pytest.mark.parametrize("revision", [1, 7, 8, 13, 14])
def test_luau_field_temporaries_reused_as_capture_slots(revision: int) -> None:
    plain = next(c for c in native_compilers() if c.revision == revision and c.mode == "O0g0c0")
    checked(plain)
    for receiver, update in (("{}", ""), ("...", "b={}")):
        source = plain.compile(
            f"local item={receiver} local w,h=25,12 item.width=w item.height=h "
            f"local b=... local t=function() return b end {update} return item,t"
        )
        # At O1 the compiler reuses a previous field-value register for b.
        assert verify(source, reconstruct(source)).passed


@pytest.mark.parametrize("revision", [1, 7, 8, 13, 14])
def test_luau_literal_and_receiver_reloaded_through_capture_cells(revision: int) -> None:
    compiler = next(c for c in PRODUCERS if c.revision == revision)
    checked(compiler)
    text = (
        "local f do local a,b=25,12 local item={} item.width=a item.height=b "
        "f=function() a,b=b,a return item.width,item.height end item=item end print(f())"
    )
    source = compiler.compile(text)
    recovered = reconstruct(source)
    assert recovered.generated_functions
    assert verify(source, recovered).passed
    reload = (
        "local w,h,t={},{},{} w[1]=25 h[1]=12 t[1]={} local alias=t "
        "alias[1].width=w[1] t[1].height=h[1] return t[1]"
    )
    original = compiler.compile("return {width=25,height=12}")
    assert compare_chunks(original, compiler.compile(reload)).passed
    swapped = reload.replace("w[1]=25 h[1]=12", "w[1]=12 h[1]=25")
    assert not compare_chunks(original, compiler.compile(swapped)).passed


@pytest.mark.parametrize("revision", [1, 7, 8, 13, 14])
def test_luau_mutated_capture_does_not_change_a_saved_copy(revision: int) -> None:
    compiler = next(c for c in PRODUCERS if c.revision == revision)
    checked(compiler)
    source = (
        "local v=25 local old=v local function swap() v=12 end swap() "
        "local t={} t.before=old t.after=v return t,v"
    )
    changed = source.replace("t.after=v", "t.after=12")
    assert compare_chunks(compiler.compile(source), compiler.compile(changed)).passed
    receiver = (
        "local item={} local old=item local other={} local function swap() item=other end "
        "swap() item.width=25 old.height=12 return old,other"
    )
    equivalent = receiver.replace("item.width", "other.width")
    assert compare_chunks(compiler.compile(receiver), compiler.compile(equivalent)).passed
    aliases = "local a={} local b={} local saved=a a=b saved.x=25 a.x=12 return saved,b"
    swapped = aliases.replace("saved.x=25 a.x=12", "saved.x=12 a.x=25")
    assert not compare_chunks(compiler.compile(aliases), compiler.compile(swapped)).passed


@pytest.mark.parametrize("revision", [1, 7, 8, 13, 14])
def test_luau_inlined_cell_and_mutable_alias(revision: int) -> None:
    compiler = next(c for c in PRODUCERS if c.revision == revision)
    checked(compiler)
    # An inlined cell is allocated after the enclosing constructor.
    for initializer in ("local c={} c[1]=25", "local c={25}"):
        source = compiler.compile(initializer + " local t={} t.width=c[1] t.height=12 return t")
        assert verify(source, reconstruct(source)).passed
    prefix = "local c={25} local alias=c alias[1]=12 local t={} "
    original = compiler.compile(prefix + "t.width=c[1] return t")
    assert compare_chunks(original, compiler.compile(prefix + "t.width=12 return t")).passed
    assert not compare_chunks(original, compiler.compile(prefix + "t.width=25 return t")).passed
    prefix = "local c={} c[1]=25 local function update() c[1]=12 end update() local t={} "
    original = compiler.compile(prefix + "t.width=c[1] return t")
    assert compare_chunks(original, compiler.compile(prefix + "t.width=12 return t")).passed


@pytest.mark.parametrize("revision", [7, 8, 13, 14])
def test_luau_vector_field_retry_requires_matching_keys(revision: int) -> None:
    optimized = next(c for c in native_compilers() if c.revision == revision and c.mode == "O2g0c0")
    checked(optimized)
    for receiver in ("{}", "..."):
        source = optimized.compile(
            f"local t={receiver} t.left=vector.create(2,0,4) t.right=vector.create(5,1,8) return t"
        )
        assert verify(source, reconstruct(source)).passed
        altered = (
            f"local t={receiver} t.left=vector.create(5,1,8) t.right=vector.create(2,0,4) return t"
        )
        assert not verify(source, altered, prefer_exact=True).passed


@pytest.mark.parametrize("build", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
@pytest.mark.parametrize("debug", ["debug", "strip"])
def test_dead_tail_in_nested_arm_has_external_target(build: str, debug: str) -> None:
    c = Compiler("luajit", build, debug)
    checked(c)
    for source in (
        "if flag and false then print(#items) end return flag",
        "if flag then if nil then return #items end end print(42)",
        "if flag == 'yes' and false then if x then return end print(#x) end return flag",
    ):
        raw = c.compile(source)
        recovered = reconstruct(raw)
        assert compare_chunks(raw, c.compile(recovered.source)).passed
        assert recovered.source_map and len(recovered.source_map["lines"]) == len(
            recovered.source.splitlines()
        )


@pytest.mark.parametrize("revision", [1, 7, 8, 13, 14])
def test_luau_capture_cell_recovers_fresh_writes_after_a_join(revision: int) -> None:
    compiler = next(c for c in PRODUCERS if c.revision == revision)
    checked(compiler)
    plain = compiler.compile("local t={} observe() t.width=25 t.height=12 return t")
    for init in ("local cell={}", "local cell={} if flag then cell={} end"):
        text = (
            init + " local t={} observe() cell[1]=25 t.width=cell[1] "
            "cell[1]=12 t.height=cell[1] return t"
        )
        assert compare_chunks(plain, compiler.compile(text)).passed
        swapped = text.replace("width=", "w=").replace("height=", "width=").replace("w=", "height=")
        assert not compare_chunks(plain, compiler.compile(swapped)).passed


@pytest.mark.parametrize("revision", [7, 13, 14])
def test_luau_cell_does_not_keep_stale_data_after_a_call(revision: int) -> None:
    from luavibes.luau.lower import IR_TABLE, lower
    from luavibes.verify import _facts

    compiler = next(c for c in PRODUCERS if c.revision == revision)
    checked(compiler)
    for prefix in (
        "local cell={} cell[1]=25 observe(cell)",
        "local cell={} local other=cell observe(other) cell[1]=25",
        "local cell={} if flag then cell=External end cell[1]=25",
    ):
        c = lower(compiler.compile(prefix + " local t={} t.width=cell[1] return t"))
        assert not _facts(c, c.main, IR_TABLE).field_writes


@pytest.mark.parametrize("c", PRODUCERS, ids=lambda c: c.name)
def test_shifted_or_closed_constructor_tail(c: Compiler) -> None:
    checked(c)
    for width in (1, 31, 32, 33, 49, 50, 51):
        prefix = "return {First()," + "2," * (width - 1) + "tag=2,"
        original = c.compile(prefix + "Last()}")
        for suffix in ("(Last())}", "nil,Last()}"):
            changed = compare_chunks(original, c.compile(prefix + suffix))
            assert not changed.passed
            assert changed.details["open_list_conflict"] is True
        result = reconstruct(original)
        rebuilt = c.compile(result.source)
        assert compare_chunks(
            original,
            rebuilt,
            generated_functions=result.generated_functions,
            rebuilt_paths=result.rebuilt_paths,
        ).passed


@pytest.mark.parametrize("revision", range(1, 15))
def test_luau_delayed_lookup_preserves_argument_width_and_vararg_origin(revision: int) -> None:
    from luavibes import listing

    compilers = [
        c for c in native_compilers() if c.revision == revision and c.mode.endswith("g0c0")
    ]
    assert compilers
    for c in compilers:
        checked(c)
        prefix = "local t=Make() return "
        call = c.compile(prefix + "t:step(Arg())")
        wider = c.compile(prefix + "t:step(t, Arg())")
        direct = c.compile(prefix + "t.step(t, Arg())")
        assert not compare_chunks(call, wider).passed
        assert compare_chunks(call, direct).passed
        small = c.compile("return math.max(1,...)")
        large = c.compile("return math.max(1,1,...)")
        assert not compare_chunks(small, large).passed
        original = c.compile("return function(t,...) return t:read(...) end")
        extra = listing(original)["functions"][1]["instructions"]
        start = next(r["pc"] for r in extra if r["name"] == "GETVARARGS")
        result = reconstruct(original)
        assert result.source_map
        returns = [
            line
            for line in result.source_map["lines"]
            if line["function"] == "main.0" and line["kind"] == "return"
        ]
        assert len(returns) == 1 and returns[0]["start_pc"] <= start <= returns[0]["end_pc"]
        loop = c.compile("local t=Build() while ok do t:step({One(),tag=2,Last()}) end")
        assert compare_chunks(loop, c.compile(reconstruct(loop).source)).status == "exact"


@pytest.mark.parametrize("c", PRODUCERS, ids=lambda c: c.name)
def test_multivalue_arity_and_emitted_table_unpack(c: Compiler) -> None:
    checked(c)
    for expr in ["Read()"] if c.version == "5.0" else ["Read()", "..."]:
        stmt = "local a,b=" + expr + " return a,b"
        raw = c.compile(stmt)
        changed = c.compile("local a,b=(" + expr + ") return a,b")
        conflict = compare_chunks(raw, changed)
        assert not conflict.passed and conflict.details["fixed_result_conflict"]
        assert not compare_chunks(changed, raw).passed
        for size in (64, 65, 73):
            variables = ",".join(f"r{i}" for i in range(size))
            original = c.compile(f"local {variables}={expr} return r1,r{size - 1}")
            recovered = reconstruct(original)
            restored = c.compile(recovered.source)
            assert compare_chunks(original, restored).passed
            if size > 64:
                wrong = c.compile(f"local t={{{expr}}} return t[2],t[1]")
                assert not compare_chunks(original, wrong).passed


@pytest.mark.parametrize("c", PRODUCERS, ids=lambda c: c.name)
def test_producer_count_swaps_and_rewritten_packs(c: Compiler) -> None:
    checked(c)
    for other in ("G()", "G(1)"):
        pairs = [
            (
                f"local a,b=F() local c,d,e={other} return a,b,c,d,e",
                f"local a,b,c=F() local d,e={other} return a,b,c,d,e",
            ),
            (
                f"local a,b=F() local c={other} return a,b,c",
                f"local a,b=(F()) local c,d={other} return a,b,c",
            ),
            ("return {F()},{nil," + other + "}", "return {nil,F()},{" + other + "}"),
        ]
        for before, after in pairs:
            result = compare_chunks(c.compile(before), c.compile(after))
            assert not result.passed, (before, after)
    source = "local " + ",".join(f"v{k}" for k in range(65)) + "=F() return v0,v64"
    original = c.compile(source)
    recovered = reconstruct(original).source
    assert "local results = {F()}" in recovered
    for change in ("results[1]=nil", "local alias=results alias[1]=nil", "results={}"):
        altered = recovered.replace("local results = {F()}", "local results = {F()}\n  " + change)
        assert not compare_chunks(original, c.compile(altered)).passed
