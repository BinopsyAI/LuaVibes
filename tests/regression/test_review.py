"""Focused behavioral checks found in independent reviews."""

from __future__ import annotations

import pytest
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import decompile, load


def compare(version: str, source: str) -> None:
    base = ARTIFACTS / "x86_64" / version
    vm = [str(base / "lua"), "-"]
    original = source.encode()
    expected = execute(vm, original, seconds=3)
    for strip in (False, True):
        compiler = [str(base / "luac"), *(["-s"] if strip else []), "-o", "-", "-"]
        chunk = load(execute(compiler, original)[0])
        recovered = decompile(chunk)
        binary = execute(compiler, recovered.encode())[0]
        assert execute(vm, binary, seconds=3) == expected, recovered


@pytest.mark.parametrize("version", RELEASES)
def test_stores_after_list_flush(version: str) -> None:
    compare(version, "local t={1,3}; t[1]=4; print(t[1], t[2])")


@pytest.mark.parametrize("version", RELEASES)
def test_assignment_target_begins_with_parenthesis(version: str) -> None:
    compare(version, "local t={}; local x=print; (function() return t end)().x=42; x(t.x)")


def test_goto_is_legal_in_classic_51() -> None:
    compare("5.1", "goto=42; print(goto)")


@pytest.mark.parametrize("version", RELEASES)
def test_helper_cannot_hide_global_in_nested_function(version: str) -> None:
    compare(
        version,
        """
        function append_values() print("original") end
        local function f(...)
            local function g() append_values() end
            local t = {x=1, print(44), flag=print(45), ...}
            append_values()
            g()
            print(t[2])
        end
        f(3,4)
        """,
    )


@pytest.mark.parametrize("version", RELEASES)
def test_reassigned_select_during_table_flush(version: str) -> None:
    compare(
        version,
        """
        select = nil
        local function f(...)
            local t = {x=1, print(44), flag=print(45), ...}
            print(t[2], t[3], t[4])
        end
        f(3,nil,4)
        """,
    )


@pytest.mark.parametrize("version", RELEASES)
def test_no_unused_local_at_parameter_limit(version: str) -> None:
    parameters = ",".join(f"p{i}" for i in range(200))
    compare(version, f"local function f({parameters}) return p0 + 1, p199 end; print(f(2))")


def test_duplicate_global_uses_original_error() -> None:
    compare(
        "5.5",
        """
        global print, pcall, error
        global sample = 5
        error = function() print("replacement") end
        local function f() global sample = 7 end
        print(pcall(f),sample)
        """,
    )


@pytest.mark.parametrize("version", RELEASES)
def test_maximum_upvalues_with_open_table_flush(version: str) -> None:
    count = 60 if version == "5.1" else 255

    def declare(first: int, last: int) -> str:
        names = ",".join(f"v{i}" for i in range(first, last))
        numbers = ",".join(str(i) for i in range(first, last))
        return f"local {names} = {numbers}\n"

    total = "\n".join(f"s = s + v{i}" for i in range(1, count))
    body = f"""
    v0 = function(x) return x end
    local function inner(...)
        local t = {{ v0(7), flag = v0(8), ... }}
        local s = t[2]
        {total}
        return s
    end
    """
    if version == "5.1":
        source = declare(0, count) + body + "print(inner(42))"
    else:
        source = (
            declare(0, 128)
            + "local function middle()\n"
            + declare(128, count)
            + body
            + "return inner end\nprint(middle()(42))"
        )
    compare(version, "select = nil\n" + source)


@pytest.mark.parametrize("version", RELEASES)
@pytest.mark.parametrize("trailing", ("nil", "extra()"))
def test_extra_iterator_expression_and_first_local(version: str, trailing: str) -> None:
    compare(
        version,
        f"""
        local function extra() print("extra") end
        local function iter(state, i)
          if i < 3 then return i + 1 end
        end
        for x in iter, true, 0, {trailing} do
          local snapshot = x
          local function get() return x, snapshot end
          print(get())
        end
        """,
    )


@pytest.mark.parametrize("kind", ["lnum32", "lnum64", "luajit-v2.0", "luajit-v2.1", "luajit-fr1"])
def test_dialect_identifiers_and_numbers(kind: str) -> None:
    from build_dialects import OUT
    from check_dialects import JIT_CASES, LNUM_CASES, check_jit, check_puc

    if not (OUT / kind / "build.json").is_file():
        pytest.skip("Optional dialect compiler is unavailable")
    if kind.startswith("lnum"):
        for source in LNUM_CASES.values():
            assert check_puc(kind, source) == 2
    else:
        for name in ("contextual_goto", "utf8_global", "byte_global", "reassigned_select"):
            assert check_jit(kind, JIT_CASES[name]) == 2


@pytest.mark.parametrize("version", [*RELEASES, "lnum32", "lnum64"])
@pytest.mark.parametrize("case", ["arithmetic", "all", "table", "skip"])
def test_full_parameter_frame_reuses_storage(version: str, case: str) -> None:
    from build_dialects import OUT

    base = OUT / version if version.startswith("lnum") else ARTIFACTS / "x86_64" / version
    if not (base / "luac").is_file():
        pytest.skip("optional compiler")
    count = 199 if case in ("table", "skip") else 200
    names = [f"p{i}" for i in range(count)]
    arguments = ",".join(str(i + 1) for i in range(count))
    prefix = "Unit=9 Weight=7 function F() return 4,5 end\n"
    body = "return Unit + Weight, p199"
    suffix = f"print(f({arguments}))"
    if case == "all":
        # No unused formal can hold the spill table. The last value must
        # remain accessible even when several unmergeable slots survive.
        prefix += "function observe(n) if n == 200 then print(n) end end\nT={11,12}\n"
        body = "\n".join(f"observe({p})" for p in names) + "\nreturn T[1]+T[2],p199"
    elif case == "table":
        body = "return {1, x=2, F()}"
        suffix = f"local t=f({arguments}) print(t[1],t[2],t[3],t.x)"
    elif case == "skip":
        prefix += "A=1 B=nil C=81 D=7 E=5\n"
        body = "return (A or B) and (C or D) or E"
    source = (prefix + f"local function f({','.join(names)})\n{body}\nend\n" + suffix).encode()
    engine = [str(base / "lua"), "-"]
    output = execute(engine, source)
    if case == "all":
        assert output[0] == b"200\n23\t200\n"
    for strip in (False, True):
        compiler = [str(base / "luac"), *(["-s"] if strip else []), "-o", "-", "-"]
        c = load(execute(compiler, source)[0])
        for active in (True, False):
            result = decompile(c, use_patterns=active)
            built = execute(compiler, result.encode())[0]
            assert execute(engine, built) == output


@pytest.mark.parametrize("kind", [*RELEASES, "luajit-v2.0", "luajit-v2.1"])
def test_numeric_loop_at_limit(kind: str) -> None:
    from build_dialects import OUT

    jit = kind.startswith("lua")
    base = OUT / kind if jit else ARTIFACTS / "x86_64" / kind
    if not (base / ("luajit" if jit else "luac")).is_file():
        pytest.skip("optional compiler")
    count = 197 if kind == "5.5" else 196
    names = ",".join(f"arg{i}" for i in range(count))
    src = f"local function f({names}) for i=1,2 do print(i) end end f()"
    if jit:
        for strip in ("true", "false"):
            cmd = [str(base / "luajit"), "-joff"]
            driver = (
                'local f=assert(loadstring(io.read("*a")));io.write(string.dump(f,' + strip + "))"
            )
            c = load(execute([*cmd, "-e", driver], src.encode())[0])
            assert execute([*cmd, "-"], decompile(c).encode()) == (b"1\n2\n", b"")
    else:
        compare(kind, src)


def test_unnamed_vararg_at_limit() -> None:
    params = ",".join(f"p{i}" for i in range(199))
    compare(
        "5.5",
        f"local function f({params},...) return {{1,x=4,...}} end local t=f() print(t[1],t.x)",
    )
