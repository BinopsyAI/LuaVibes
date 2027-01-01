import pytest

from luavibes import decompile, load

# Import the selected recovery package before compiler tools adjust sys.path.
# isort: split
from pattern_compilers import Compiler


@pytest.fixture(scope="module")
def compiler() -> Compiler:
    writer = Compiler("luajit", "luajit-2.0-2024-01-fr1", "strip")
    writer.provenance()
    return writer


def roundtrip(compiler: Compiler, source: str) -> str:
    original = compiler.dump(source)
    recovered = decompile(load(original), use_patterns=False)
    assert compiler.dump(recovered) == original, recovered
    return recovered


def test_unobserved_lookup_reuses_a_closed_slot(compiler: Compiler) -> None:
    rendered = roundtrip(
        compiler,
        """
        local t = ...
        do
            local x = 1
            t.old = function() return x, t end
        end
        t.b = t.a
        local r = 2
        t.c = function() return r end
        return t
    """,
    )
    assert "r0.b = r0.a\nlocal r1 = 2" in rendered


def test_lookup_assignment_to_an_open_capture_stays_explicit(compiler: Compiler) -> None:
    rendered = roundtrip(
        compiler,
        """
        local t = ...
        local v = 0
        t.old = function() return v, t end
        v = t.a
        t.b = v
        return t
    """,
    )
    assert "r1 = r0.a\nr0.b = r1" in rendered


def test_table_initializer_reuses_a_closed_slot(compiler: Compiler) -> None:
    rendered = roundtrip(
        compiler,
        """
        local t = ...
        do
            local x = 1
            t.old = function() return x end
        end
        local r = {b = function() return t end}
        publish(r)
        r.c = function() return r end
        return r
    """,
    )
    assert "local r1 = {b = function()" in rendered
    assert "publish(r1)\nr1.c = function()" in rendered


def test_table_mutation_capturing_the_published_binding_stays_explicit(compiler: Compiler) -> None:
    rendered = roundtrip(
        compiler,
        """
        local t = ...
        do
            local x = 1
            t.old = function() return x end
        end
        local r = {a = 1}
        r.b = function() return r end
        return r
    """,
    )
    assert "local r1 = {a = 1}\nr1.b = function()" in rendered


INTERN_KEYS = """
    local t = ...
    t.a = 1
    t.b = 1
    t.c = 1
"""


def test_constructor_crosses_a_run_of_previously_interned_field_names(compiler: Compiler) -> None:
    rendered = roundtrip(
        compiler,
        INTERN_KEYS
        + """
        local r = {
            a = function() end,
            b = function() end,
            c = function() end,
            brandnew = function() end,
        }
        return r
    """,
    )
    assert "return {\n  a = function()" in rendered
    assert "\n  b = function()" in rendered
    assert "\n  c = function()" in rendered
    assert "\n  brandnew = function()" in rendered


def test_already_interned_fields_stay_explicit_after_escape(compiler: Compiler) -> None:
    rendered = roundtrip(
        compiler,
        INTERN_KEYS
        + """
        local r = {a = function() end, b = function() end}
        publish(r)
        r.c = function() end
        r.brandnew = function() end
        return r
    """,
    )
    assert "publish(r1)\nr1.c = function()\nend\nr1.brandnew = function()" in rendered


def test_fresh_assignment_key_ends_constructor_evidence(compiler: Compiler) -> None:
    rendered = roundtrip(
        compiler,
        INTERN_KEYS
        + """
        local r = {a = function() end}
        r.b = function() end
        r.c = function() end
        r.brandnew = function() end
        return r
    """,
    )
    assert "local r1 = {a = function()\nend}\nr1.b = function()" in rendered
    assert "\nr1.c = function()\nend\nr1.brandnew = function()" in rendered
