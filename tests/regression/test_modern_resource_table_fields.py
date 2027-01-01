"""Exact reconstruction of table stores near to-be-closed locals."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(
    params=((version, mode) for version in ("5.4.8", "5.5.0") for mode in ("debug", "strip")),
    ids=lambda settings: "-".join(settings),
)
def compiler(request: pytest.FixtureRequest) -> Compiler:
    version, mode = request.param
    return Compiler("target", version, mode)


def recover(compiler: Compiler, source: str) -> str:
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True).source
    report = compare_chunks(original, compiler.compile(recovered))
    assert report.status == "exact", (recovered, report.details)
    return recovered


BODY = """
local builder, target = ...
return function()
    local resource {attribute} = builder.start()
    {stores}
    resource:visit("one", "two", function(value)
        target.data[value] = value
    end)
end
"""


@pytest.mark.parametrize(
    ("attribute", "stores"),
    (
        ("<close>", "target.data = {}"),
        ("<close>", "target.data = {1, 2}"),
        ("<close>", "target.data = {left = 1, right = 2}"),
        ("<close>", "target.data, target.more, target.last = {}, {1}, {tag = 2}"),
        ("", "target.data = {}"),
        ("", "target.data, target.more = {}, {}"),
        ("<close>", "local saved = {}; target.data = saved"),
        ("<close>", "local first, second = {}, {}; target.more = second; target.data = first"),
    ),
)
def test_table_store_windows(compiler: Compiler, attribute: str, stores: str) -> None:
    recover(compiler, BODY.format(attribute=attribute, stores=stores))


def test_store_before_resource_return(compiler: Compiler) -> None:
    recover(
        compiler,
        """
        local builder, target = ...
        return function()
            local resource <close> = builder.start()
            target.data = {}
            return resource
        end
        """,
    )


def test_scoped_saved_constructor_keeps_constant_order(compiler: Compiler) -> None:
    recover(
        compiler,
        BODY.format(
            attribute="<close>", stores='do local saved = {tag = "value"}; target.data = saved end'
        ),
    )


def test_reverse_stores_and_close_order(compiler: Compiler) -> None:
    source = """
    local builder, target = ...
    return function()
        local outer <close> = builder.start("outer")
        local inner <close> = builder.start("inner")
        local alias = inner
        target.data, target.extra = {}, {1}
        alias:visit("entry", "value", function(key, value)
            target.data[key] = value
        end)
        return alias
    end, function(next_target)
        target = next_target
    end
    """
    recovered = recover(compiler, source)
    harness = """
    local resource_names = {}
    local log = {}
    local function add(entry) log[#log + 1] = entry end
    local replace_target
    local replacement = setmetatable({}, {
        __newindex = function(self, key, value)
            add("store replacement " .. key)
            rawset(self, key, value)
        end
    })
    local target = setmetatable({}, {
        __newindex = function(self, key, value)
            add("store " .. key)
            rawset(self, key, value)
            replace_target(replacement)
        end
    })
    local builder = {}
    builder.start = function(name)
        local value = {}
        resource_names[name] = value
        function value:visit(key, item, use)
            assert(self == resource_names.inner)
            add("visit " .. key)
            use(key, item)
        end
        return setmetatable(value, {
            __close = function(self)
                assert(self == resource_names[name])
                assert(replacement.data.entry == "value" and target.extra[1] == 1)
                add("close " .. name)
            end
        })
    end
    local action, replace = (function(...)
    %s
    end)(builder, target)
    replace_target = replace
    assert(action() == resource_names.inner)
    print(table.concat(log, ", "))
    """
    expected = b"store extra, store replacement data, visit entry, close inner, close outer\n"
    for text in (source, recovered):
        assert execute(runtime(compiler), (harness % text).encode()) == (expected, b"")
