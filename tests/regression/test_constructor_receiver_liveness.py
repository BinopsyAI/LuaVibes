"""Compiler round trips for temporary upvalue table receivers."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from pattern_compilers import Compiler
from targets import ARTIFACTS

from luavibes import compare_chunks, load, reconstruct


def _round_trip(version: str, source: str, *, use_patterns: bool = True) -> None:
    if version.startswith("luajit-"):
        path = OUT / version / "luajit"
        compiler = Compiler("luajit", version, "strip")
    else:
        path = ARTIFACTS / "x86_64" / version / "luac"
        compiler = Compiler("target", version, "strip")
    if not path.is_file():
        pytest.skip(f"local {version} compiler unavailable")
    original = load(compiler.dump(source))
    recovered = reconstruct(original, use_patterns=use_patterns).source
    report = compare_chunks(original, load(compiler.dump(recovered)))
    assert report.status == "exact", (recovered, report)


@pytest.mark.parametrize("version", ["5.4", "5.5"])
@pytest.mark.parametrize("use_patterns", [True, False])
@pytest.mark.parametrize("callee", ["view", "view.control"])
def test_index_store_reuses_constructor_receiver_slot(
    version: str, use_patterns: bool, callee: str
) -> None:
    _round_trip(
        version,
        f"""
        local container = ...
        return function(view, key, first, second)
          container[key] = {{first, second}}
          if view.control then {callee}:refresh(key) end
        end
        """,
        use_patterns=use_patterns,
    )


@pytest.mark.parametrize("version", ["luajit-v2.0", "luajit-v2.1"])
@pytest.mark.parametrize("use_patterns", [True, False])
def test_field_store_reuses_nested_constructor_receiver_slot(
    version: str, use_patterns: bool
) -> None:
    _round_trip(
        version,
        """
        local container, config = ...
        return function(view)
          container.display = {label = {"left", "right"}}
          if view:refresh(view.x, view.y, config.name) ~= "label" then return end
        end
        """,
        use_patterns=use_patterns,
    )


@pytest.mark.parametrize("version", ["5.4", "5.5"])
def test_index_lookup_and_delete_read_upvalues_at_each_access(version: str) -> None:
    _round_trip(
        version,
        """
        local container, key, previous = ...
        return function()
          if container[key] == previous then
            container[key] = nil
            report(previous)
          end
        end
        """,
    )


def test_constructor_receiver_keeps_a_captured_binding() -> None:
    _round_trip(
        "5.4",
        """
        local container = ...
        return function(view, key, first, second)
          local saved = container
          saved[key] = {first, second}
          if view.control then view.control:refresh(key) end
          return function() return saved end
        end
        """,
    )


def test_constructor_receiver_keeps_a_binding_overwritten_after_the_store() -> None:
    _round_trip(
        "5.4",
        """
        local container = ...
        return function(view, key, first, second)
          local saved = container
          saved[key] = {first, second}
          saved = view.control
          if saved then view.control:refresh(key) end
        end
        """,
    )


@pytest.mark.parametrize("version", ["5.4", "luajit-v2.1"])
def test_constructor_lookup_keeps_receiver_saved_before_metatable_rebinding(version: str) -> None:
    _round_trip(
        version,
        """
        local container = {}
        local items = setmetatable({}, {__index = function()
          container = {}
          return "replacement"
        end})
        return function(view)
          local saved = container
          saved.display = {items.title}
          if view.control then view.control:refresh() end
        end
        """,
    )
