"""Portable compiler outputs for method order and constructor result counts."""

from __future__ import annotations

import pytest

from luadec import decompile, listing, load, load_luau, reconstruct
from luadec.decompiler.ast import Expr
from luadec.decompiler.jit_tables import positional


@pytest.mark.parametrize("kind", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
def test_saved_receiver_and_native_range(pattern_bytes: dict[str, bytes], kind: str) -> None:
    chunk = load(pattern_bytes[f"method-{kind}"])
    native = listing(chunk)["functions"][0]["instructions"]
    assert [i["name"] for i in native].count("MOV") == 2
    assert [i["name"] for i in native].count("TGETS") == 2
    for enabled in (True, False):
        result = reconstruct(chunk, use_patterns=enabled)
        assert result.source == "return Build():render(Input()):finish(...)"
        assert result.source_map
        (row,) = result.source_map["lines"]
        assert row["start_pc"] == 1 and row["pc"] == row["end_pc"] == len(native)
        assert row["offset"] == native[-1]["offset"]
    assert listing(chunk)["functions"][0]["instructions"] == native


def test_explicit_receiver_is_read_after_lookup(pattern_bytes: dict[str, bytes]) -> None:
    chunk = load(pattern_bytes["explicit-receiver"])
    assert decompile(chunk) == "local r0 = ...\nreturn r0.render(r0, ...)"


@pytest.mark.parametrize(
    "key,fields",
    [
        ("mixed-50", "First(), tag = 2, Last()"),
        ("mixed-51", "First(), tag = 2, Last()"),
        ("mixed-54", "First(), tag = 2, Last()"),
        ("mixed-luau", "First(), tag = 2, Last()"),
        ("mixed-jit", "First(), tag = 2, Last()"),
        ("open-jit", "nil, First(), 7, Next(), ..."),
        ("closed-jit", "First(), (Last())"),
    ],
)
def test_ordered_list_and_named_fields(
    pattern_bytes: dict[str, bytes], key: str, fields: str
) -> None:
    chunk = (load_luau if key == "mixed-luau" else load)(pattern_bytes[key])
    result = reconstruct(chunk)
    assert result.source == "return {" + fields + "}"
    assert not result.generated_functions
    assert result.source_map
    (row,) = result.source_map["lines"]
    assert row["start_pc"] <= row["pc"] == row["end_pc"]
    assert not any(d.code == "standard-helper" for d in result.diagnostics)


def test_no_speculative_padding_or_reversed_dynamic_keys() -> None:
    assert positional(Expr("table"), offset=2**48) is None
    fields = tuple(
        Expr(
            "pair",
            args=(Expr("literal", key), Expr("call", args=(Expr("name", value),))),
            pc=i,
        )
        for i, (key, value) in enumerate((("2", "First"), ("1", "Last")))
    )
    assert positional(Expr("table", args=fields), offset=2) is None
