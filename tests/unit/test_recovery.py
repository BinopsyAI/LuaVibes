"""Verify line origins and digest-bound debug imports without running a Lua VM."""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from dataclasses import replace
from pathlib import Path

import pytest

from luavibes import (
    LuaError,
    ReconstructionError,
    apply_symbols,
    compare_chunks,
    decompile,
    listing,
    load,
    reconstruct,
    scan,
    symbol_map,
)
from luavibes.comparison import changes
from luavibes.jit.reader import JitPrototype, Table

CORPUS = Path(__file__).resolve().parents[1] / "fixtures"
PAIRS = [
    f.relative_to(CORPUS)
    for subdir in ("chunks", "dialects")
    for f in sorted((CORPUS / subdir).glob("*-strip.luac"))
]


@pytest.mark.parametrize("path", PAIRS, ids=str)
def test_import_matches_debug_and_preserves_input(path: Path) -> None:
    binary = (CORPUS / path).read_bytes()
    prefix = b"prefix\0\0\0"
    stripped = load(prefix + binary + b"suffix", len(prefix))
    original = copy.deepcopy(stripped)
    debug = load(CORPUS / str(path).replace("-strip", "-debug"))
    assert stripped.sha256 == hashlib.sha256(binary).hexdigest()
    data = json.loads(json.dumps(symbol_map(stripped, debug)))
    for donor in (debug, data):
        assisted = apply_symbols(stripped, donor)
        assert stripped == original and stripped.stripped
        assert assisted.symbols and assisted.symbols.line_functions
        assert assisted.stripped and assisted.offset == len(prefix)
        assert decompile(assisted) == decompile(debug)
        assert compare_chunks(stripped, assisted).status == "exact"
        mapped = reconstruct(assisted, annotate=True)
        assert mapped.source_map and mapped.source == decompile(assisted, annotate=True)
        rows = mapped.source_map["lines"]
        assert len(rows) == len(mapped.source.split("\n"))
        assert (
            mapped.source_map["source_sha256"]
            == hashlib.sha256((mapped.source + "\n").encode()).hexdigest()
        )
        native = {
            function["path"]: function["instructions"]
            for function in listing(assisted)["functions"]
        }
        expected = {(name, op["pc"]) for name, ops in native.items() for op in ops}
        annotations = set()
        for n, r in enumerate(rows, 1):
            assert r["generated_line"] == n and r["function"] in native
            if r["pc"] is None:
                assert r["offset"] is r["source_line"] is r["start_pc"] is None
                continue
            op = native[r["function"]][r["pc"] - 1]
            assert op["offset"] == r["offset"]
            assert r["start_pc"] <= r["pc"] <= r["end_pc"] <= len(native[r["function"]])
            assert r["source_line"] == (op["line"] or None)
            if r["source_line"]:
                assert r["line_origin"] == "symbols"
            if r["kind"] == "annotation":
                annotations.add((r["function"], r["pc"]))
        assert annotations == expected


def test_embedded_digest_and_unsupported_symbol_edits() -> None:
    raw = (CORPUS / "chunks/x86-5.3-strip.luac").read_bytes()
    target = next(scan(b"container" + raw + b"padding")).chunk
    assert target.sha256 == hashlib.sha256(raw).hexdigest()
    donor = load(CORPUS / "chunks/ppc64-5.3-debug.luac")
    assert apply_symbols(target, donor).symbols
    for key in ("version", "parameters", "opcodes", "numeric", "child", "stripped"):
        wrong = copy.deepcopy(donor)
        if key == "version":
            wrong.header = replace(wrong.header, version="5.4")
        if key == "parameters":
            wrong.main.params += 1
        if key == "opcodes":
            wrong.main.children[0].code[0] ^= 1
        if key == "numeric":
            wrong.main.constants[0] = True
        if key == "child":
            wrong.main.children.pop()
        if key == "stripped":
            wrong = target
        with pytest.raises(LuaError):
            apply_symbols(target, wrong)
    assert target.stripped and not target.main.locals


def test_typed_constant_identity() -> None:
    c = load(CORPUS / "chunks/x86-5.3-debug.luac")
    for left, right in ((1, True), (1, 1.0), (0.0, -0.0)):
        a = replace(c.main, constants=[left])
        assert changes(a, replace(a, constants=[right])) == ["constants"]
    nan = struct.unpack(">d", bytes.fromhex("7ff8000000000021"))[0]
    assert not changes(replace(c.main, constants=[nan]), replace(c.main, constants=[nan]))


def test_jit_template_contents_are_part_of_identity() -> None:
    c = load(CORPUS / "dialects/luajit-v2.1-debug.luac")
    assert isinstance(c.main, JitPrototype)
    a = replace(c.main, objects=[Table((1,), ())])
    assert changes(a, replace(a, objects=[Table((True,), ())])) == ["objects"]


def test_jit_layout_evidence_does_not_relax_identity() -> None:
    chunk = load(CORPUS / "dialects/luajit-v2.1-debug.luac")
    assert isinstance(chunk.main, JitPrototype)
    obj = Table((None, True), ((b"a", 1), (b"b", 2)))

    def with_table(t: Table):
        assert isinstance(chunk.main, JitPrototype)
        return replace(chunk, main=replace(chunk.main, objects=[t, *chunk.main.objects[1:]]))

    for other, counts in (
        (Table(obj.array, obj.pairs[::-1]), {"hash-order": 1}),
        (Table((), ((1.0, True), *obj.pairs)), {"array-hash-storage": 1}),
        (Table(obj.array, (*obj.pairs, (b"c", None))), {"nil-reservations": 1}),
        (
            Table(obj.array, (*obj.pairs[::-1], (b"c", None))),
            {"hash-order": 1, "nil-reservations": 1},
        ),
        (
            Table((), ((1.0, True), *obj.pairs[::-1])),
            {"array-hash-storage": 1, "hash-order": 1},
        ),
    ):
        check = compare_chunks(with_table(obj), with_table(other))
        assert check.status == "structural"
        assert check.details["jit_table_layout"] == counts
    for other in (
        Table((None, 1), obj.pairs),
        Table(obj.array, ((b"a", 1.0), (b"b", 2))),
        Table(obj.array, (*obj.pairs, (b"a", None))),
    ):
        check = compare_chunks(with_table(obj), with_table(other))
        assert check.status != "exact"
        assert "jit_table_layout" not in check.details


def test_reject_inconsistent_maps_and_duplicate_records() -> None:
    t = load(CORPUS / "chunks/armv7-5.4-strip.luac")
    d = load(CORPUS / "chunks/aarch64-5.4-debug.luac")
    for case in range(10):
        data = symbol_map(t, d)
        first = data["functions"][0]
        if case == 0:
            data["stripped_sha256"] = "0" * 64
        if case == 1:
            first["instructions"] += 1
        if case == 2:
            data["functions"].append(first)
        if case == 3:
            first["locals"][0]["start_pc"] = 0
        if case == 4:
            first["locals"][0]["end_pc_exclusive"] = 999999
        if case == 5:
            first["candidate_line_by_pc"][0] = True
        if case == 6:
            first["upvalues"][0]["index"] = 8
        if case == 7:
            first["locals"][0]["name_hex"] = "00"
        if case == 8:
            first["reference_definition_ranges"] = [[1, 10]]
        if case == 9:
            data["functions"].pop()
        with pytest.raises(LuaError):
            apply_symbols(t, data)
    assert not t.main.lines and t.symbols is None


def test_no_invented_lines_for_partial_debug_data() -> None:
    t = load(CORPUS / "chunks/armv7-5.4-strip.luac")
    debug = load(CORPUS / "chunks/armv7-5.4-debug.luac")
    data = symbol_map(t, debug)
    data["functions"][1]["candidate_line_by_pc"] = None
    partial = apply_symbols(t, data)
    result = reconstruct(partial)
    assert result.source_map
    assert any(r["line_origin"] == "symbols" for r in result.source_map["lines"])
    assert all(
        r["source_line"] is None for r in result.source_map["lines"] if r["function"] == "main.0"
    )
    with pytest.raises(ReconstructionError, match="partial-symbols"):
        decompile(partial, strict=True)
