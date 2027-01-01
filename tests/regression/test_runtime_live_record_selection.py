"""Use the same live LuaJIT source in the CLI and in the runtime checker."""

from __future__ import annotations

import hashlib
import json
import os
import sys

import check_runtime
import pytest
from pattern_compilers import Compiler
from runtime_compare import prepare

from luavibes import load, reconstruct
from luavibes.cli import main

SOURCE = b"""return function(self, key, field, a, b, c)
 self.map[key] = {[field]={x=a, y=b, z=c}}
end
"""


@pytest.mark.parametrize(
    "name", ["luajit-2.0-2024-01-fr1", "luajit-2024-01-fr1", "luajit-2024-01-fr2"]
)
@pytest.mark.parametrize("scope", ["main", "main.0"])
def test_erased_fields_select_the_requested_source(name, scope, tmp_path):
    writer = Compiler("luajit", name, "strip")
    writer.provenance()
    raw = writer.dump(SOURCE.decode())
    path = tmp_path / "original.luac"
    saved = tmp_path / "fields.lua"
    path.write_bytes(raw)
    assert main([str(path), "--function", scope, "--jit-live-tables", "-o", str(saved)]) == 0
    expected = reconstruct(load(raw), function=scope, jit_live_tables=True, strict=True)
    compact = prepare(raw, scope, module=scope == "main")
    restored = prepare(raw, scope, module=scope == "main", jit_live_tables=True)
    assert compact.original == restored.original
    assert compact.source != restored.source
    assert restored.source == saved.read_bytes() == (expected.source + "\n").encode()
    assert restored.jit_live_tables and not restored.needs_padding
    assert not compact.jit_live_tables


def test_no_distinct_live_source_keeps_ordinary_pair():
    raw = Compiler("luajit", "luajit-fr1", "strip").dump("return function(a) return a end")
    assert prepare(raw, "main.0") == prepare(raw, "main.0", jit_live_tables=True)


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def test_comparison_checks_the_distinct_rendering(monkeypatch, tmp_path, capsys):
        writer = Compiler("luajit", "luajit-2024-01-fr1", "strip")
        raw = writer.dump(SOURCE.decode())
        path = tmp_path / "original.luac"
        path.write_bytes(raw)
        data = tmp_path / "synthetic.json"
        data.write_text(json.dumps([[{"map": {}}, "k", "inner", 2, False, None]]))
        prefix = [
            "check_runtime.py",
            "run",
            str(path),
            "--function",
            "main.0",
            "--inputs",
            str(data),
        ]
        expected = reconstruct(load(raw), function="main.0", jit_live_tables=True, strict=True)
        digest = hashlib.sha256((expected.source + "\n").encode()).hexdigest()
        monkeypatch.setattr(sys, "argv", [*prefix, "--compare-live-tables"])
        assert check_runtime.main() == 0
        report = json.loads(capsys.readouterr().out)
        assert (
            report["live_tables"]["distinct"] and report["live_tables"]["source_sha256"] == digest
        )
        assert report["grade"] == report["live_tables"]["grade"] == "behavior-match"
        monkeypatch.setattr(sys, "argv", [*prefix, "--jit-live-tables", "--line-events"])
        assert check_runtime.main() == 0
        report = json.loads(capsys.readouterr().out)
        assert report["jit_live_tables"] and report["source_sha256"] == digest
        assert report["line_events"]["trials"][0]["accepted"]
