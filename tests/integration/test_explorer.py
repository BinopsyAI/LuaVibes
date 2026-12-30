"""The offline explorer includes only the selected chunk and local display assets."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest

from luavibes import disassemble, explorer, load, load_luau, references
from luavibes.cli import main
from luavibes.inspection.references import reference_text


def unpack(html: str) -> dict:
    script = html.split("<script>")[1].split("</script>")[0].encode()
    digest = base64.b64encode(hashlib.sha256(script).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in html
    assert "connect-src 'none'" in html
    assert "<script src=" not in html and "innerHTML" not in script.decode()
    return json.loads(html.split('id="data" type="application/json">')[1].split("</script>")[0])


@pytest.mark.parametrize(
    "name",
    [
        "chunks/armv7-5.1-strip",
        "chunks/x86_64-5.5-debug",
        "legacy/ppc64-5.0.3-debug",
        "dialects/luajit-v2.1-debug",
        "legacy/x86-3.1-debug",
        "luau/v14-shared",
    ],
)
def test_viewer_input(fixtures: Path, name: str) -> None:
    filename = fixtures / (name + ".luac")
    c = (load_luau if name.startswith("luau/") else load)(filename)
    title = "</script><p>embedded markup & bytes</p>"
    text = explorer(c, name=title)
    data = unpack(text)
    assert title not in text and data["title"] == title
    assert [r["path"] for r in data["frames"]] == [p for p, _ in c.main.walk()]
    assert sum(len(r["rows"]) for r in data["frames"]) == sum(len(p.code) for _, p in c.main.walk())
    assert all(f["flow"] for f in data["frames"])
    lines = sorted(row["generated_line"] for f in data["frames"] for row in f["sourceRows"])
    if c.inspection_only:
        assert data["reason"] and data["source"] is None
    else:
        assert lines == list(range(1, data["source"].count("\n") + 1))


def test_child_view_and_cli(fixtures: Path, tmp_path: Path) -> None:
    source = fixtures / "chunks/x86_64-5.4-debug.luac"
    out = tmp_path / "child.html"
    assert main(["--html", "-f", "main.0", str(source), "-o", str(out)]) == 0
    doc = unpack(out.read_text())
    assert doc["title"] == source.name and doc["frames"][0]["path"] == "main.0"
    assert len(doc["frames"]) == 1
    assert doc["source"].startswith("return function(")


@pytest.mark.parametrize(
    ("path", "kind", "label"),
    [
        ("chunks/ppc64-5.2-strip", None, None),
        ("chunks/aarch64-5.3-debug", None, None),
        ("chunks/x86_64-5.4-debug", 0, "kind 0, regular"),
        ("chunks/x86_64-5.5-debug", 0, "kind 0, regular"),
        ("luau/v03-capture", None, "mode 1, reference"),
    ],
)
def test_capture_encoding(fixtures: Path, path: str, kind: int | None, label: str | None) -> None:
    chunk = (load_luau if path.startswith("luau") else load)(fixtures / (path + ".luac"))
    frames = unpack(explorer(chunk))["frames"]
    parent = frames[0]
    site = next(r for r in parent["refs"] if r["role"] == "capture")
    assert site.get("binding_kind") == kind and site.get("binding_label") == label
    child = next(f for f in frames if f["path"] == site["child"])
    record = child["captures"][0]
    assert record["origin"] == site["target"]
    assert record["binding_label"] == label and record["binding_pc"] == site["binding_pc"]
    if chunk.is_luau:
        assert site["capture_mode"] == 1
    elif kind is None:
        assert "(kind 0)" not in disassemble(chunk)


def test_jit_immutable_flag_in_both_directions(fixtures: Path) -> None:
    chunk = load(fixtures / "dialects/luajit-v2.0-debug.luac")
    doc = references(chunk)
    rows = [s for f in doc["functions"] for s in f["references"] if s["role"] == "capture"]
    assert {s["immutable"] for s in rows} == {False, True}
    for site in rows:
        assert site["binding_kind"] == int(site["immutable"])
        assert site["binding_label"] in reference_text(doc)
        assert site["binding_label"] in disassemble(chunk)
        frame = unpack(explorer(chunk, function=site["child"]))["frames"][0]
        binding = frame["captures"][site["slot"]]
        assert binding["binding_pc"] is None
        assert binding["binding_label"] == site["binding_label"]
        assert binding["origin"] == site["target"]
