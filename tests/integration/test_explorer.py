"""The offline explorer includes only the selected chunk and local display assets."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest

from luavibes import explorer, load, load_luau
from luavibes.cli import main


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
