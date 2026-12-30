"""The offline explorer includes only the selected chunk and local display assets."""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from pattern_compilers import Compiler
from targets import RELEASES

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


def test_closure_binding_locations() -> None:
    compiler = Compiler("target", RELEASES["5.1"][0], "debug")
    chunk = compiler.compile("local a,b = f(),g() return function() return a,b end")
    frame = unpack(explorer(chunk))["frames"][0]
    captures = [r for r in frame["refs"] if r["role"] == "capture"]
    assert [r["target"] for r in captures] == ["R0", "R1"]
    rendered = reference_text({"functions": [dict(path="main", references=captures)]})
    for i, r in enumerate(captures):
        at = r["pc"] + 1 + i
        assert r["binding_pc"] == at
        assert "binding_kind" not in r
        assert f"capture R{i} -> main.0.U{i} (bound at PC {at})" in rendered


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


@pytest.mark.parametrize(("version", "kind"), [("5.4", 2), ("5.5", 3)])
def test_capture_kind_depends_on_vm(version: str, kind: int) -> None:
    compiler = Compiler("target", RELEASES[version][0], "strip")
    chunk = compiler.compile("local x <close> = acquire() return function() return x end")
    rows = references(chunk)["functions"][0]["references"]
    capture = next(s for s in rows if s["role"] == "capture")
    assert capture["binding_kind"] == kind
    assert capture["binding_label"] == f"kind {kind}, to-be-closed"


def test_explorer_navigation(tmp_path: Path) -> None:
    browser = shutil.which("chromium") or shutil.which("chromium-browser")
    if not browser:
        pytest.skip("optional headless Chromium unavailable")
    compiler = Compiler("target", RELEASES["5.4"][0], "debug")
    chunk = compiler.compile(
        "local x,y=f(),g()\n"
        + "f(x)\n" * 50
        + "for i=1,2 do f(i) end return function() return x,y end"
    )
    page = explorer(chunk)
    doc = unpack(page)
    frame = doc["frames"][0]
    # Model a second generated line with exactly the same native anchor.
    other = doc["source"].count("\n") + 1
    doc["source"] += "-- extra mapped line\n"
    anchor = frame["sourceRows"][0]
    frame["sourceRows"].append(dict(anchor, generated_line=other))
    data = page.split('id="data" type="application/json">')[1].split("</script>")[0]
    page = page.replace(data, json.dumps(doc).replace("<", "\\u003c"))
    # Execute a test-only probe under the same single-script CSP as the shipped page.
    script = page.split("<script>")[1].split("</script>")[0]
    probe = """
    const get = s => document.querySelector(s);
    const buttons = s => Array.from(document.querySelectorAll(s+" button"));
    const click = (s,label) => buttons(s).find(b=>b.textContent===label).click();
    const check = ok => { if(!ok) throw Error("unexpected view") };
    const frame = JSON.parse(get("#data").textContent).frames[0];
    check(document.querySelectorAll(".binding").length===2);
    check(get(".binding").textContent.includes("main.0.U0"));
    click("#tabs","Flow");
    check(get(".edge.back text").textContent==="taken ↺");
    click("#tabs","Constants");
    get("#view .chips .inline").click();
    check(buttons("#view .chips").length>=50);
    const use = frame.pool[0].uses[41];
    get("#query").value="PC "+use;
    get("#query").oninput();
    check(get("#view .chips button").textContent==="PC "+use);
    click("#view","Inspect");
    check(get("#pcBadge").textContent==="PC "+use);
    get("#pc").value=frame.sourceRows[0].pc;
    get("#go").click();
    click("#details","Line "+frame.sourceRows.at(-1).generated_line);
    check(+get("#view [aria-selected=true] td").textContent===frame.sourceRows.at(-1).generated_line);
    const url = get(".bookmark").hash;
    check(url.includes("view=Source") && url.includes("line="+frame.sourceRows.at(-1).generated_line));
    const visit = hash => {location.hash=hash; window.dispatchEvent(new HashChangeEvent("hashchange"))};
    visit("#function=main.0&pc=1&view=Bytecode");
    check(get("#current").textContent.startsWith("main.0")&&get("#pcBadge").textContent==="PC 1");
    visit("#function=main.0&pc=99999");
    check(get("#pcBadge").textContent==="PC 1" && !get("#status").hidden);
    visit(url);
    check(get("#status").hidden && +get("#view [aria-selected=true] td").textContent===frame.sourceRows.at(-1).generated_line);
    document.documentElement.dataset.testResult="passed";
    """

    def digest(s: str) -> str:
        return base64.b64encode(hashlib.sha256(s.encode()).digest()).decode()

    page = page.replace(digest(script), digest(script + probe)).replace(script, script + probe)
    file = tmp_path / "test.html"
    file.write_text(page, encoding="utf8")
    output = subprocess.run(
        [
            browser,
            "--headless",
            "--no-first-run",
            "--disable-background-networking",
            "--disable-extensions",
            "--host-resolver-rules=MAP * ~NOTFOUND",
            f"--user-data-dir={tmp_path / 'profile'}",
            "--dump-dom",
            file.as_uri()
            + "#function=main&pc="
            + str(next(row["pc"] for row in frame["rows"] if row["name"] == "CLOSURE")),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    assert b'data-test-result="passed"' in output.stdout
