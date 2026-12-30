"""Host-only checks that require native compilers or a headless browser."""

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

from luavibes import explorer, references
from luavibes.inspection.references import reference_text


def unpack(html: str) -> dict:
    return json.loads(html.split('id="data" type="application/json">')[1].split("</script>")[0])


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
