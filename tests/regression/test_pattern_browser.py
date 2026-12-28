"""Offline compiler comparisons use the authentic filtered evidence."""

import base64
import hashlib
import json

import pytest

from luavibes import pattern_browser
from luavibes.cli import main


def extract(html):
    script = html.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in html
    assert "connect-src 'none'" in html and "<script src=" not in html
    assert "innerHTML" not in script
    return json.loads(html.split('id="data" type="application/json">')[1].split("</script>")[0])


def test_matching_folded_examples():
    doc = extract(pattern_browser("constant", profile="Luau 14"))
    assert {x["profile"] for x in doc["producers"].values()} == {"Luau 14"}
    keys = {v["source"]: k for k, v in doc["probes"].items()}

    def output(mode, expr):
        build = next(x for x in doc["producers"].values() if x["mode"] == mode)
        group = doc["results"][build["group"]]
        return group["programs"][keys[expr]]

    unoptimized = output("O0g0c0", "return 6 * 7")
    optimized = output("O2g0c0", "return 6 * 7")
    assert unoptimized != optimized == output("O2g0c0", "return 42")
    assert any(s.startswith("MUL ") for s in doc["programs"][unoptimized][0]["rows"])
    assert "LOADN 0 42" in doc["programs"][optimized][0]["rows"]


def test_catalog_output_filter_and_like_named_options(tmp_path):
    out = tmp_path / "patterns.html"
    args = ["--pattern-catalog", "gt.calls", "--pattern-profile", "Lua 5.4", "-o", str(out)]
    assert main(["--html", *args]) == 0
    doc = extract(out.read_text())
    assert len(doc["probes"]) == 3 and len(doc["programs"]) == 3
    for flag in ("--patterns", "--disasm", "--dec", "--recursive"):
        with pytest.raises(SystemExit):
            main([*args, flag])
    with pytest.raises(SystemExit):
        main([*args, "--json", "--html"])


def test_lua3_function_constants_are_relocations():
    doc = extract(pattern_browser("capture.read", profile="Lua 3.1"))
    for frames in doc["programs"].values():
        assert any("prototype main.0" in x for x in frames[0]["pool"])
