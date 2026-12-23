#!/usr/bin/env python3
"""Validate the research manifest and build a searchable offline copy."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from targets import ROOT, digest

DIRECTORY = ROOT / "docs/research"
CATALOG = DIRECTORY / "catalog.json"
TEMPLATE = DIRECTORY / "catalog.html.in"

# Examples discussed in docs/research.md. Keyword matches in other archives
# do not establish that those implementations support a particular feature.
NOTES = {
    "viruscamp/luadec": "Numbered function selection inspired support for paths such as 0_0 alongside main.0. LuaDec keeps the original offsets in a filtered listing.",
    "Jeong-Min-Cho/unluac": "The separate assembly workflow motivated a reversible listing. LuaDec compares exact rebuilt bytes independently of source verification.",
    "styinx/lua4dec": "The stack parser and its examples informed the Lua 4.0 work. LuaDec tracks heights on each branch and checks recovered source with the historical compiler.",
    "dweekly/luad": "The cross-reference index informed searches for constants, registers, child prototypes and incoming jumps. Each reference retains a native PC.",
    "luau-lang/luau": "Official instructions, serialization and compiler outputs supplied the reference for Luau revisions 1 through 14 and experimental 100. Function identities survive optimizer sharing.",
    "LuaJIT/LuaJIT": "The official reader and writer define both frame layouts. LuaDec keeps the numeric and GC constant pools separate and reports native PCs.",
    "znixian/luajit-decompiler": "The LuaJIT pipeline provided a point of comparison for control-flow reconstruction. The community checks also compile selected public test sources.",
    "w3i1ong/LuaReSym": "Variable lifetimes and names require separate evidence. The inspector distinguishes recorded locals, imported candidates and inferred labels.",
    "katalash/DSLuaDecompiler": "The analysis passes helped identify useful checks on control flow, SSA and simplification. A subset of test sources is used in compiler comparisons.",
    "Jx3Cloud/deluac": "Round-trip analysis influenced the per-function difference report and its first differing entries.",
    "Nymphium/opeth": "Control-flow visualization informed the native graph view and its handling of labels and loop edges.",
    "sztupy/luadec51": "Historical function numbering informed the nested function selector and single-function export workflow.",
    "efrederickson/LuaAssemblyTools": "The separate assembly and disassembly tools helped motivate raw word inspection and independent checks of the wire representation.",
    "andremm/lad": "The instruction display informed raw byte and offset presentation in disassembly.",
    "lbcdec/lbcdec": "The structuring work highlighted the importance of lexical scopes and non-local jump destinations.",
    "x3zvawq/unluac-rs": "The Rust port supplied additional examples for compiler-only tests and register analysis.",
}


def inventory(path: Path = CATALOG, archives: Path | None = None) -> dict[str, Any]:
    doc = json.loads(path.read_bytes())
    if doc["schema"] != "luadec.research.v1":
        raise ValueError("unknown catalog schema")
    entries = doc["archives"]
    names = set()
    for x in entries:
        file = x["file"]
        if (
            not file
            or Path(file).name != file
            or "\\" in file
            or file in (".", "..")
            or file in names
            or not re.fullmatch(r"[a-f0-9]{64}", x["sha256"])
        ):
            raise ValueError(f"invalid archive record {file}")
        names.add(file)
        for key in ("project", "download"):
            link = urlsplit(x[key])
            if link.scheme != "https" or not link.hostname or link.username is not None:
                raise ValueError(f"unexpected link in {file}")
        if archives is not None:
            src = archives / file
            if (
                src.is_symlink()
                or not src.is_file()
                or src.stat().st_size != x["bytes"]
                or digest(src) != x["sha256"]
            ):
                raise ValueError(f"missing or changed research archive {file}")
    expected = dict(
        archives=len(entries),
        queries=len(doc["github_queries"]),
        providers=dict(Counter(a["host"] for a in entries)),
        signals=dict(Counter(k for a in entries for k in a["signals"])),
        bytes=sum(a["bytes"] for a in entries),
        with_source=sum(bool(a["source_files"]) for a in entries),
        source_files=sum(a["source_files"] for a in entries),
        source_trees=len({a["tree"] for a in entries if a["tree"] is not None}),
    )
    for key, value in expected.items():
        if doc["summary"][key] != value:
            raise ValueError(f"catalog summary disagrees on {key}")
    return doc


def render(doc: dict[str, Any]) -> str:
    html = TEMPLATE.read_text()
    script = html.split("<script>")[1].split("</script>")[0]
    code_hash = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    data = json.dumps({**doc, "notes": NOTES}, ensure_ascii=True, separators=(",", ":"))
    encoded = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return html.replace("@@HASH@@", code_hash).replace("@@DATA@@", encoded)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        type=Path,
        metavar="DIR",
        help="check the sizes and SHA-256 of the downloaded archives",
    )
    parser.add_argument(
        "--html", type=Path, metavar="FILE", help="write a self-contained local browser"
    )
    args = parser.parse_args()
    doc = inventory(archives=args.verify)
    if args.html:
        if args.html.suffix.lower() not in (".htm", ".html"):
            parser.error("use an .html or .htm output")
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render(doc), encoding="utf-8")
    print(json.dumps(dict(doc["summary"], verified_downloads=bool(args.verify)), indent=2))


if __name__ == "__main__":
    main()
