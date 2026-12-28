#!/usr/bin/env python3
"""Validate the research manifest and build a searchable offline copy."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from zipfile import ZipFile

from targets import ROOT, digest

DIRECTORY = ROOT / "docs/research"
CATALOG = DIRECTORY / "catalog.json"
TEMPLATE = DIRECTORY / "catalog.html.in"

# Examples discussed in docs/research.md. Keyword matches in other archives
# do not establish that those implementations support a particular feature.
NOTES = {
    "jte/lua-decompiler": "The call and constructor passes informed LuaJIT method recovery, placement of dynamic fields and handling of open result lists. LuaVibes checks both frame layouts with compiler and behavior tests.",
    "viruscamp/luadec": "Numbered function selection inspired support for paths such as 0_0 alongside main.0. LuaVibes keeps the original offsets in a filtered listing.",
    "Jeong-Min-Cho/unluac": "The separate assembly workflow motivated a reversible listing. LuaVibes compares exact rebuilt bytes independently of source verification.",
    "styinx/lua4dec": "The stack parser and its examples informed the Lua 4.0 work. LuaVibes tracks heights on each branch and checks recovered source with the historical compiler.",
    "dweekly/luad": "The cross-reference index informed searches for constants, registers, child prototypes and incoming jumps. Each reference retains a native PC.",
    "luau-lang/luau": "Official instructions, serialization and compiler outputs supplied the reference for Luau revisions 1 through 14 and experimental 100. Function identities survive optimizer sharing.",
    "LuaJIT/LuaJIT": "The official reader and writer define both frame layouts. LuaVibes keeps the numeric and GC constant pools separate and reports native PCs.",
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


def check_archive(entry: dict[str, Any], src: Path) -> None:
    """Hash the compressed file first, then compare the pinned Git contents."""
    if (
        src.is_symlink()
        or not src.is_file()
        or src.stat().st_size != entry["bytes"]
        or digest(src) != entry["sha256"]
    ):
        raise ValueError(f"missing or changed research archive {entry['file']}")
    if "members_sha256" not in entry:
        return
    members = []
    with ZipFile(src) as package:
        if package.comment.decode("ascii").strip() != entry["revision"]:
            raise ValueError(f"wrong revision in {entry['file']}")
        for item in package.infolist():
            if item.is_dir():
                continue
            path = item.filename.partition("/")[2]
            with package.open(item) as f:
                state = hashlib.sha256()
                while block := f.read(1024 * 1024):
                    state.update(block)
                h = state.hexdigest()
            members.append((path, item.file_size, item.external_attr, h))
    payload = json.dumps(sorted(members), separators=(",", ":")).encode()
    if (
        len(members) != entry["verified_members"]
        or hashlib.sha256(payload).hexdigest() != entry["members_sha256"]
    ):
        raise ValueError(f"file inventory changed in {entry['file']}")


def download(doc: dict[str, Any], directory: Path) -> None:
    """Populate a new cache, resuming only from verified archives."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for item in doc["archives"]:
        path = directory / item["file"]
        if path.exists() or path.is_symlink():
            check_archive(item, path)
            continue
        print(f"Downloading {item['file']}", flush=True)
        req = urllib.request.Request(
            item["download"], headers={"User-Agent": "LuaVibes research library"}
        )
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            staged = Path(tmp) / "archive"
            with urllib.request.urlopen(req, timeout=120) as response, staged.open("xb") as output:
                if urlsplit(response.url).scheme != "https":
                    raise ValueError("expected HTTPS archive")
                received = 0
                while block := response.read(1024 * 1024):
                    received += len(block)
                    if received > item["bytes"]:
                        raise ValueError(f"unexpected archive size for {item['file']}")
                    output.write(block)
            check_archive(item, staged)
            path.hardlink_to(staged)


def inventory(path: Path = CATALOG, archives: Path | None = None) -> dict[str, Any]:
    doc = json.loads(path.read_bytes())
    if doc["schema"] != "luavibes.research.v1":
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
        if x["host"] in ("GitHub", "GitLab", "OpenPunk") and (
            not x["revision"]
            or x["revision"] not in x["download"]
            or not re.fullmatch(r"[a-f0-9]{64}", x.get("members_sha256", ""))
        ):
            raise ValueError(f"expected revision-specific archive for {file}")
        if archives is not None:
            check_archive(x, archives / file)
    expected = dict(
        archives=len(entries),
        unique_downloads=len({a["sha256"] for a in entries}),
        verified_members=sum(a.get("verified_members", 0) for a in entries),
        revision_archives=sum("members_sha256" in a for a in entries),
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
    html = TEMPLATE.read_text(encoding="utf-8")
    script = html.split("<script>")[1].split("</script>")[0]
    code_hash = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    data = json.dumps({**doc, "notes": NOTES}, ensure_ascii=True, separators=(",", ":"))
    encoded = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return html.replace("@@HASH@@", code_hash).replace("@@DATA@@", encoded)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    location = parser.add_mutually_exclusive_group()
    location.add_argument(
        "--download",
        type=Path,
        metavar="DIR",
        help="download missing public snapshots and verify each archive without unpacking",
    )
    location.add_argument(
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
    if args.download:
        download(doc, args.download)
    if args.html:
        if args.html.suffix.lower() not in (".htm", ".html"):
            parser.error("use an .html or .htm output")
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render(doc), encoding="utf-8")
    print(
        json.dumps(
            dict(doc["summary"], verified_downloads=bool(args.verify or args.download)), indent=2
        )
    )


if __name__ == "__main__":
    main()
