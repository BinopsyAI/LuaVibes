"""Self-contained side-by-side view of the packaged compiler examples."""

from __future__ import annotations

import base64
import hashlib
import json
import struct
from importlib.resources import files
from typing import Any

from ..literals import literal
from .catalog import pattern_catalog


def _display(value: object) -> str:
    # Render typed values before sending the data to JavaScript so a
    # 64-bit integer can never be rounded to the nearest double.
    if isinstance(value, str):
        if value.startswith("s"):
            return literal(bytes.fromhex(value[1:]), "5.5")
        if value.startswith("f"):
            number = struct.unpack(">d", bytes.fromhex(value[1:]))[0]
            return repr(number)
    if isinstance(value, list) and value and value[0] == "table":
        return "template " + json.dumps(value[1:], separators=(",", ":"))
    return (
        json.dumps(value, ensure_ascii=True, separators=(",", ":")) if value is not None else "nil"
    )


def _frame(path: str, frame: dict[str, Any]) -> dict[str, Any]:
    pool = []
    special = frame.get("special", {})
    for k, value in enumerate(frame["constants"]):
        obj = special.get(str(k))
        text = _display(value) if obj is None else obj["type"] + " " + _display(obj["value"])
        if "rows" in frame:
            index = frame["children"].get(str(k))
            if index is not None:
                text = f"prototype {path}.{index}"
        pool.append(f"K{k}  {text}")
    pool.extend(f"GC{i}  {_display(obj)}" for i, obj in enumerate(frame.get("objects", [])))
    return dict(
        path=path,
        rows=frame["listing"],
        pool=pool,
        params=frame["frame"][0],
        stack=frame["frame"][2],
        captures=len(frame["captures"]),
    )


def pattern_browser(query: str = "", *, profile: str | None = None) -> str:
    """Return one offline HTML file. No external files or network requests are needed."""
    doc = pattern_catalog(query, profile=profile, include_programs=True)
    programs = doc.pop("programs")
    doc["programs"] = {
        sha: [_frame(path, frame) for path, frame in item["functions"]]
        for sha, item in programs.items()
    }
    # A group maps the same collection of sources to the same programs.
    for n, group in enumerate(doc["results"]):
        for build in group["producers"]:
            doc["producers"][build]["group"] = n
    data = json.dumps(doc, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    assets = files(__package__)
    template = assets.joinpath("browser.html").read_text(encoding="utf8")
    css = assets.joinpath("browser.css").read_text(encoding="utf8")
    js = assets.joinpath("browser.js").read_text(encoding="utf8")
    digest = base64.b64encode(hashlib.sha256(js.encode()).digest()).decode()
    return (
        template.replace("@@HASH@@", digest)
        .replace("@@STYLE@@", css)
        .replace("@@SCRIPT@@", js)
        .replace("@@DATA@@", data)
    ).rstrip()
