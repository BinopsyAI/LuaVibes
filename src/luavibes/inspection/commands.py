"""Additional read-only CLI views. Output naming stays in the batch dispatcher."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from typing import Any

from ..analysis import dump_ssa
from ..chunk.prototype import Chunk
from ..opcodes import OpcodeTable
from ..patterns.report import compiler_patterns, pattern_text
from .flow import control_flow, graphviz
from .locals import lifetimes, locals_text
from .references import (
    call_graph,
    call_text,
    calls,
    constant_text,
    constants,
    reference_text,
    references,
)
from .selection import function_text, functions

VIEWS = {
    "patterns": (
        ".patterns.txt",
        "explain compiler optimizations, source ambiguities and recovery choices",
    ),
    "cfg": (".cfg.dot", "show per-function control flow as Graphviz DOT"),
    "calls": (".calls.txt", "locate calls and report locally resolved targets"),
    "callgraph": (".calls.dot", "show reachable call sites as Graphviz DOT"),
    "constants": (".constants.txt", "list typed constants and their use sites"),
    "strings": (".strings.txt", "list byte strings including literal table members"),
    "xrefs": (".xrefs.txt", "show references to constants, registers, closures and jumps"),
    "locals": (".locals.txt", "separate recorded locals from inferred SSA lifetimes"),
}
SUFFIXES = {key: value[0] for key, value in VIEWS.items()} | {
    "ssa": ".ssa.txt",
    "functions": ".functions.txt",
}


def arguments(mode: argparse._MutuallyExclusiveGroup) -> None:
    for name, (_, help_text) in VIEWS.items():
        mode.add_argument(
            "--" + name, action="store_const", const=name, dest="mode", help=help_text
        )
    mode.add_argument(
        "--xref", metavar="ID", help="filter references by ID, e.g. K2, U0, R1, PC7 or main.0"
    )
    mode.add_argument("--find", metavar="TEXT", help="find a UTF-8 substring in constant strings")
    mode.add_argument("--find-hex", metavar="HEX", help="search constant strings by exact bytes")


def configure(args: argparse.Namespace, cli: argparse.ArgumentParser) -> None:
    args.needle = None
    if args.xref is not None:
        args.mode = "xrefs"
    if args.find is not None or args.find_hex is not None:
        args.mode = "strings"
        try:
            args.needle = (
                args.find.encode("utf8") if args.find is not None else bytes.fromhex(args.find_hex)
            )
        except ValueError:
            cli.error("invalid search data, use --find-hex with pairs of hex digits")
        if not args.needle:
            cli.error("search requires a nonempty substring")


def show(chunk: Chunk, table: OpcodeTable | None, args: argparse.Namespace) -> str:
    mode = args.mode
    render: Callable[[dict[str, Any]], str]
    key, children = args.function, not args.no_children
    if mode == "patterns":
        info = compiler_patterns(chunk, function=key, children=children, table=table)
        render = pattern_text
    elif mode == "functions":
        info = functions(chunk, function=key, children=children)
        render = function_text
    elif mode == "cfg":
        info = control_flow(chunk, table=table, function=key, children=children)
        render = graphviz
    elif mode in ("constants", "strings"):
        info = constants(
            chunk,
            table=table,
            function=key,
            children=children,
            strings=mode == "strings",
            search=args.needle,
        )
        render = constant_text
    elif mode == "xrefs":
        info = references(chunk, table=table, function=key, children=children, target=args.xref)
        render = reference_text
    elif mode in ("calls", "callgraph"):
        info = calls(chunk, table=table, function=key, children=children)
        render = call_graph if mode == "callgraph" else call_text
    else:
        if mode == "ssa" and not args.json:
            return dump_ssa(chunk, table, function=key, children=children)
        info = lifetimes(chunk, table=table, function=key, children=children, ssa=mode == "ssa")
        render = locals_text
    if args.json:
        info["chunk_sha256"] = chunk.sha256
        return json.dumps(info, indent=2, allow_nan=False)
    return render(info)
