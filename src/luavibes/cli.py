"""Command-line interface. All analysis and extraction is static."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from . import __version__, apply_symbols, disassemble, reconstruct, scan, verify
from .assembly import assemble, has_assembly_header
from .assembly import render as render_assembly
from .binary.extractor import Embedded, identify, unsupported_format
from .binary.reader import Buffer, mapped
from .chunk import load, parse
from .chunk.header import MAGIC, version_name
from .errors import LuaError
from .inspection import commands
from .inspection.diff import difference, difference_text
from .inspection.explorer import explorer
from .jit import MAGIC as JIT_MAGIC
from .opcodes import OpcodeTable
from .patterns.catalog import catalog_text, pattern_catalog
from .symbols import MissingSymbols, symbol_file, symbol_map
from .verify import jit_history_files


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="luavibes",
        allow_abbrev=False,
        description="Inspect and recover PUC-Lua 2.4 through 5.5, LuaJIT 2.x and Luau bytecode.",
    )
    p.add_argument(
        "input", type=Path, nargs="?", help="chunk, container, directory or - for standard input"
    )
    mode = p.add_mutually_exclusive_group()
    p.add_argument(
        "--pattern-catalog",
        nargs="?",
        const="",
        metavar="PROBE",
        help="list compiler profiles or compare probes, optionally with --html",
    )
    p.add_argument(
        "--pattern-profile",
        metavar="PROFILE",
        help="limit --pattern-catalog to one wire profile, e.g. 'Lua 5.4'",
    )
    mode.add_argument(
        "--dec",
        dest="mode",
        action="store_const",
        const="dec",
        help="reconstruct Lua source (default)",
    )
    mode.add_argument(
        "-d",
        "--disasm",
        "--dis",
        dest="mode",
        action="store_const",
        const="dis",
        help="disassemble all function prototypes",
    )
    mode.add_argument(
        "--ssa-dump",
        dest="mode",
        action="store_const",
        const="ssa",
        help="show the control-flow graph, SSA values and lifetimes",
    )
    mode.add_argument(
        "--info", dest="mode", action="store_const", const="info", help="show chunk metadata"
    )
    mode.add_argument(
        "--functions",
        "--list-functions",
        "-pn",
        dest="mode",
        action="store_const",
        const="functions",
        help="list function paths, offsets and frame sizes",
    )
    commands.arguments(mode)
    mode.add_argument(
        "--html",
        "--explore",
        dest="mode",
        action="store_const",
        const="html",
        help="save an interactive offline bytecode explorer",
    )
    mode.add_argument(
        "--assembly",
        dest="mode",
        action="store_const",
        const="assembly",
        help="write a reversible LuaVibes assembly listing",
    )
    mode.add_argument(
        "--assemble",
        dest="mode",
        action="store_const",
        const="assemble",
        help="assemble a LuaVibes listing to -o FILE, or use -o - for a pipe",
    )
    mode.add_argument(
        "--compare",
        "--diff",
        type=Path,
        metavar="OTHER",
        help="compare two existing chunks by prototype, without a compiler",
    )
    mode.add_argument(
        "--export-symbols",
        metavar="DEBUG",
        type=Path,
        help="write a matching debug dump's portable symbol map as JSON",
    )
    p.add_argument(
        "-f",
        "--function",
        metavar="PATH",
        help="select a prototype such as main.0 or 0_0 (Luau also accepts #id)",
    )
    p.add_argument(
        "--no-children",
        "-ns",
        action="store_true",
        help="omit nested functions from an inspection view",
    )
    p.add_argument(
        "--raw",
        action="store_true",
        help="show absolute offsets and encoded instruction bytes with -d",
    )
    action = p.add_mutually_exclusive_group()
    action.add_argument("--scan", action="store_true", help="list chunks, including in raw files")
    p.add_argument(
        "--include-unsupported",
        action="store_true",
        help="also report known unsupported file signatures with --scan or --info",
    )
    action.add_argument(
        "--extract",
        action="store_true",
        help="write embedded .luac files to -o DIR (combine with --dec for source)",
    )
    p.add_argument("--offset", type=lambda x: int(x, 0), help="chunk start, decimal or hexadecimal")
    p.add_argument(
        "-o", "--output", type=Path, help="output file, directory, or - for standard output"
    )
    p.add_argument(
        "--recursive", action="store_true", help="process chunks and containers in a tree"
    )
    fmt = p.add_mutually_exclusive_group()
    fmt.add_argument(
        "--lua-version", type=version_name, help="override the PUC header version, e.g. 50 or 5.5"
    )
    fmt.add_argument(
        "--luau",
        action="store_true",
        help="inspect standalone Luau bytecode (1 through 14 and experimental 100)",
    )
    p.add_argument("--opcode-table", type=Path, help="external opcode mapping")
    p.add_argument(
        "--no-patterns",
        action="store_true",
        help="disable compiler-derived reconstruction rules for comparison",
    )
    p.add_argument("--annotate", action="store_true", help="add instructions as Lua comments")
    p.add_argument(
        "--capture-layout",
        action="store_true",
        help="recreate parent slots when exporting a Lua 5.2 through 5.5 or LuaJIT child with upvalues",
    )
    p.add_argument(
        "--jit-live-tables",
        action="store_true",
        help="target loaded LuaJIT array borders and key iteration order when running source",
    )
    p.add_argument(
        "--symbols",
        type=Path,
        metavar="DUMP_OR_MAP",
        help="borrow names and lines from matching bytecode, a JSON map or map directory",
    )
    p.add_argument(
        "--infer-names",
        action="store_true",
        help="suggest labels for unnamed slots from imports, fields and def-use evidence",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="decline uncertain reconstruction and require exact results when verifying",
    )
    p.add_argument(
        "--source-map",
        type=Path,
        nargs="?",
        const=True,
        metavar="PATH",
        help="save generated-line to original PC mappings (default: append .map.json to -o)",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="compile recovered text and compare structure without running it",
    )
    p.add_argument(
        "--verify-jit-history",
        action="store_true",
        help="verify and compare LuaJIT 2.0 or 2.1 output with optional historical writers",
    )
    p.add_argument(
        "--verify-report",
        type=Path,
        metavar="FILE",
        help="write verification JSON separately and enable --verify",
    )
    p.add_argument(
        "--compiler",
        type=Path,
        metavar="PROGRAM",
        help="trusted luac or LuaJIT executable used for --verify",
    )
    p.add_argument(
        "--verify-timeout",
        type=float,
        metavar="SECONDS",
        help="time limit for each compiler invocation (default: 10)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="machine-readable inspection or verification result",
    )
    p.add_argument("--debug", action="store_true", help="write analysis diagnostics to stderr")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _chunks(
    data: Buffer, args: argparse.Namespace, table: OpcodeTable | None, path: Path
) -> list[Embedded]:
    if args.luau:
        offset = args.offset if args.offset is not None else 0
        if args.recursive:
            if not data or (not 1 <= data[0] <= 14 and data[0] != 100):
                return []
            # A leading tab, newline, CR or 'd' can look like a revision.
            # Check the type tag too, except on explicit bytecode files where
            # the caller should see any decoding error.
            if (
                data[0] >= 4
                and path.suffix.lower() not in (".luac", ".luauc")
                and (len(data) < 2 or data[1] not in (1, 2, 3))
            ):
                return []
        chunk = parse(data, offset, version="luau")
        if args.offset is None and chunk.length != len(data):
            raise LuaError(
                "unexpected trailing data in standalone Luau file, select --offset 0 for the first chunk"
            )
        return [Embedded("Luau", None, chunk)]
    kind, regions = identify(data)
    if args.offset is not None:
        for start, stop, arch in regions:
            if start <= args.offset < stop:
                chunk = parse(data, args.offset, end=stop, version=args.lua_version)
                return [Embedded(kind, arch, chunk)]
        raise LuaError("offset is outside the input or its Mach-O slices")
    if kind in ("Lua", "LuaJIT") and not (args.scan or args.extract):
        first = parse(data, version=args.lua_version)
        if all(data.find(sig, first.offset + first.length) < 0 for sig in (MAGIC, JIT_MAGIC)):
            return [Embedded(kind, None, first)]
    if kind == "raw" and not (args.scan or args.recursive):
        if unsupported := unsupported_format(data):
            raise LuaError(f"unsupported Lua bytecode format: {unsupported.format}")
    if kind == "raw" and not (args.scan or args.extract):
        if args.recursive:
            return []
        raise LuaError("unrecognized input, use --scan for raw files or --offset to select a chunk")
    return list(scan(data, version=args.lua_version, table=table))


def _meta(item: Embedded) -> str:
    h = item.chunk.header
    source = json.dumps(item.source, ensure_ascii=True) if item.source is not None else "?"
    bits = f" size_t={h.size_t * 8}" if h.size_t is not None else ""
    if h.variant != "standard":
        bits += f" variant={h.variant}"
    version = item.version if item.chunk.is_jit or item.chunk.is_luau else f"Lua {item.version}"
    return (
        f"{item.container} {item.architecture or '?'} offset={item.offset:#x} "
        f"length={item.length} {version} {h.endian}-endian{bits} "
        f"number={h.number_size * 8} stripped={item.chunk.stripped} source={source}"
    )


def _output(path: Path | None, data: str | bytes, source: Path) -> None:
    if path is None:
        if isinstance(data, bytes):
            sys.stdout.buffer.write(data)
        else:
            print(data)
        return
    _protect(path, (source,))
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = data if isinstance(data, bytes) else (data + "\n").encode()
    if path.is_file() and not path.is_symlink() and path.stat().st_nlink > 1:
        # Existing reports can be hardlinked duplicates. Replacing only
        # this directory entry leaves the other results independent.
        with tempfile.TemporaryDirectory(prefix=".luavibes-", dir=path.parent) as tmp:
            dest = Path(tmp) / "output"
            dest.write_bytes(payload)
            dest.chmod(path.stat().st_mode & 0o777)
            dest.replace(path)
    else:
        path.write_bytes(payload)


def _write_pair(source: Path, text: str, sidecar: Path, document: str) -> None:
    """Stage both files before publication, restoring the first on a failed rename."""
    with ExitStack() as stack:
        staged = []
        for dest, body in ((source, text), (sidecar, document)):
            if dest.is_symlink() or (dest.exists() and not dest.is_file()):
                raise LuaError(f"expected a regular file for paired output: {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            scratch = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(prefix=".luavibes-", dir=dest.parent)
                )
            )
            temp = scratch / "new"
            temp.write_bytes((body + "\n").encode())
            if dest.exists():
                temp.chmod(dest.stat().st_mode & 0o777)
            staged.append(temp)
        backup = staged[0].with_name("previous")
        if source.exists():
            source.replace(backup)
        try:
            staged[0].replace(source)
            staged[1].replace(sidecar)
        except OSError:
            if backup.exists():
                backup.replace(source)
            elif not staged[0].exists():
                source.unlink(missing_ok=True)
            raise


def _prior_report(path: Path, verify_mode: bool) -> bool:
    """Recognize only prior LuaVibes reports when an output is also a tree input."""
    if path.stat().st_size > 64 * 1024 * 1024:
        return False
    try:
        text = path.read_text(encoding="utf8")
    except UnicodeError:
        return False
    try:
        rows = json.loads(text)
    except (ValueError, RecursionError):
        return (
            not verify_mode
            and bool(text.strip())
            and all(
                " offset=0x" in line
                and (
                    (" length=" in line and " stripped=" in line)
                    or (
                        " file_size=" in line and line.endswith(" status=unsupported format=Fate/Z")
                    )
                )
                for line in text.splitlines()
            )
        )
    required = (
        {"file", "status", "passed", "executed"}
        if verify_mode
        else {"file", "offset", "length", "version", "container"}
    )
    return isinstance(rows, list) and all(
        isinstance(row, dict) and required <= row.keys() for row in rows
    )


def _protect(path: Path, sources: tuple[Path, ...]) -> None:
    for source in sources:
        if path.resolve() == source.resolve() or (
            path.exists() and source.exists() and path.samefile(source)
        ):
            raise LuaError(f"output would overwrite an input or another output: {source}")
    if path.is_dir():
        raise LuaError(f"expected an output file, got directory {path}")


def _identity(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino


class _Batch:
    """Keep output names distinct from each other and all recursive inputs."""

    def __init__(self, source: Path, output: Path, paths: list[Path], map_root: Path | None):
        self.output = output
        self.map_root = map_root
        self.inputs = {_identity(path) for path in paths}
        self.occupied: set[Path] = set()
        # Each input may produce a directory of embedded chunks.
        # Reserve those names and every parent needed by nested inputs.
        for root in {output, map_root}:
            if root is None:
                continue
            for path in paths:
                dest = root / path.relative_to(source)
                while dest != root and dest not in self.occupied:
                    self.occupied.add(dest)
                    dest = dest.parent

    def destination(self, output: Path, suffix: str) -> Path:
        def destinations(p: Path) -> set[Path]:
            names = {p}
            if self.map_root:
                names.add(self.map_root / (str(p.relative_to(self.output)) + ".map.json"))
            return names

        full = Path(str(output) + suffix)
        candidate = (
            output.with_suffix(suffix)
            if output.suffix == ".luac" or (suffix == ".luac" and output.suffix == ".lasm")
            else full
        )
        serial = 1
        while True:
            names = destinations(candidate)
            if not names & self.occupied and not any(path.is_dir() for path in names):
                self.occupied.update(names)
                return candidate
            if candidate != full and serial == 1:
                candidate = full
            else:
                serial += 1
                candidate = Path(f"{output}.{serial}{suffix}")

    def check(self, path: Path, root: Path | None = None) -> None:
        if path.resolve() != (root or self.output).resolve() / path.relative_to(
            root or self.output
        ):
            raise LuaError(f"recursive output follows a symbolic link: {path}")
        if path.exists() and _identity(path) in self.inputs:
            raise LuaError(f"recursive output would overwrite an input: {path}")


class _Run:
    """One CLI invocation, including sidecar destinations and verification receipts."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.reports: list[dict[str, Any]] = []
        self.claimed: set[Path] = set()
        self.report_blocked = False
        self.inputs = tuple(
            p
            for p in (
                args.input,
                args.opcode_table,
                args.symbols,
                args.compiler,
                args.export_symbols,
                args.compare,
            )
            if p is not None
        )
        self.history = jit_history_files() if args.verify_jit_history else ()
        self.inputs += self.history
        self.protected = self.inputs + ((args.verify_report,) if args.verify_report else ())

    def check_history(self, path: Path) -> None:
        # An absent compiler or receipt is still a file location. A
        # recursive or sidecar output must not create a directory there.
        if self.history:
            resolved = path.resolve()
            for item in self.history:
                target = item.resolve()
                if target in resolved.parents or resolved in target.parents:
                    raise LuaError(f"output overlaps a compiler or build record: {item}")

    def sidecar(self, path: Path, dest: Path | None, multiple: bool) -> Path | None:
        a = self.args
        if not a.source_map:
            return None
        if a.source_map is True:
            if dest is None and (a.recursive or multiple):
                raise LuaError("batch source maps need a source output directory")
            return Path(str(dest or path) + ".map.json")
        root: Path = a.source_map
        if multiple or a.recursive or a.extract or root.is_dir():
            if root == Path("-") or root.is_file():
                raise LuaError("multiple source maps require a directory")
            if dest is None:
                raise LuaError("batch source maps need -o DIR")
            relative = (
                dest.relative_to(a.output)
                if a.output and (a.recursive or multiple or a.extract or a.output.is_dir())
                else Path(dest.name)
            )
            return root / (str(relative) + ".map.json")
        return root

    def check(
        self,
        source: Path,
        dest: Path | None,
        sidecar: Path | None,
        batch: _Batch | None,
        ref: Path | None,
    ) -> None:
        forbidden = self.protected + (source,) + ((ref,) if ref else ())
        paths = [p for p in (dest, sidecar if sidecar != Path("-") else None) if p]
        if self.args.verify_report:
            try:
                _protect(self.args.verify_report, tuple(paths) + ((ref,) if ref else ()))
                report = self.args.verify_report.resolve()
                for concrete in paths:
                    file = concrete.resolve()
                    if report in file.parents or file in report.parents:
                        raise LuaError("verification report and output file paths overlap")
            except LuaError:
                self.report_blocked = True
                raise
        if len(paths) == 2:
            _protect(paths[0], (paths[1],))
            first, second = paths[0].resolve(), paths[1].resolve()
            if first in second.parents or second in first.parents:
                raise LuaError("source and source map paths overlap")
        for p in paths:
            self.check_history(p)
            _protect(p, forbidden)
            if batch:
                root = (
                    self.args.source_map
                    if p == sidecar and self.args.source_map is not True
                    else None
                )
                batch.check(p, root)
            if p.resolve() in self.claimed:
                raise LuaError(f"duplicate output destination: {p}")
        self.claimed.update(p.resolve() for p in paths)

    def recover(
        self,
        item: Embedded,
        table: OpcodeTable | None,
        receipt: dict[str, Any],
        outputs: tuple[Path, ...],
    ) -> tuple[str, dict[str, Any] | None]:
        a = self.args
        result = reconstruct(
            item.chunk,
            table=table,
            annotate=a.annotate,
            source_map=bool(a.source_map or a.verify),
            function=a.function,
            infer_names=a.infer_names,
            use_patterns=not a.no_patterns,
            jit_live_tables=a.jit_live_tables,
            capture_layout=a.capture_layout,
        )
        if result.capture_layout:
            receipt["capture_layout"] = True
        if a.jit_live_tables:
            receipt["jit_live_tables"] = True
        if result.pattern_evidence:
            receipt["pattern_evidence"] = [e.as_dict() for e in result.pattern_evidence]
        if result.pattern_conflicts:
            receipt["pattern_conflicts"] = [e.as_dict() for e in result.pattern_conflicts]
        if a.infer_names:
            receipt["inferred_names"] = [asdict(h) for h in result.inferred_names]
            if result.inferred_names:
                print(
                    f"luavibes: {len(result.inferred_names)} labels inferred from bytecode",
                    file=sys.stderr,
                )
        if result.function != "main":
            receipt["selected_function"] = result.function
            receipt["capture_parameters"] = list(result.captures)
        receipt["diagnostics"] = [asdict(d) for d in result.diagnostics]
        receipt["source_sha256"] = hashlib.sha256((result.source + "\n").encode()).hexdigest()
        if a.strict:
            receipt["status"] = "refused"
            result.require_strict()
        if a.verify:
            check = verify(
                item.chunk,
                result,
                compiler=a.compiler,
                timeout=a.verify_timeout,
                table=table,
                protected=outputs,
                prefer_exact=a.strict,
                jit_history=a.verify_jit_history,
            )
            receipt.update(check.as_dict())
            if check.compiler and a.verify_report:
                try:
                    _protect(a.verify_report, (Path(check.compiler),))
                except LuaError:
                    self.report_blocked = True
                    raise
            if not check.passed:
                raise LuaError(f"verification {check.status}: {check.message}")
            if a.strict and check.status != "exact":
                receipt["status"] = "refused"
                receipt["comparison"] = check.status
                raise LuaError("strict verification requires matching executable fields")
            if not a.json:
                print(
                    f"luavibes: {receipt['file']} {item.offset:#x}: {check.status}: {check.message}",
                    file=sys.stderr,
                )
        if a.debug or a.strict or a.verify or a.source_map or a.symbols:
            for issue in result.diagnostics:
                if issue.severity == "warning" or a.debug:
                    print(f"luavibes: {receipt['file']} {item.offset:#x}: {issue}", file=sys.stderr)
        if result.source_map is not None:
            result.source_map["file"] = receipt["file"]
            if a.verify:
                result.source_map["verification"] = check.as_dict()
        return result.source, result.source_map

    def finish(self) -> None:
        a = self.args
        if a.verify and (a.json or a.verify_report):
            value: Any = self.reports
            if not a.recursive and len(self.reports) == 1:
                value = self.reports[0]
            text = json.dumps(value, indent=2, allow_nan=False)
            if a.verify_report and not self.report_blocked:
                _protect(a.verify_report, self.inputs)
                if a.verify_report.resolve() in self.claimed:
                    raise LuaError("verification report would overwrite another result")
                _output(a.verify_report, text, a.input)
            if a.json:
                print(text)


def _process(
    path: Path,
    run: _Run,
    table: OpcodeTable | None,
    output: Path | None,
    records: list[dict[str, Any]],
    batch: _Batch | None = None,
) -> int:
    args = run.args
    with mapped(
        sys.stdin.buffer.read() if path == Path("-") and not args.recursive else path
    ) as data:
        if args.mode == "assemble":
            dest = output
            if batch and output:
                if path.suffix.lower() != ".lasm" and not has_assembly_header(data):
                    return 0
                dest = batch.destination(output, ".luac")
            elif output is not None and output.is_dir():
                dest = output / (path.stem + ".luac")
            run.check(path, dest, None, batch, None)
            _output(dest, assemble(bytes(data)), path)
            return 1
        if args.include_unsupported and (unsupported := unsupported_format(data)):
            text = (
                f"raw offset={unsupported.offset:#x} file_size={unsupported.file_size} "
                f"status=unsupported format={unsupported.format}"
            )
            records.append(dict(file=str(path), **unsupported.metadata(), text=text))
            return 1
        items = _chunks(data, args, table, path)
        if args.debug:
            print(f"{path}: {len(data)} bytes, {len(items)} chunks", file=sys.stderr)
            for item in items:
                print(_meta(item), file=sys.stderr)
        if args.scan or args.mode == "info":
            for item in items:
                records.append(dict(file=str(path), **item.metadata(), text=_meta(item)))
            return len(items)
        if not items:
            if args.recursive:
                return 0
            raise LuaError("no valid Lua chunks found")
        mode = args.mode or ("extract" if args.extract else "dec")
        multiple = len(items) > 1
        directory = (
            args.extract
            or multiple
            or (not args.recursive and output is not None and output.is_dir())
        )
        if (
            multiple
            and not (args.verify and args.json and output is None)
            and (
                output is None
                or output.is_file()
                or (
                    not output.exists()
                    and output.suffix
                    and not args.recursive
                    and not args.extract
                )
            )
        ):
            raise LuaError(
                "multiple chunks, select --offset or specify an output directory with -o"
            )
        if args.export_symbols and multiple:
            raise LuaError("--export-symbols requires one target, use --offset")
        suffixes = {
            "dis": ".dis.txt",
            "assembly": ".lasm",
            "html": ".html",
            **commands.SUFFIXES,
            "dec": ".lua",
            "extract": ".luac",
            "export": ".symbols.json",
            "compare": ".diff.txt",
        }
        suffix = ".json" if args.json and mode != "dec" else suffixes[mode]
        if batch is not None and output is not None and not directory:
            output = batch.destination(output, suffix)
        failures = []
        for item in items:
            dest = output
            if directory and output is not None:
                tag = item.version.replace(".", "").lower().replace(" ", "_")
                dest = output / (
                    f"{item.chunk.sha256}.json"
                    if args.export_symbols
                    else f"chunk_{item.offset:08x}_{tag}{suffix}"
                )
            receipt: dict[str, Any] = dict(
                file=str(path),
                offset=item.offset,
                version=item.version,
                chunk_sha256=item.chunk.sha256,
                passed=False,
                executed=False,
                status="failed",
            )
            if args.verify:
                run.reports.append(receipt)
            try:
                chunk = item.chunk
                ref = None
                if args.symbols:
                    try:
                        ref = symbol_file(args.symbols, chunk)
                    except MissingSymbols:
                        if args.strict or not (args.recursive or multiple):
                            raise
                        receipt["symbols"] = None
                        if args.debug:
                            print(f"luavibes: {path}: no matching symbol file", file=sys.stderr)
                sidecar = run.sidecar(path, dest, multiple)
                run.check(path, dest, sidecar, batch, ref)
                if ref is not None:
                    chunk = apply_symbols(chunk, ref, table=table)
                    item = replace(item, chunk=chunk)
                    assert chunk.symbols
                    receipt["symbols"] = asdict(chunk.symbols)
                    print(
                        f"luavibes: {path} {item.offset:#x}: candidate symbols from {ref}",
                        file=sys.stderr,
                    )
                result: str | bytes
                doc = None
                if mode == "extract":
                    result = bytes(data[item.offset : item.offset + item.length])
                elif mode == "html":
                    result = explorer(
                        chunk,
                        table=table,
                        function=args.function,
                        name=path.name,
                        infer_names=args.infer_names,
                        jit_live_tables=args.jit_live_tables,
                    )
                elif mode == "assembly":
                    result = render_assembly(data, chunk, table)
                elif mode == "dis":
                    result = disassemble(
                        chunk,
                        table=table,
                        as_json=args.json,
                        function=args.function,
                        children=not args.no_children,
                        raw=args.raw,
                    )
                elif mode in commands.SUFFIXES:
                    result = commands.show(chunk, table, args)
                elif mode == "compare":
                    other = load(args.compare, version="luau" if args.luau else None)
                    if other.offset + other.length != args.compare.stat().st_size:
                        raise LuaError("--compare expects one complete reference chunk")
                    diffs = difference(
                        chunk, other, function=args.function, children=not args.no_children
                    )
                    result = (
                        json.dumps(diffs, indent=2, allow_nan=False)
                        if args.json
                        else difference_text(diffs)
                    )
                elif mode == "export":
                    donor = load(args.export_symbols)
                    if donor.offset + donor.length != args.export_symbols.stat().st_size:
                        raise LuaError("--export-symbols expects one complete donor chunk")
                    mapping = symbol_map(chunk, donor)
                    apply_symbols(chunk, mapping, table=table)
                    result = json.dumps(mapping, indent=2, allow_nan=False)
                else:
                    result, doc = run.recover(
                        item,
                        table,
                        receipt,
                        tuple(p for p in (path, ref, dest, sidecar, args.verify_report) if p),
                    )
                if sidecar is not None and doc is not None:
                    map_text = json.dumps(doc, indent=2, allow_nan=False)
                    if dest is not None and sidecar != Path("-"):
                        assert isinstance(result, str)
                        _write_pair(dest, result, sidecar, map_text)
                        continue
                    if sidecar == Path("-") and dest is not None:
                        _output(dest, result, path)
                        _output(None, map_text, path)
                        continue
                    _output(sidecar, map_text, path)
                if not (dest is None and args.verify and args.json):
                    _output(dest, result, path)
            except (OSError, ValueError, OverflowError) as exc:
                if receipt.get("passed") and receipt["status"] != "refused":
                    receipt["status"] = "output-error"
                receipt.update(passed=False, message=str(exc))
                if not multiple:
                    raise
                failures.append(f"offset {item.offset:#x}: {exc}")
        if failures:
            raise LuaError("\n".join(failures))
        return len(items)


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    if args.pattern_catalog is not None:
        allowed = {"output", "json", "pattern_catalog", "pattern_profile"}
        if args.mode == "html":
            allowed.add("mode")
            if args.json:
                cli.error("choose --html or --json for the pattern catalog")
        if any(
            key not in allowed and val != cli.get_default(key) for key, val in vars(args).items()
        ):
            cli.error(
                "--pattern-catalog accepts a probe, --pattern-profile, --html or --json and -o"
            )
        try:
            if args.mode == "html":
                from .patterns.browser import pattern_browser

                result = pattern_browser(args.pattern_catalog, profile=args.pattern_profile)
            else:
                catalog = pattern_catalog(args.pattern_catalog, profile=args.pattern_profile)
                result = (
                    json.dumps(catalog, indent=2, allow_nan=False)
                    if args.json
                    else catalog_text(catalog)
                )
            output = None if args.output == Path("-") else args.output
            if output:
                root = Path(__file__).parent / "patterns"
                _protect(
                    output,
                    tuple(
                        root / name
                        for name in (
                            "catalog.json",
                            "rules.json",
                            "programs.json",
                            "browser.html",
                            "browser.css",
                            "browser.js",
                        )
                    ),
                )
            _output(output, result, Path(__file__))
            return 0
        except (OSError, ValueError, OverflowError) as exc:
            print(f"luavibes: {exc}", file=sys.stderr)
            return 1
    if args.pattern_profile is not None:
        cli.error("--pattern-profile requires --pattern-catalog")
    if args.verify_timeout is None:
        args.verify_timeout = 10
    if args.verify_jit_history:
        if args.compiler:
            cli.error("choose --compiler or --verify-jit-history")
        args.verify = True
    commands.configure(args, cli)
    if args.input is None and isinstance(args.source_map, Path):
        args.input, args.source_map = args.source_map, True
    if args.input is None:
        cli.error("an input is required")
    if args.mode in ("assemble", "assembly"):
        if args.function is not None or args.symbols:
            cli.error("assembly requires a complete chunk without imported symbols")
        if args.mode == "assemble":
            if not args.output or (args.output == Path("-") and sys.stdout.isatty()):
                cli.error("assembling requires -o FILE or an explicit -o - pipe")
            if (
                args.extract
                or args.offset is not None
                or args.lua_version
                or args.luau
                or args.opcode_table
            ):
                cli.error("--assemble takes the format and opcode layout from the listing")
    if args.output == Path("-"):
        args.output = None
    if args.input == Path("-") and args.source_map is True and not args.output:
        cli.error("standard input needs an explicit --source-map FILE or -o FILE")
    if args.compare:
        if args.opcode_table or args.symbols or args.compare == Path("-"):
            cli.error("--compare expects a reference file and unmodified native field layouts")
        args.mode = "compare"
    if args.export_symbols:
        if args.symbols or args.recursive or args.luau:
            cli.error("--export-symbols expects a single PUC-Lua or LuaJIT target and a debug dump")
        args.mode = "export"
    if args.raw:
        if args.mode not in (None, "dis") or args.extract or args.scan:
            cli.error("--raw requires disassembly")
        args.mode = "dis"
    if args.luau:
        if args.scan or args.opcode_table or args.symbols:
            cli.error("--luau has no signature scan, opcode override or symbol import")
        if args.mode is None and not args.extract:
            args.mode = (
                "dec"
                if (
                    args.verify
                    or args.verify_report
                    or args.annotate
                    or args.source_map
                    or args.strict
                    or args.infer_names
                    or args.no_patterns
                )
                else "dis"
            )
    metadata = args.scan or args.mode == "info"
    if args.include_unsupported and (
        not metadata or args.luau or args.extract or args.offset is not None
    ):
        cli.error("--include-unsupported requires --scan or --info with automatic detection")
    args.verify = bool(args.verify or args.verify_report)
    dec = not metadata and (args.mode == "dec" or (args.mode is None and not args.extract))
    if args.function is not None and (
        metadata or (args.extract and args.mode is None) or args.export_symbols
    ):
        cli.error("--function requires a prototype inspection or source output")
    if (
        args.no_children
        and args.mode not in ("dis", "compare")
        and args.mode not in commands.SUFFIXES
    ):
        cli.error("--no-children requires a prototype inspection mode")
    if args.no_patterns and not dec:
        cli.error("--no-patterns requires source output")
    if args.capture_layout and (not dec or args.function is None):
        cli.error("--capture-layout requires source output and --function")
    if args.infer_names and not dec and args.mode != "html":
        cli.error("--infer-names requires source or HTML output")
    if args.jit_live_tables and not dec and args.mode != "html":
        cli.error("--jit-live-tables requires source or HTML output")
    if not dec and (args.source_map or args.strict or args.verify):
        cli.error("--source-map, --strict and --verify require source reconstruction")
    if args.symbols and (metadata or (args.extract and not args.mode)):
        cli.error("--symbols requires decompilation, disassembly or SSA output")
    if args.compiler and not args.verify:
        cli.error("--compiler requires --verify")
    if not 0 < args.verify_timeout <= 600:
        cli.error("--verify-timeout must be positive and at most 600 seconds")
    if args.source_map == Path("-") and (
        not args.output or args.json or args.recursive or args.extract
    ):
        cli.error("--source-map - requires a single source output file with -o")
    if args.verify_report and args.verify_report.is_dir():
        cli.error("--verify-report requires a file")
    if args.scan and args.mode not in (None, "info"):
        cli.error("--scan lists metadata, use --extract for other modes")
    if args.extract and (not args.output or metadata):
        cli.error("--extract requires -o DIR and cannot be combined with --info")
    if args.annotate and (
        metadata or args.mode not in (None, "dec") or (args.extract and not args.mode)
    ):
        cli.error("--annotate requires decompilation")
    if args.json and not (
        metadata
        or args.mode in ("dis", "export", "compare")
        or args.mode in commands.SUFFIXES
        or args.verify
    ):
        cli.error("--json requires an inspection view or --verify")
    if args.recursive and not args.input.is_dir():
        cli.error("--recursive requires an input directory")
    if (
        args.recursive
        and not metadata
        and not args.output
        and not (args.verify and args.json and not args.source_map)
    ):
        cli.error("--recursive requires -o DIR")
    if args.recursive and args.output and args.input.resolve() == args.output.resolve():
        cli.error("the input and output directories must be distinct")
    if args.recursive and args.offset is not None:
        cli.error("--offset requires a single input")
    if (
        args.output
        and args.output.is_file()
        and (args.extract or (args.recursive and not metadata))
    ):
        cli.error("output must be a directory")
    run = _Run(args)
    try:
        if args.verify_report:
            run.check_history(args.verify_report)
            extra_paths = []
            if args.output:
                extra_paths.append(args.output)
            if isinstance(args.source_map, Path) and args.source_map != Path("-"):
                extra_paths.append(args.source_map)
            if args.source_map is True and not args.recursive:
                extra_paths.append(Path(str(args.output or args.input) + ".map.json"))
            _protect(args.verify_report, (*run.inputs, *extra_paths))
        table = OpcodeTable.read(args.opcode_table) if args.opcode_table else None
        records: list[dict[str, Any]] = []
        found = failures = 0
        if args.recursive:
            exclude = None
            if (
                not metadata
                and args.output
                and args.output.resolve().is_relative_to(args.input.resolve())
            ):
                exclude = args.output.resolve()
            maps_root = None
            if isinstance(args.source_map, Path):
                if args.source_map.is_file() or args.input.resolve().is_relative_to(
                    args.source_map.resolve()
                ):
                    cli.error("recursive maps require a separate directory")
                if args.source_map.resolve().is_relative_to(args.input.resolve()):
                    maps_root = args.source_map.resolve()
            paths = sorted(
                p
                for p in args.input.rglob("*")
                if not p.is_symlink()
                and p.is_file()
                and not (exclude and p.resolve().is_relative_to(exclude))
                and not (maps_root and p.resolve().is_relative_to(maps_root))
            )
            report = args.output if metadata else args.verify_report
            if report and report.is_file():
                identity = _identity(report)
                for p in paths:
                    if _identity(p) == identity and (
                        p.absolute() != report.absolute() or not _prior_report(p, args.verify)
                    ):
                        raise LuaError("report would overwrite a recursive input")
            map_root = args.output if args.source_map is True else args.source_map
            batch = (
                None
                if metadata or not args.output
                else _Batch(args.input, args.output, paths, map_root)
            )
            for path in paths:
                out = args.output / path.relative_to(args.input) if args.output else None
                before = len(run.reports)
                try:
                    found += _process(path, run, table, out, records, batch)
                except (OSError, ValueError, OverflowError) as exc:
                    if args.verify and len(run.reports) == before:
                        run.reports.append(
                            dict(
                                file=str(path),
                                status="failed",
                                message=str(exc),
                                passed=False,
                                executed=False,
                            )
                        )
                    print(f"luavibes: {path}: {exc}", file=sys.stderr)
                    failures += 1
        else:
            try:
                found = _process(args.input, run, table, args.output, records)
            except (OSError, ValueError, OverflowError) as exc:
                if args.verify and not run.reports:
                    run.reports.append(
                        dict(
                            file=str(args.input),
                            status="failed",
                            message=str(exc),
                            passed=False,
                            executed=False,
                        )
                    )
                run.finish()
                raise
        run.finish()
        if not found and not args.scan and not failures:
            raise LuaError("no valid Lua chunks found")
        if metadata:
            if (
                args.output is not None
                and args.output.exists()
                and any(args.output.samefile(row["file"]) for row in records if row["file"] != "-")
            ):
                raise LuaError("metadata output would overwrite an input")
            if args.json:
                for record in records:
                    del record["text"]
                obj = (
                    records[0]
                    if args.mode == "info"
                    and not args.scan
                    and not args.recursive
                    and len(records) == 1
                    else records
                )
                text = json.dumps(obj, indent=2)
            else:
                text = "\n".join(
                    (r["file"] + " " if args.recursive else "") + r["text"] for r in records
                )
            _output(args.output, text, args.input)
        return 1 if failures else 0
    except (OSError, ValueError, OverflowError) as exc:
        print(f"luavibes: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
