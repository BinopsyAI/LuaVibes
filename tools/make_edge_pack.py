#!/usr/bin/env python3
"""Create a portable diagnostic corpus from reviewed or generated programs only."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

from build_dialects import CROSS_JIT, JIT, LNUM, OUT
from check_dialects import JIT_CASES, LNUM_CASES, V21_CASES
from check_releases import OUT as PATCHES
from edge_programs import EARLY_RETURN, NESTED_EXITS, NIL_FIELDS, frame_limits, wide
from stress import program
from targets import ARTIFACTS, RELEASES, ROOT, TARGETS, TOOLS, digest
from validate import execute, source_hashes, trusted

from luavibes import __version__, decompile, disassemble, load


@dataclass(frozen=True)
class Producer:
    name: str
    directory: Path
    family: str
    runner: tuple[str, ...] = ()


def producers() -> list[Producer]:
    releases = json.loads((TOOLS / "official.json").read_text())
    results = []
    for release, sha in releases.items():
        directory = PATCHES / release
        receipt = json.loads((directory / "receipt.json").read_text())
        if receipt["archive"] != sha or any(
            digest(directory / n) != receipt[n] for n in ("lua", "luac")
        ):
            raise ValueError(f"unexpected compiler {release}")
        results.append(Producer("linux-x86_64-" + release, directory, release[:3]))
    for t in TARGETS.values():
        if t.name == "x86_64":
            continue
        for version, (release, _) in RELEASES.items():
            directory = ARTIFACTS / t.name / version
            files = json.loads((directory / "build.json").read_text())["sha256"]
            if any(digest(directory / n) != files[n] for n in ("lua", "luac")):
                raise ValueError(f"unexpected compiler {t.name} {release}")
            results.append(
                Producer("linux-" + t.name + "-" + release, directory, version, tuple(t.runner))
            )
    for name in (*LNUM, *JIT):
        target = CROSS_JIT.get(name)
        directory = OUT / name
        receipt = json.loads((directory / "build.json").read_text())
        if any(digest(directory / n) != h for n, h in receipt["files"].items()):
            raise ValueError(f"unexpected compiler {name}")
        results.append(
            Producer(
                name,
                directory,
                "JIT" if name in JIT else "5.1",
                tuple(target.runner) if target else (),
            )
        )
    results.append(Producer("compact54-le", ARTIFACTS / "x86_64/5.4", "5.4"))
    return results


def compare(case: tuple[Producer, str, bytes, bool]) -> tuple[dict[str, object], dict[str, bytes]]:
    t, name, source, strip = case
    directory = f"cases/{t.name}/{name}-" + ("strip" if strip else "debug")
    if t.family == "JIT":
        vm = [*t.runner, str(t.directory / "luajit"), "-joff"]
        compile_cmd = [
            *vm,
            "-e",
            'local f=assert(loadstring(io.read("*a"),"=sample"));'
            + "io.write(string.dump(f,"
            + str(strip).lower()
            + "))",
        ]
        run = [*vm, "-"]
    else:
        compile_cmd = [
            *t.runner,
            str(t.directory / "luac"),
            *(["-s"] if strip else []),
            "-o",
            "-",
            "-",
        ]
        run = [*t.runner, str(t.directory / "lua"), "-"]
    binary = execute(compile_cmd, source)[0]
    raw = binary[:15] + b"\0" + binary[31:] if t.name == "compact54-le" else binary
    if name == "shebang":
        raw = b"#!/usr/bin/lua\n" + raw
    chunk = load(raw)
    if chunk.stripped != strip or chunk.offset + chunk.length != len(raw):
        raise ValueError(f"bad layout for {directory}")
    listing = disassemble(chunk)
    recovered = (decompile(chunk) + "\n").encode()
    rebuilt = execute(compile_cmd, recovered)[0]
    expected = execute(run, binary)
    if execute(run, rebuilt) != expected:
        raise ValueError(f"behavioral mismatch for {directory}")
    info = {
        "compiler": t.name,
        "case": name,
        "stripped": int(strip),
        "format": chunk.header.variant,
        "endian": chunk.header.endian,
        "bytes": len(raw),
        "instructions": sum(len(p.code) for _, p in chunk.main.walk()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "directory": directory,
    }
    outputs = {
        directory + "/input.luac": raw,
        directory + "/disassembly.txt": (listing + "\n").encode(),
        directory + "/recovered.lua": recovered,
        directory + "/stdout.bin": expected[0],
    }
    if expected[1]:
        outputs[directory + "/stderr.bin"] = expected[1]
    return info, outputs


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("-j", "--jobs", type=int, default=4)
    args = cli.parse_args()
    revision = source_hashes()
    inputs = trusted()
    common = {
        k: inputs[k][1]
        for k in (
            "numeric",
            "threaded_break",
            "after_return",
            "high_capture",
            "conditions",
            "tuple_calls",
            "precedence",
            "side_effects",
            "scope",
            "open_flush",
            "legacy_excess",
            "ordered_stores",
        )
    }
    common.update(
        shebang=inputs["numeric"][1],
        nested_exits=NESTED_EXITS,
        early_return=EARLY_RETURN,
        nil_fields=NIL_FIELDS,
        adjacent_label=program(596, "loop"),
        frame_limits=frame_limits(),
        wide_results=wide(185, False),
        wide_varargs=wide(162, True),
    )
    sources = dict(common)
    targets = producers()
    tasks: list[tuple[Producer, str, bytes, bool]] = []
    for t in targets:
        selected = dict(common)
        if t.family == "JIT":
            selected.update(JIT_CASES)
            if t.name != "luajit-v2.0":
                selected.update(V21_CASES)
        else:
            if t.name in LNUM:
                selected.update(LNUM_CASES)
            for k in (
                "goto_52",
                "for_restart_52",
                "close_exits_54",
                "integers_53",
                "metamethods_53",
                "close_54",
                "vararg_55",
                "globals_55",
            ):
                if inputs[k][0] <= t.family:
                    selected[k] = inputs[k][1]
        sources.update(selected)
        tasks.extend((t, k, v, strip) for k, v in selected.items() for strip in (False, True))
    filename = ROOT / "dist" / f"luavibes-{__version__}-edge-cases.zip"
    filename.parent.mkdir(exist_ok=True)
    tmp = filename.with_suffix(".tmp")
    rows = []
    checksums = {}
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:

        def add(name: str, data: bytes) -> None:
            info = zipfile.ZipInfo("edge-cases/" + name)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, data)
            checksums[name] = hashlib.sha256(data).hexdigest()

        for k, data in sources.items():
            add(f"sources/{k}.lua", data)
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            for r, files in pool.map(compare, tasks):
                rows.append(r)
                for k, data in files.items():
                    add(k, data)
                if len(rows) % 200 == 0:
                    print(len(rows), "cases verified", flush=True)
        index = io.StringIO()
        writer = csv.DictWriter(
            index, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
        add("index.tsv", index.getvalue().encode())
        if revision != source_hashes():
            raise ValueError("implementation, tests or fixtures changed during generation")
        add("revision.json", (json.dumps(revision, indent=2) + "\n").encode())
        add(
            "README.txt",
            f"""LuaVibes {__version__} compiler edge cases

{len(rows)} compiler and fixture combinations from {len(targets)} producers, including debug
and stripped inputs. Each directory in index.tsv holds input.luac, a native
instruction listing, recovered.lua and the reference output. Find the
original text under sources/<case>.lua. Use luavibes -d on any input.luac.
Only use a matching Lua implementation to execute the examples.

This collection uses generated and reviewed synthetic examples. It contains
no user firmware. compact54-le is a synthetic header substitution with
the original 5.4 compiler as the semantic oracle. The shebang case uses
a leading interpreter line. Checks compare the original and rebuilt
programs on the same VM, including standard error. The disassembly is
relative to the start of input.luac. Run sha256sum -c SHA256SUMS here.
""".encode(),
        )
        add("LICENSE", (ROOT / "LICENSE").read_bytes())
        add("NOTICE", (ROOT / "NOTICE").read_bytes())
        add("SHA256SUMS", "".join(f"{h}  {k}\n" for k, h in sorted(checksums.items())).encode())
    with zipfile.ZipFile(tmp) as z:
        if len(z.namelist()) != len(checksums):
            raise ValueError("duplicate entry")
        for k, h in checksums.items():
            if hashlib.sha256(z.read("edge-cases/" + k)).hexdigest() != h:
                raise ValueError(k)
    tmp.replace(filename)
    filename.with_suffix(".zip.sha256").write_text(f"{digest(filename)}  {filename.name}\n")
    print(len(rows), "cases from", len(targets), "producers in", filename)


if __name__ == "__main__":
    main()
