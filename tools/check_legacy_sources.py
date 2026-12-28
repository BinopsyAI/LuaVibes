#!/usr/bin/env python3
"""Compile-only comparisons of pinned official examples and Lua 4 test sources."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import tarfile
from collections import Counter
from collections.abc import Iterator
from zipfile import ZipFile

from build_legacy import LEGACY, matches
from check_legacy import compile_source, modes
from targets import ARTIFACTS, TARGETS, fetch
from validate import save_report, source_hashes

from luavibes import assemble, assembly, compare_chunks, load, reconstruct

REVISION = "51c6e775d573d0cffec79a9c69459bec914d6570"
ARCHIVE = f"https://codeload.github.com/styinx/lua4dec/zip/{REVISION}"
SHA256 = "27a60dc07a4740e38a2181259ca9884a6b35bcf8b2143ec36c96a4b38ed47be2"
# Do not retry the two historical compiler/input combinations that stopped
# during the first screen. Neither is counted in the repeatable gate.
OMITTED = {(v, "test/examples/complex/mandel.lua") for v in ("2.4", "2.5")}


def examples(offline: bool) -> Iterator[tuple[str, str, bytes]]:
    for release, sha in LEGACY.items():
        if release == "3.2":
            continue  # use 3.2.1 and 3.2.2
        archive = fetch(f"https://www.lua.org/ftp/lua-{release}.tar.gz", sha, offline)
        with tarfile.open(archive) as files:
            for entry in files:
                path = entry.name.partition("/")[2]
                if (
                    not entry.isfile()
                    or entry.size > 128000
                    or not path.endswith(".lua")
                    or not path.startswith(("test/", "etc/"))
                    or (release, path) in OMITTED
                ):
                    continue
                stream = files.extractfile(entry)
                if not stream:
                    raise ValueError(path)
                yield release, path, stream.read()
    with ZipFile(fetch(ARCHIVE, SHA256, offline)) as snapshot:
        if snapshot.comment.decode("ascii") != REVISION:
            raise ValueError("wrong Lua 4 sample revision")
        for member in snapshot.infolist():
            path = member.filename.partition("/")[2]
            if (
                path.startswith("tests/scripts/")
                and path.endswith(".lua")
                and member.file_size < 128000
                and member.external_attr >> 28 != 10
            ):
                yield "4.0.1", path, snapshot.read(member)


def check(case: tuple[str, str, bytes]) -> Counter[str]:
    v, path, source = case
    t = TARGETS["x86" if v == "2.4" else "x86_64"]
    if not matches(v, t):
        raise ValueError(f"missing historical build for {v}")
    if (
        not source.strip()
        or b"\0" in source
        or b"\x1b" in source
        or source.lstrip().startswith(b"#!")
    ):
        raise ValueError(f"expected plain source text in {path}")
    counts: Counter[str] = Counter()
    for mode, flags in modes(v).items():
        try:
            data = compile_source(v, t, source, flags)[0]
            c = load(data)
            if c.length != len(data) or assemble(assembly(data)) != data:
                raise ValueError("binary round trip differs")
            result = reconstruct(c, annotate=True)
            if not result.source_map or result.source.count("\n") + 1 != len(
                result.source_map["lines"]
            ):
                raise ValueError("wrong number of mapped lines")
            other = load(compile_source(v, t, result.source.encode(), flags)[0])
            outcome = compare_chunks(
                c,
                other,
                generated_functions=result.generated_functions,
                rebuilt_paths=result.rebuilt_paths,
            )
            if not outcome.passed:
                raise ValueError(outcome.message)
            counts[outcome.status] += 1
            counts["functions"] += len(result.source_map["functions"])
            counts["instructions"] += sum(len(p.code) for _, p in c.main.walk())
        except ValueError as exc:
            raise ValueError(f"Lua {v} {mode} {path}: {exc}") from exc
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("-j", "--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("choose a positive worker count")
    rev = source_hashes()
    cases = list(examples(args.offline))
    expected = sum(len(modes(v)) for v, _, _ in cases)
    if len(cases) != 240 or expected != 510:
        raise ValueError("unexpected historical source inventory")
    manifest = {f"{v}/{path}": hashlib.sha256(s).hexdigest() for v, path, s in cases}
    counts: Counter[str] = Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(check, cases):
            counts.update(row)
    if counts["exact"] + counts["structural"] != expected:
        raise ValueError("missing compiler comparisons")
    summary = dict(checks=expected, sources=len(manifest), status="passed", executed=0, **counts)
    print(summary)
    save_report(
        ARTIFACTS / "validation/legacy-sources.json",
        dict(summary, inputs=manifest, excluded=sorted(OMITTED)),
        rev,
    )


if __name__ == "__main__":
    main()
