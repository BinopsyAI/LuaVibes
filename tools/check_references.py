#!/usr/bin/env python3
"""Optional independent Debian and LuaBinaries compiler compatibility checks."""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

from targets import ARTIFACTS, TOOLS, fetch
from validate import execute, save_report, signature, source_hashes, trusted
from validation_worker import process


def main() -> None:
    revision = source_hashes()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    pins = json.loads((TOOLS / "references.json").read_text())
    cases = trusted()
    results = {}
    for filename, spec in pins.items():
        archive = fetch(spec["url"], spec["sha256"], args.offline)
        version = spec["version"]
        payload = (
            subprocess.check_output(["ar", "p", archive, "data.tar.xz"])
            if filename.endswith(".deb")
            else archive.read_bytes()
        )
        with tempfile.TemporaryDirectory() as tmp:
            compiler = Path(tmp) / "luac"
            with tarfile.open(fileobj=io.BytesIO(payload)) as src:
                member = next(m for m in src if m.isfile() and Path(m.name).name.startswith("luac"))
                stream = src.extractfile(member)
                if stream is None:
                    raise ValueError(f"missing compiler in {filename}")
                compiler.write_bytes(stream.read())
            compiler.chmod(0o700)
            count = 0
            for name, (minimum, source) in cases.items():
                if version < minimum:
                    continue
                for stripped in (False, True):
                    cmd = [str(compiler), *(["-s"] if stripped else []), "-o", "-", "-"]
                    chunk = execute(cmd, source, diagnostic=f"{filename}/{name}")[0]
                    text = execute([str(compiler), "-l", "-l", "-p", "-"], chunk)[0]
                    path = Path(tmp) / f"{name}.luac"
                    path.write_bytes(chunk)
                    _, source_out = process(path, version, signature(text), stripped, "little", 64)
                    execute([str(compiler), "-p", "-"], source_out.encode())
                    count += 1
            print(f"{filename}: {count} debug/stripped checks passed", flush=True)
            results[filename] = count
    output = ARTIFACTS / "validation/references.json"
    save_report(output, {"results": results}, revision)


if __name__ == "__main__":
    main()
