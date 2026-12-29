"""Offline compiler matrix for the pattern catalogue and independent source checks."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import build_dialects
import build_legacy
import build_luau
import build_numeric
import check_releases
from check_legacy import compile_source, modes
from check_luau import compile_program
from pattern_probes import Probe, probes
from runtime_engines import compiler_path
from targets import ARTIFACTS, RELEASES, TARGETS, TOOLS, digest
from validate import execute

from luavibes import Chunk, load, load_luau


@dataclass(frozen=True, slots=True)
class Compiler:
    family: str
    release: str
    mode: str
    arch: str = "x86_64"
    revision: int = 0
    options: tuple[int, int, int] = (0, 0, 0)
    feedback: bool = False

    @property
    def version(self) -> str:
        if self.family == "luajit":
            historical = build_dialects.HISTORICAL.get(self.release)
            if historical:
                return historical[0].lua_version.removeprefix("LuaJIT ")
            return "2.0" if self.release == "luajit-v2.0" else "2.1"
        if self.family == "lnum":
            return "5.1"
        return self.release[:3]

    @property
    def name(self) -> str:
        tag = f"luau-{self.revision}" if self.revision else self.release
        return f"{self.family}/{tag}/{self.arch}/{self.mode}"

    def examples(self) -> Iterator[Probe]:
        return probes(self.version, jit=self.family == "luajit", luau=self.revision)

    @property
    def is_lnum32_float(self) -> bool:
        return self.family == "lnum" and self.release == "lnum32-float"

    def provenance(self) -> dict[str, Any]:
        """Check the local executable before use. Record portable source pins."""
        record: dict[str, Any] = dict(
            family=self.family, release=self.release, target=self.arch, mode=self.mode
        )
        if self.family == "legacy":
            if self.release == "3.2" or not build_legacy.matches(self.release, TARGETS[self.arch]):
                raise ValueError(f"missing verified legacy compiler for {self.name}")
            return record | dict(
                source=build_legacy.LEGACY[self.release], flags=modes(self.release)[self.mode]
            )
        if self.family == "puc":
            root = check_releases.OUT / self.release
            sha = json.loads((TOOLS / "official.json").read_text())[self.release]
            receipt = json.loads((root / "receipt.json").read_text())
            if receipt["archive"] != sha or digest(root / "luac") != receipt["luac"]:
                raise ValueError(f"unverified patch compiler {self.name}")
            return record | dict(source=sha)
        if self.family == "float32":
            target = TARGETS[self.arch]
            if not build_numeric.matches(self.release, target):
                raise ValueError(
                    f"build the numeric32 reference for {self.name} with tools/build_numeric.py --all"
                )
            stamp = json.loads(
                (build_numeric.directory(self.release, target) / "build.json").read_text()
            )
            return record | dict(
                source=stamp["source"],
                flags=stamp["flags"],
                number_bits=32,
                integer_bits=32 if self.version >= "5.3" else None,
            )
        if self.family in ("compact", "target"):
            base = ARTIFACTS / self.arch / self.version
            manifest = json.loads((base / "build.json").read_text())
            pin = RELEASES[self.version]
            if (
                pin != (self.release, manifest["archive_sha256"])
                or manifest["release"] != self.release
                or manifest["target"]["name"] != self.arch
                or digest(base / "luac") != manifest["sha256"]["luac"]
            ):
                raise ValueError(f"unverified target compiler {self.name}")
            return record | dict(source=pin[1], synthetic_header=self.family == "compact")
        if self.family == "luau":
            if not build_luau.matches(self.release):
                raise ValueError(f"unverified Luau compiler {self.name}")
            return record | dict(
                source=build_luau.PINS[self.release]["sha256"],
                revision=self.revision,
                flag=build_luau.PROFILES[self.revision][1],
                options=list(self.options),
                feedback=self.feedback,
                driver=digest(build_luau.DRIVER),
            )
        if self.is_lnum32_float:
            if self.arch != "x86_64":
                raise ValueError(f"unsupported target for {self.name}")
            path = compiler_path(self.release)
            stamp = json.loads(path.with_name("build.json").read_text())
            return record | dict(
                source=stamp["inputs"]["lua"],
                patches={
                    name: sha for name, sha in stamp["inputs"].items() if name.endswith(".patch")
                },
                flags=stamp["flags"],
                number_bits=32,
                integer_bits=32,
            )
        base = build_dialects.OUT / self.release
        exe = "luajit" if self.family == "luajit" else "luac"
        stamp = json.loads((base / "build.json").read_text())
        historical = (
            build_dialects.HISTORICAL.get(self.release) if self.family == "luajit" else None
        )
        if historical:
            writer, fr2 = historical
            files = stamp.get("files") if isinstance(stamp, dict) else None
            if (
                not isinstance(files, dict)
                or not writer.matches(stamp, fr2)
                or digest(base / exe) != files.get(exe)
            ):
                raise ValueError(f"unverified dialect compiler {self.name}")
            return record | dict(source=writer.sha256, flags=writer.flags(fr2))
        pins = json.loads((TOOLS / "dialects.json").read_text())
        expected = {name: row["sha256"] for name, row in pins.items()}
        expected["lua-5.1"] = RELEASES["5.1"][1]
        if stamp["inputs"] != expected or digest(base / exe) != stamp["files"][exe]:
            raise ValueError(f"unverified dialect compiler {self.name}")
        if self.family == "luajit":
            return record | dict(source=expected[f"luajit-v{self.version}"], flags=stamp["flags"])
        return record | dict(
            source=expected["lua-5.1"],
            patches={name: sha for name, sha in expected.items() if name.endswith(".patch")},
            flags=stamp["flags"],
        )

    def dump(self, text: str) -> bytes:
        """Use the same drivers and resource limits as the other compiler gates."""
        src = (text.rstrip() + "\n").encode()
        if not src or src[0] in (0, 27):
            raise ValueError("expected a text example")
        if self.revision:
            data, _ = compile_program(self.revision, src, self.options, feedback=self.feedback)
            return data
        abi = TARGETS[self.arch]
        stripped = self.mode == "strip"
        if self.family == "legacy":
            data, _ = compile_source(self.release, abi, src, modes(self.release)[self.mode])
        elif self.family == "luajit":
            exe = build_dialects.OUT / self.release / "luajit"
            # Beta3 uses the same boolean strip argument as LuaJIT 2.0.
            if self.version == "2.1" and not self.release.startswith("luajit-beta3-"):
                flags = '"ds"' if stripped else '"d"'
            else:
                flags = "true" if stripped else "false"
            driver = (
                'local s=io.read("*a");assert(s:byte(1)~=27);'
                'local f=assert(loadstring(s,"=probe"));'
                f"io.write(string.dump(f,{flags}))"
            )
            data = execute([*abi.runner, str(exe), "-joff", "-e", driver], src)[0]
        else:
            if self.is_lnum32_float:
                if self.arch != "x86_64":
                    raise ValueError(f"unsupported target for {self.name}")
                program = compiler_path(self.release)
            elif self.family == "lnum":
                program = build_dialects.OUT / self.release / "luac"
            elif self.family == "float32":
                program = build_numeric.directory(self.release, abi) / "luac"
            elif self.family == "puc":
                program = check_releases.OUT / self.release / "luac"
            else:
                program = ARTIFACTS / self.arch / self.version / "luac"
            cmd = [*abi.runner, str(program), *(["-s"] if stripped else []), "-o", "-", "-"]
            data = execute(cmd, src)[0]
            if self.family == "compact":
                data = data[:15] + b"\0" + data[31:]
        return data

    def compile(self, text: str) -> Chunk:
        data = self.dump(text)
        result = load_luau(data) if self.revision else load(data)
        if result.length != len(data):
            raise ValueError(f"unexpected bytes after {self.name} output")
        return result


def native_compilers() -> Iterator[Compiler]:
    """Include debug and stripped output, plus explicit Luau optimizer configurations."""
    for version, target in build_legacy.builds(False):
        if version != "3.2":
            for mode in modes(version):
                yield Compiler("legacy", version, mode, target.name)
    for mode in ("debug", "strip"):
        for release in json.loads((TOOLS / "official.json").read_text()):
            yield Compiler("puc", release, mode)
            yield Compiler("float32", release, mode)
        for name in (*build_dialects.LNUM, "lnum32-float"):
            yield Compiler("lnum", name, mode)
        yield Compiler("compact", RELEASES["5.4"][0], mode)
        for name in build_dialects.NATIVE_JIT:
            yield Compiler("luajit", name, mode)
    for rev, (tag, _) in build_luau.PROFILES.items():
        for opt, debug, cover in ((0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 2, 0), (1, 1, 2), (2, 2, 1)):
            for fb in (False, True) if rev in (12, 13) else (False,):
                mode = f"O{opt}g{debug}c{cover}" + ("fb" if fb else "")
                yield Compiler(
                    "luau", tag, mode, revision=rev, options=(opt, debug, cover), feedback=fb
                )


def cross() -> Iterator[Compiler]:
    for release, target in build_legacy.builds(True):
        if release == "3.2" or target.name == ("x86" if release == "2.4" else "x86_64"):
            continue
        for mode in modes(release):
            yield Compiler("legacy", release, mode, target.name)
    for mode in ("debug", "strip"):
        for arch in TARGETS:
            for release, _ in RELEASES.values():
                yield Compiler("target", release, mode, arch)
                if arch != "x86_64":
                    yield Compiler("float32", release, mode, arch)
        for name, target in build_dialects.CROSS_JIT.items():
            yield Compiler("luajit", name, mode, target.name)


def compilers() -> Iterator[Compiler]:
    """Every configured producer, including cross-built versions of the same release."""
    yield from native_compilers()
    yield from cross()
