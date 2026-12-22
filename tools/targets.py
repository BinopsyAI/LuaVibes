"""Pinned inputs and Linux target definitions shared by builds and checks."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "toolchains"
ARTIFACTS = ROOT / "artifacts"
CACHE = ROOT / ".cache"
SOURCES = CACHE / "sources"
RELEASES = {
    "5.1": ("5.1.5", "2640fc56a795f29d28ef15e13c34a47e223960b0240e8cb0a82d9b0738695333"),
    "5.2": ("5.2.4", "b9e2e4aad6789b3b63a056d442f7b39f0ecfca3ae0f1fc0ae4e9614401b69f4b"),
    "5.3": ("5.3.6", "fc5fd69bb8736323f026672b1b7235da613d7177e72558893a0bdcd320466d60"),
    "5.4": ("5.4.9", "2335b6c582a52654f94612bf10d2f4672805d05329aa6568b1d8cd9e5c6fb8e6"),
    "5.5": ("5.5.1", "1c4b4068d67061f2a2231ad2b5422e77acea1487ea9890f6320af614f4373dce"),
}


def sums(filename: str) -> dict[str, str]:
    return {f: h for h, f in (line.split() for line in (TOOLS / filename).read_text().splitlines())}


def digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def fetch(url: str, checksum: str, offline: bool) -> Path:
    """An offline cache still requires verification on every use."""
    SOURCES.mkdir(parents=True, exist_ok=True)
    path = SOURCES / url.rsplit("/", 1)[-1]
    algorithm = "sha512" if len(checksum) == 128 else "sha256"
    if path.exists():
        if digest(path, algorithm) != checksum:
            raise ValueError(f"bad checksum for {path}, remove it and retry")
        return path
    if offline:
        raise FileNotFoundError(f"offline cache is missing {path}")
    print(f"Fetching {url}", flush=True)
    with tempfile.NamedTemporaryFile(dir=SOURCES, delete=False) as out:
        tmp = Path(out.name)
        try:
            with urllib.request.urlopen(url, timeout=120) as stream:
                shutil.copyfileobj(stream, out)
            out.flush()
            if digest(tmp, algorithm) != checksum:
                raise ValueError(f"checksum mismatch for {url}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def unpack(archive: Path, into: Path) -> None:
    # Only called on verified, pinned archives. Use the data filter when available.
    with tarfile.open(archive) as stream:
        if hasattr(tarfile, "data_filter"):

            def relative_loader(member, destination):
                # musl archives reference the loader as /lib/libc.so inside the sysroot.
                if member.issym() and member.linkname == "/lib/libc.so":
                    member = member.replace(linkname="libc.so")
                return tarfile.data_filter(member, destination)

            stream.extractall(into, filter=relative_loader)
        else:  # Python 3.11 before the PEP 706 backport
            stream.extractall(into)


@contextmanager
def staged_tree(destination: Path) -> Iterator[Path]:
    """Build a fresh tree on the same filesystem and publish it only on success."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / destination.name
        yield staged
        if not staged.is_dir() or staged.is_symlink():
            raise ValueError(f"missing staged directory for {destination}")
        previous = Path(tmp) / ".previous"
        if destination.exists():
            destination.rename(previous)
        try:
            staged.rename(destination)
        except BaseException:
            if previous.exists():
                previous.rename(destination)
            raise


@dataclass(frozen=True)
class Target:
    name: str
    triple: str
    qemu: str
    bits: int
    endian: Literal["little", "big"]
    machine: int
    flags: str

    @property
    def directory(self) -> Path:
        return TOOLS / (self.triple + "-cross")

    @property
    def runtime(self) -> Path:
        return ARTIFACTS / self.name / "python"

    @property
    def runner(self) -> list[str]:
        return [self.qemu] if self.qemu else []

    def tool(self, name: str) -> str:
        return str(self.directory / "bin" / f"{self.triple}-{name}")

    def install(self, offline: bool) -> None:
        filename = self.directory.name + ".tgz"
        checksum = sums("SHA512SUMS")[filename]
        archive = fetch("https://musl.cc/" + filename, checksum, offline)
        stamp = self.directory / ".sha512"
        if stamp.exists() and stamp.read_text() == checksum and Path(self.tool("gcc")).is_file():
            return
        with staged_tree(self.directory) as staged:
            unpack(archive, staged.parent)
            if not (staged / "bin" / f"{self.triple}-gcc").is_file():
                raise ValueError(f"missing compiler in {filename}")
            (staged / ".sha512").write_text(checksum)

    def check_elf(self, path: Path) -> None:
        with path.open("rb") as stream:
            head = stream.read(64)
        if (
            len(head) < (64 if self.bits == 64 else 52)
            or head[:4] != b"\x7fELF"
            or head[4] != self.bits // 32
            or head[5] != (1 if self.endian == "little" else 2)
            or int.from_bytes(head[18:20], self.endian) != self.machine
        ):
            raise ValueError(f"{path} does not match {self.name}")
        if self.name == "armv7" and not int.from_bytes(head[36:40], "little") & 0x400:
            raise ValueError(f"expected ARM hard float for {path}")


TARGETS = {
    t.name: t
    for t in (
        Target("x86_64", "x86_64-linux-musl", "", 64, "little", 62, "-march=x86-64"),
        Target(
            "armv7",
            "armv7l-linux-musleabihf",
            "qemu-arm",
            32,
            "little",
            40,
            "-march=armv7-a -mfpu=vfpv3-d16 -mfloat-abi=hard",
        ),
        Target(
            "aarch64", "aarch64-linux-musl", "qemu-aarch64", 64, "little", 183, "-march=armv8-a"
        ),
        Target("x86", "i686-linux-musl", "qemu-i386", 32, "little", 3, "-march=i686"),
        Target(
            "riscv64",
            "riscv64-linux-musl",
            "qemu-riscv64",
            64,
            "little",
            243,
            "-march=rv64gc -mabi=lp64d",
        ),
        Target("ppc64", "powerpc64-linux-musl", "qemu-ppc64", 64, "big", 21, "-mbig-endian"),
        Target("mips64", "mips64-linux-musl", "qemu-mips64", 64, "big", 8, "-EB -mabi=64"),
    )
}


def arguments(
    parser: argparse.ArgumentParser, *, python_only: bool = False, validation: bool = False
) -> argparse.Namespace:
    parser.add_argument("--all", action="store_true", help="require all targets and versions")
    parser.add_argument("--arch", help="comma-separated targets: " + ", ".join(TARGETS))
    if not python_only:
        parser.add_argument("--version", help="comma-separated Lua versions, e.g. 5.1,5.5")
    if not validation:
        parser.add_argument("--offline", action="store_true")
        parser.add_argument(
            "--force", action="store_true", help="rebuild even if already up to date"
        )
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.all and (args.arch or getattr(args, "version", None)):
        parser.error("--all cannot be narrowed by --arch or --version")
    full = args.all or getattr(args, "cross_architecture", False)
    names = args.arch.split(",") if args.arch else list(TARGETS) if full else ["x86_64"]
    versions = args.version.split(",") if getattr(args, "version", None) else list(RELEASES)
    if set(names) - TARGETS.keys() or set(versions) - RELEASES.keys():
        parser.error("unknown target or version")
    args.targets = [TARGETS[n] for n in dict.fromkeys(names)]
    args.versions = list(dict.fromkeys(versions))
    return args


def run_logged(cmd: list[str], cwd: Path, log: Path, **kwargs) -> None:
    with log.open("ab") as stream:
        result = subprocess.run(cmd, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, **kwargs)
    if result.returncode:
        print(log.read_text(errors="replace")[-3500:])
        raise RuntimeError(f"{cmd[0]} failed, see {log}")
