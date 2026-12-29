"""Hardware-isolated and bounded execution transport for optional comparison tests.

QEMU gets a fixed virtual machine, immutable boot files and a private initramfs.
Only a framed serial result crosses back. Never fall back to host execution.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from runtime_engines import TARGET, check_static, engine_path
from targets import CACHE, ROOT, digest

# Debian 13.8 installer kernel, checked against the signed trixie Release file.
KERNEL_VERSION = "20250803+deb13u8"
KERNEL_SHA = "14159c607ad9762133db41e479dafecde1d6a5fe715a8d65d292a3262e4b6bed"
KERNEL_URL = (
    "https://deb.debian.org/debian/dists/trixie/main/installer-amd64/"
    + KERNEL_VERSION
    + "/images/netboot/debian-installer/amd64/linux"
)
BASE = CACHE / "runtime7"
KERNEL = BASE / "kernel" / "linux"
INIT_SOURCE = ROOT / "tools" / "runtime_init.c"
# Do not replace a boot image being used by a different checkout revision.
BOOT = BASE / "guest" / digest(INIT_SOURCE)
INIT = BOOT / "init"
DRIVER = ROOT / "tools" / "runtime_guest.lua"
MAX_PACKET = 1024 * 1024
MAX_RESPONSE = 256 * 1024
MAX_INPUT = 16 * 1024 * 1024
MAX_OUTPUT = 32 * 1024 * 1024
# Reserve room for the preamble, trailer and a header per observation, even
# when tiny requests produce the largest permitted responses.
MAX_BATCH = min(1024, (MAX_OUTPUT - 64) // (MAX_RESPONSE + 64))


def _check_kernel() -> None:
    if KERNEL.is_symlink() or not KERNEL.is_file() or digest(KERNEL) != KERNEL_SHA:
        raise ValueError("missing or incorrect runtime guest kernel, prepare it first")


def prepare_vm(*, offline: bool = True) -> None:
    """Build trusted PID 1. Only explicit setup may download the kernel or toolchain."""
    if not sys.platform.startswith("linux") or os.uname().machine != "x86_64":
        raise ValueError("the KVM runner needs Linux x86-64")
    if not KERNEL.exists() and not offline:
        KERNEL.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with urllib.request.urlopen(KERNEL_URL, timeout=90) as response:
            data = response.read(32 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != KERNEL_SHA:
            raise ValueError("runtime guest kernel checksum mismatch")
        with tempfile.NamedTemporaryFile(dir=KERNEL.parent, delete=False) as f:
            f.write(data)
        os.replace(f.name, KERNEL)
    _check_kernel()
    TARGET.install(offline)
    BOOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    flags = ["-Os", "-Wall", "-Wextra", "-Werror", "-static", "-s"]
    with tempfile.TemporaryDirectory(dir=BOOT) as folder:
        dest = Path(folder) / "init"
        subprocess.run(
            [TARGET.tool("gcc"), *flags, str(INIT_SOURCE), "-o", str(dest)],
            check=True,
            timeout=60,
            cwd=folder,
            env={"LC_ALL": "C", "PATH": os.defpath, "TMPDIR": folder},
        )
        check_static(dest)
        dest.replace(INIT)
        (BOOT / "init.sha256").write_text(digest(INIT_SOURCE) + " " + digest(INIT) + "\n")


@dataclass(frozen=True, slots=True)
class Reply:
    status: int
    output: bytes


def parse_results(data: bytes, count: int) -> list[Reply]:
    """Reject incomplete, reordered, oversized or extra output without displaying guest bytes."""
    if not 1 <= count <= MAX_BATCH or len(data) > MAX_OUTPUT:
        raise ValueError("invalid guest result size")
    marker = b"LV7 BEGIN\n"
    if not data.startswith(marker):
        raise ValueError("guest did not return the protocol header")
    pos = len(marker)
    result = []
    for i in range(count):
        m = re.compile(rb"LV7 ([0-9]{1,4}) ([0-9]{1,3}) ([0-9]{1,6})\n").match(data, pos)
        if not m:
            raise ValueError("malformed guest record")
        index, status, length = map(int, m.groups())
        if index != i or status > 302 or length > MAX_RESPONSE or (status and length):
            raise ValueError("invalid guest record")
        pos = m.end() + length
        if pos > len(data):
            raise ValueError("truncated guest record")
        result.append(Reply(status, data[m.end() : pos]))
    if data[pos:] != b"LV7 END\n":
        raise ValueError("unexpected or incomplete guest response")
    return result


def initramfs(profile: str, packets: list[bytes]) -> bytes:
    """Write newc with constant filenames. Guest input is always file content."""
    if (
        not 1 <= len(packets) <= MAX_BATCH
        or any(len(packet) > MAX_PACKET for packet in packets)
        or sum(map(len, packets)) > MAX_INPUT
    ):
        raise ValueError("runtime batch exceeds guest limits")
    if INIT.is_symlink() or (BOOT / "init.sha256").read_text().split() != [
        digest(INIT_SOURCE),
        digest(INIT),
    ]:
        raise ValueError("guest init does not match its build")
    check_static(INIT)
    engine = engine_path(profile)
    out = bytearray()
    serial = 0

    def add(name: str, mode: int, data: bytes = b"", major: int = 0, minor: int = 0) -> None:
        nonlocal serial
        serial += 1
        fields = (serial, mode, 0, 0, 1, 0, len(data), 0, 0, major, minor, len(name) + 1, 0)
        out.extend(b"070701" + b"".join(b"%08x" % i for i in fields))
        out.extend(name.encode("ascii") + b"\x00")
        out.extend(bytes(-len(out) % 4))
        out.extend(data)
        out.extend(bytes(-len(out) % 4))

    for d in ("dev", "sandbox", "input"):
        add(d, stat.S_IFDIR | 0o555)
    add("dev/console", stat.S_IFCHR | 0o600, major=5, minor=1)
    add("dev/ttyS0", stat.S_IFCHR | 0o600, major=4, minor=64)
    add("dev/null", stat.S_IFCHR | 0o600, major=1, minor=3)
    add("init", stat.S_IFREG | 0o500, INIT.read_bytes())
    add("sandbox/vm", stat.S_IFREG | 0o555, engine.read_bytes())
    add("sandbox/driver.lua", stat.S_IFREG | 0o444, DRIVER.read_bytes())
    if profile.startswith("luajit"):
        add("jit", stat.S_IFREG | 0o400)
    for i, packet in enumerate(packets):
        add("input/" + str(i), stat.S_IFREG | 0o400, packet)
    add("TRAILER!!!", 0)
    out.extend(bytes(-len(out) % 512))
    return gzip.compress(out, compresslevel=1, mtime=0)


def run_guest(profile: str, packets: list[bytes], *, timeout: int = 120) -> list[Reply]:
    """Run a fresh KVM guest. Each packet is evaluated by a separate guest process."""
    if not sys.platform.startswith("linux") or os.geteuid() == 0:
        raise ValueError("run the KVM transport as an unprivileged Linux user")
    if not 1 <= timeout <= 600:
        raise ValueError("unsupported VM timeout")
    qemu = shutil.which("qemu-system-x86_64", path=os.defpath)
    prlimit = shutil.which("prlimit", path=os.defpath)
    if not qemu or not prlimit:
        raise ValueError("qemu-system-x86_64 and prlimit are required")
    _check_kernel()
    image = initramfs(profile, packets)
    with tempfile.TemporaryDirectory(dir=BOOT) as folder:
        path = Path(folder)
        (path / "initramfs").write_bytes(image)
        command = [
            prlimit,
            "--core=0",
            f"--fsize={MAX_OUTPUT}",
            "--as=2147483648",
            f"--cpu={timeout}",
            "--",
            qemu,
            "-no-user-config",
            "-nodefaults",
            "-display",
            "none",
            "-monitor",
            "none",
            "-no-reboot",
            "-nic",
            "none",
            "-parallel",
            "none",
            "-serial",
            "stdio",
            "-machine",
            "q35,accel=kvm,usb=off",
            "-cpu",
            "host",
            "-smp",
            "1",
            "-m",
            "256",
            "-sandbox",
            "on,spawn=deny,obsolete=deny,elevateprivileges=deny,resourcecontrol=deny",
            "-kernel",
            str(KERNEL),
            "-initrd",
            "initramfs",
            "-append",
            "quiet loglevel=0 console=ttyS0,115200n8 rdinit=/init panic=-1 reboot=t",
        ]
        with tempfile.TemporaryFile(dir=folder) as out, tempfile.TemporaryFile(dir=folder) as err:
            proc = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                env={"HOME": folder, "TMPDIR": folder, "LC_ALL": "C", "PATH": os.defpath},
                timeout=timeout,
                cwd=folder,
                close_fds=True,
            )
            if proc.returncode != 0:
                raise ValueError(f"QEMU/KVM guest failed with status {proc.returncode}")
            out.seek(0)
            return parse_results(out.read(MAX_OUTPUT + 1), len(packets))
