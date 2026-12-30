# Building on Linux

The installed Python library and CLI have no runtime dependencies outside Python 3.11+. The build scripts are separate developer tools. The bundled toolchain definitions target an **x86-64 Linux build host**. They do not install packages system-wide.

## Set up a checkout

Use a working native GCC toolchain, GNU Make, GNU binutils, a C development environment, `prlimit` from util-linux, and QEMU user-mode emulators in `PATH`. The emulators used are `qemu-i386`, `qemu-arm`, `qemu-aarch64`, `qemu-riscv64`, `qemu-ppc64` and `qemu-mips64`. No binfmt registration, container runtime or privileged chroot is required.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python tools/build_lua.py --all
python tools/build_targets.py --all
pytest
python tools/validate.py --all
```

The initial full build downloads roughly 750 MiB of archives. Allow several GiB for unpacked GCC sysroots, CPython object files, test environments and outputs. A single selected target can be built first.

```sh
python tools/build_lua.py --arch armv7,aarch64
python tools/build_lua.py --version 5.5 --arch aarch64
python tools/build_targets.py --arch armv7,aarch64
python tools/validate.py --arch armv7,aarch64
```

With no selectors the scripts use x86-64. `--arch` takes a comma-separated list of names from the compatibility table. `--version` selects Lua minor releases. `--all` selects the entire grid and rejects narrower selectors. `-j` controls build concurrency or the number of parallel validation workers.

## Inputs and provenance

| Input | Pins and source |
|---|---|
| PUC-Rio Lua 5.1.5, 5.2.4, 5.3.6, 5.4.9, 5.5.1 | SHA-256 values in `tools/targets.py` from the [official archive](https://www.lua.org/ftp/) |
| GCC 11.2.1 and Linux musl sysroots | `toolchains/SHA512SUMS`, a subset of the [musl.cc checksums](https://musl.cc/SHA512SUMS) |
| CPython 3.12.10 | [Python source release](https://www.python.org/downloads/release/python-31210/), SHA-256 in `tools/build_targets.py` |
| pytest 8.3.5 and its pure Python dependencies | `toolchains/wheels.sha256`, wheels from [PyPI](https://pypi.org/) |
| Independent compilers | `toolchains/references.json`, [LuaBinaries](https://luabinaries.sourceforge.net/) and [Debian](https://packages.debian.org/) |

The download cache is `.cache/sources/`. Every requested archive is verified against a pinned digest, including an existing cache entry. A mismatch fails the build. Move the bad file aside and rerun online to replace it. Preserve the cache if a pinned upstream URL becomes unavailable. For an offline host, transfer the verified archives under the same basenames, with a host toolchain and Python developer dependencies already installed.

```sh
python tools/build_lua.py --all --offline
python tools/build_targets.py --all --offline
python tools/build_lua.py --all --offline --force
```

The build skips previously verified results by default. `--force` requests a rebuild. A target CPython rebuild starts in an empty build directory, stages its standard library and packages in a fresh directory, then checks the interpreter ABI before replacing the previous installation. Build logs and the native build cache live below `.cache/`. The unpacked cross toolchains live under `toolchains/<triple>-cross/`. A musl loader link in each archive is made relative to its own sysroot.

## Outputs

```text
artifacts/
  <arch>/
    <version>/
      lua      luac       liblua.a
      lua.h    luaconf.h  lauxlib.h   lualib.h
      build.json          MUSL-COPYRIGHT
    python/
      bin/python3
      lib/python3.12/
      build.json          LICENSE     MUSL-COPYRIGHT
  validation/
    all/report.json
```

The Lua build uses each release's own source Makefile, GCC, static linking, POSIX support, deterministic archive flags and a fixed source date. Compiler options and artifact hashes are in each `build.json`. The build verifies ELF class, machine ID and endianness, checks ARM hard-float flags, runs `lua -v` and `luac -v`, and links and runs a separate C client of each `liblua.a`. The static tools do not need host shared libraries. Dynamic Lua C module loading is outside this build.

The Python build first bootstraps a matching build interpreter. It then compiles a static CPython for each target, copies the standard library and unpacks pinned pytest wheels. These are validation environments with a subset of optional CPython extensions. The RV64 build uses explicit non-PIE linking without linker relaxation. The script checks pointer size, byte order, Python version and pytest import inside each target.

## Run the CLI in a target environment

```sh
python tools/target_luavibes.py --arch armv7 -d tests/fixtures/chunks/ppc64-5.1-debug.luac
python tools/target_luavibes.py --arch mips64 --info tests/fixtures/chunks/x86-5.3-strip.luac
```

The wrapper supplies the target interpreter, Python home, project source path and QEMU as needed. It only starts the static analysis CLI. You can also use the installed host `luavibes` on the same inputs.

## Optional runtime comparisons

Use the [KVM guide](runtime.md) for the separate execution tool. The standard compiler comparison and static analysis do not require a guest. To reproduce the single-precision LNUM compiler evidence, run `python tools/runtime_engines.py lnum32-float` after the dialect build.

## Optional language tools

The [historical and Luau builders](versions.md) use pinned release archives. The Luau reference compiler requires GNU C++17. A separate optional text-based runtime checks only the locally generated Luau programs. The directory `.cache/` holds these build products. Neither the wheel nor the Linux runtime distribution contains the historical compilers, the Luau reference programs or the research source archives. `--html` uses the HTML, CSS and JavaScript assets packaged in the wheel. No web server is required.

## Compiler evidence

The wheel includes the [compiler database](patterns.md) and both offline viewers. Normal use requires no build toolchain. To regenerate the database, build the seven Linux targets and the optional historical, dialect, Luau and patch-release tools described in [validation](validation.md). Run `python tools/build_numeric.py --all` after installing the cross toolchains. This builds 32-bit numeric references for all 30 patch releases on the host and the five maintained releases on the other six targets. Run `python tools/build_patterns.py --check` to reproduce the checked-in data without replacing it.

## Release files

```sh
python -m build
python tools/package_release.py
```

The standard build produces a portable wheel and a source distribution. The combined Linux ZIP also contains `luavibes-0.7.2-patterns.html` for comparing compiler outputs without installing Python. The release packager checks the full validation report against the current implementation, test inputs, compiler pins and build manifests, then packages the separate Linux Lua and Python artifacts under `dist/` with checksums. The target archives unpack into the project directory. The compiler archives are separate cached inputs. The wheel does not include toolchains, test binaries or interpreters. Optional LNUM and LuaJIT compilers stay in the build cache. The instructions for rebuilding them are in [the dialect guide](dialects.md).

If the optional example collection has been generated, the release packager verifies and includes it. The same command writes a combined `luavibes-0.7.2-linux-release.zip` and a SHA-256 sidecar. Extract it and follow `START-HERE.txt` to install the wheel offline, open the samples and optionally unpack the Linux runtimes. Use `sha256sum -c SHA256SUMS` in the extracted directory to check the contents.
