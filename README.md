# LuaDec

LuaDec reads **PUC-Rio Lua 5.1 through 5.5** and **LuaJIT 2.0/2.1** binary chunks, shows their instructions and reconstructs Lua source. The Python package uses only the standard library. It can also locate and extract directly embedded chunks from ELF, Windows PE and Mach-O files. All analysis is static. LuaDec never runs an input binary or passes input bytecode to a Lua VM. Optional verification uses a separate compiler process.

## Install and try it

Use Python 3.11 or newer from the project root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
luadec --help
```

The sample below is big-endian Lua 5.5 from PowerPC64. It works on a little-endian host without emulation.

```sh
luadec -d tests/fixtures/chunks/ppc64-5.5-debug.luac
luadec --disasm --json tests/fixtures/chunks/ppc64-5.5-debug.luac -o listing.json
luadec tests/fixtures/chunks/ppc64-5.5-debug.luac -o recovered.lua
```

**`-d`, `--disasm` and `--dis` are equivalent.** The listing covers every nested function. The [opcode reference](docs/opcodes.md) lists ordinals and formats for all five releases. It shows the instruction number, source line when available, mnemonic, numeric operands and resolved references.

```text
     3  [2]  EXTRAARG     0
     4  [2]  LOADI        1 0              ; write R1
     5  [2]  LOADK        2 0              ; write R2, K0=-12.5
```

## Recovery checks in 0.3.0

Use a matching debug build to suggest names, generate a source map and ask a trusted compiler to check the reconstructed text.

```sh
luadec tests/fixtures/chunks/ppc64-5.5-strip.luac \
  --symbols tests/fixtures/chunks/x86_64-5.5-debug.luac \
  --source-map recovered.map.json --verify-report check.json \
  --compiler artifacts/x86_64/5.5/luac -o recovered.lua
```

The compiler is optional. Build it as described in the [build guide](docs/build.md) or select your own trusted executable. Only generated text is compiled. LuaDec never runs that text. `--strict` refuses known reconstruction risks. Combined with `--verify` it also requires matching executable fields. The [recovery guide](docs/recovery.md) explains candidate symbols, source positions, compiler selection, comparison levels and error handling.

## Command line

| Task | Command |
|---|---|
| Recover source to standard output | `luadec script.luac` |
| Save recovered source | `luadec --dec script.luac -o recovered.lua` |
| Import debug names and source lines | `luadec script.luac --symbols debug.luac` |
| Map output lines to bytecode | `luadec script.luac --source-map -o recovered.lua` |
| Decline known reconstruction risks | `luadec script.luac --strict` |
| Verify with a compiler | `luadec script.luac --verify --compiler /path/to/luac` |
| Print the comparison as JSON | `luadec script.luac --verify --json` |
| Include disassembly comments | `luadec --annotate script.luac` |
| Disassemble | `luadec --disasm script.luac` |
| Save structured disassembly | `luadec -d --json script.luac -o code.json` |
| Inspect the header and source name | `luadec --info script.luac` |
| Inspect blocks, SSA values and lifetimes | `luadec --ssa-dump script.luac` |
| Write diagnostics to standard error | `luadec --debug script.luac` |
| Override a changed version byte | `luadec --lua-version 51 script.luac` |
| Apply a custom opcode map | `luadec -d --opcode-table custom.txt script.luac` |
| Process a directory tree | `luadec --recursive scripts/ -o recovered/` |

### Recursive output

Use a separate destination for `--recursive`. LuaDec skips symbolic links in the input tree and excludes the output subtree from batch conversion. A single `module.luac` becomes `module.lua`. If another input already needs that name, LuaDec retains the input extension or appends a number. Multiple chunks in one input get their own subdirectory.

The CLI reports individual failures on standard error and continues processing other chunks. Exit status 1 means at least one operation failed. Inspect the diagnostics even if some output files exist.

### Embedded chunks

```sh
luadec --scan tests/fixtures/containers/sample.so
luadec --scan --json tests/fixtures/containers/universal.macho
luadec --extract tests/fixtures/containers/sample.exe -o chunks/
luadec --extract --dec tests/fixtures/containers/sample.dll -o recovered/
luadec --disasm --offset 0x860 tests/fixtures/containers/sample.so
```

Scanning reports the container CPU, absolute file offset, parsed length, Lua version, representation and available source metadata. The sample ELF has two valid chunks and a deliberately false signature. Its first chunk is big-endian even though its container is x86-64.

Use `--offset` for one chunk or `-o DIR` for multiple chunks. Plain `--extract` writes exact `.luac` byte ranges. Combining it with `--dec` writes source instead. Raw files require an explicit `--scan`, `--extract` or `--offset`. The scanner does not decompress, decrypt or emulate the container.

### Python API

```python
from luadec import decompile, disassemble, listing, load, scan

chunk = load("tests/fixtures/chunks/armv7-5.4-debug.luac")
print(chunk.version, chunk.header.endian)
print(disassemble(chunk))
print(decompile(chunk))
rows = listing(chunk)["functions"][0]["instructions"]

for item in scan("tests/fixtures/containers/sample.so"):
    print(item.offset, item.length, item.version)
    print(decompile(item.chunk))
```

`load` accepts a path or bytes and an optional absolute `offset`. Strings in the chunk model are bytes so embedded NULs and non-UTF-8 strings survive. Use `listing` for a Python dictionary, or `disassemble(chunk, as_json=True)` for serialized JSON. Catch `LuaError` for malformed chunks and unsupported reconstruction. See [the library and format guide](docs/analysis.md) for indexes, analysis passes and custom mappings.

## Additional formats in 0.2

The analyzer recognizes Lua 5.1 LNUM32 and LNUM64 integers, a compact little-endian Lua 5.4 header, and LuaJIT dump revisions 1 and 2. A leading shebang works with `load`, direct CLI input and recursive processing. The file offset is the start of the binary signature.

```sh
luadec --info tests/fixtures/dialects/lnum32-strip.luac
luadec -d tests/fixtures/dialects/jit-mips64-debug.luac
luadec --disasm --json tests/fixtures/dialects/luajit-v2.0-strip.luac -o jit.json
luadec tests/fixtures/dialects/compact54-le-debug.luac
```

Version 0.2.1 preserves ordered table writes, close scopes across loop exits, long expression chains, and the distinction between LNUM integers and floats. The [edge-case guide](docs/edge-cases.md) shows how to compare reconstructed code with the original compiler outputs.

See the [dialect guide](docs/dialects.md) for the wire layouts, LuaJIT limitations, and reproducible compiler checks.

## Compatibility

The same decoder handles all supported CPUs. Numeric widths and byte order come from the chunk itself. A standalone chunk often cannot identify the CPU that produced it.

| Linux target | ABI | Lua 5.1.5 | 5.2.4 | 5.3.6 | 5.4.9 | 5.5.1 |
|---|---|---|---|---|---|---|
| `x86` | i686, 32-bit LE | ✓ | ✓ | ✓ | ✓ | ✓ |
| `x86_64` | x86-64, 64-bit LE | ✓ | ✓ | ✓ | ✓ | ✓ |
| `armv7` | ARMv7-A hard float, 32-bit LE | ✓ | ✓ | ✓ | ✓ | ✓ |
| `aarch64` | ARMv8-A, 64-bit LE | ✓ | ✓ | ✓ | ✓ | ✓ |
| `riscv64` | RV64GC LP64D, 64-bit LE | ✓ | ✓ | ✓ | ✓ | ✓ |
| `ppc64` | PowerPC64, 64-bit BE | ✓ | ✓ | ✓ | ✓ | ✓ |
| `mips64` | MIPS64 n64, 64-bit BE | ✓ | ✓ | ✓ | ✓ | ✓ |

The wheel is independent of native Lua and QEMU. For development, the [build guide](docs/build.md) covers pinned Linux GCC toolchains, an offline cache, static Lua builds and seven Python environments. The [validation guide](docs/validation.md) describes the reference listings, behavioral checks and full 245-combination test.

## Limits

- The PUC-Lua readers support 32-bit instructions and 4- or 8-byte numeric fields. LuaJIT dumps have a separate decoder. Luau, modified instruction sets without a compatible mapping, and native machine code are outside these formats.
- Source recovery aims to preserve behavior. Original formatting, comments, stripped names and exact lexical scopes cannot always be recovered. Stack traces, names and line numbers in error messages, debug introspection and iteration over unordered keys may differ.
- Unusual control flow can retain labels, explicit temporary variables or helper functions. Some patterns cannot be reconstructed safely. In that case the CLI reports an error and `-d` remains useful. Unknown instructions retain their raw word in the listing.
- Treat recovered code as untrusted. Inspect it before deciding whether to run it.

## License

LuaDec is distributed under [AGPL-3.0-only](LICENSE). [NOTICE](NOTICE) credits cLuaDecompiler and its adapted fixtures. Upstream Lua, LuaJIT, musl, CPython and test dependencies retain their own licenses. The Pascal project is independent and is not needed at build time or runtime.
