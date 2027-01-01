# LuaVibes

LuaVibes is a Lua decompiler and disassembler for reverse engineering.

While analyzing firmware for MIPS and ARM devices, we kept finding compiled Lua scripts that our tools couldn’t handle. Support varied by Lua version, byte order and number format. We vibe-coded LuaVibes to fill those gaps in our own work. Now we’re sharing it so you can use it in yours.

LuaVibes disassembles PUC-Lua bytecode from **Lua 2.4 through 5.5**, **LuaJIT 2.0 and 2.1** and explicitly selected **Luau** dumps. It recovers source for the early stack and later register machines, supported LuaJIT operations and ordinary Luau 1–14 programs. The experimental Luau 100 class layout supports inspection and lossless listing round trips. See the [version guide](docs/versions.md) for supported layouts and limits.

The Python package uses only the standard library. It can locate and extract directly embedded chunks from ELF, Windows PE and Mach-O files. Analysis is static. The CLI never executes an input program. Optional verification sends generated text to a separate compiler.

## Upgrading to LuaVibes 0.7

Install the [current release](https://github.com/BinopsyAI/LuaVibes/releases/latest) or use the checkout below. Run `luavibes` or `python -m luavibes` and import the `luavibes` package. If you keep the optional reference compilers elsewhere, set `LUAVIBES_COMPILER_ROOT` to the directory containing their builds.

Generated assembly starts with `.luavibes 1`. JSON schema identifiers use the `luavibes.` prefix. Existing version-one assembly files and symbol maps from the 0.5 series remain valid inputs. Scripts that consume JSON should use the new identifiers.

## Install and try it

Use Python 3.11 or newer from the project root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
luavibes --help
```

The sample below is big-endian Lua 5.5 from PowerPC64. It works on a little-endian host without emulation.

```sh
luavibes -d tests/fixtures/chunks/ppc64-5.5-debug.luac
luavibes --disasm --json tests/fixtures/chunks/ppc64-5.5-debug.luac -o listing.json
luavibes tests/fixtures/chunks/ppc64-5.5-debug.luac -o recovered.lua
```

**`-d`, `--disasm` and `--dis` are equivalent.** The listing covers every nested function. The [opcode reference](docs/opcodes.md) lists ordinals and formats for the six Lua 5.x releases. It shows the instruction number, source line when available, mnemonic, numeric operands and resolved references.

```text
     3  [2]  EXTRAARG     0
     4  [2]  LOADI        1 0              ; write R1
     5  [2]  LOADK        2 0              ; write R2, K0=-12.5
```

## Explore a chunk

```sh
sample=tests/fixtures/chunks/ppc64-5.5-debug.luac
luavibes --html "$sample" -o program.html
luavibes --functions "$sample"
luavibes -d --raw -f main.0 "$sample"
luavibes --cfg --json "$sample" -o blocks.json
luavibes --strings "$sample"
luavibes --xref R1 "$sample"
luavibes --luau --dec tests/fixtures/luau/v14-shared.luac
```

Open `program.html` locally to follow branches, inspect registers and values, and navigate between source lines and byte offsets. It embeds the analyzed program. Keep it private when the original is private.

Use `--function main.0` on its own to recover a child. A function with captures is exported as a factory that accepts the missing values. The [inspection guide](docs/inspection.md) covers function paths, the offline viewer, graphs, string searches and the Python API. To rebuild a binary from an editable listing, use [lossless assembly](docs/assembly.md).

```sh
luavibes --assembly "$sample" | luavibes --assemble - -o - | cmp "$sample" -
```

The [research report](docs/research.md) and [catalog](docs/research/catalog.json) record the surveyed implementations, format references and integration decisions, including the LuaJIT method and constructor work in 0.5.0. Run `python tools/research_catalog.py --html research.html` to browse the catalog offline.

## Inspect compiler decisions

```sh
luavibes --patterns "$sample"
luavibes --patterns --json "$sample" -o evidence.json
luavibes --pattern-catalog
luavibes --pattern-catalog --html -o patterns.html
luavibes --pattern-catalog precision --html -o precision.html
luavibes --pattern-catalog gt.calls --pattern-profile "Lua 5.4"
```

Open `patterns.html` to compare two source forms, compiler versions or optimization levels side by side.

The [compiler pattern database](docs/patterns.md) records pairs of source examples and the native programs emitted by the pinned compilers. The **Patterns** tab in the HTML explorer links the examples to matching instructions. A compiler can emit identical code for `return 42` and `return 6 * 7`. LuaVibes keeps the resulting value and explains the ambiguity. A different pattern can preserve evidence of evaluation order, argument counts or a separate local binding.

Source recovery uses the packaged rules by default. Compare `luavibes --no-patterns "$sample"` with the normal result. Neither mode needs a compiler. Use `--verify` separately to compare the recovered code with a trusted compiler.

## Recovery checks

For Lua 5.1 through 5.5 and LuaJIT, LuaVibes uses register lifetimes, branch targets and the order of constant references to recover expressions and local bindings. An **exact** result means a matching compiler reproduced the executable fields. Several source expressions can produce that same bytecode. The [pattern guide](docs/patterns.md#how-registers-guide-recovery) shows how LuaVibes handles those cases.

Use a matching debug build to suggest names, generate a source map and ask a trusted compiler to check the reconstructed text.

```sh
luavibes tests/fixtures/chunks/ppc64-5.5-strip.luac \
  --symbols tests/fixtures/chunks/x86_64-5.5-debug.luac \
  --source-map recovered.map.json --verify-report check.json \
  --compiler artifacts/x86_64/5.5/luac -o recovered.lua
```

The compiler is optional. Build it as described in the [build guide](docs/build.md) or select your own trusted executable. The static verifier compiles only generated text. It never invokes the resulting function. `--strict` refuses known reconstruction risks. Combined with `--verify` it also requires matching executable fields. The [recovery guide](docs/recovery.md) explains candidate symbols, source positions, compiler selection, comparison levels and error handling.

For older LuaJIT 2.0 and 2.1 dumps, the instructions can match even when the compiler stores different table reservations or writes fields in a different order. With [historical reference writers](docs/dialects.md#historical-luajit-writers) installed, `--verify-jit-history` checks the same recovered text with each writer. The report keeps the default result and shows which compiler, if any, reproduced the complete program.

LuaJIT can trim trailing nil slots or change the order in which a loaded table visits its keys. LuaVibes recognizes local iteration and accounts for the loader's behavior on supported templates. If a caller will iterate a returned table, use `--jit-live-tables` to target the loaded order when running recovered source. This option also handles [sparse LuaJIT lists](docs/recovery.md#sparse-luajit-lists). The [dialect guide](docs/dialects.md#historical-luajit-writers) explains when this affects recompilation.

## Compare behavior in an isolated guest

A function can return a closure that holds private state. Use an [`invoke` sequence](docs/runtime.md#calling-returned-and-registered-closures) to exercise that state and compare each call's results and mutations.

When a nested function recompiles exactly in its module but differs after export, try `luavibes script.luac -f main.0 --capture-layout --verify`. For Lua 5.2 through 5.5 and LuaJIT this [export option](docs/recovery.md#preserving-capture-slots) recreates the enclosing slots recorded in the bytecode. Supply the captured values in their original order.

To get a starting set of arguments and captured values, run `python tools/check_runtime.py suggest script.luac --function main.0` in a source checkout. [Input suggestions](docs/runtime.md#suggesting-test-inputs) use static analysis. Review the JSON before running a comparison.

The optional [runtime comparison tool](docs/runtime.md) runs an explicitly selected Lua function and its reconstruction in separate processes inside a disposable KVM guest. It compares typed results, return counts, argument mutations and synthetic callback traces. Use `--line-events` to link observed execution to the original instruction offsets and recovered source. The tool is available from the source tree on Linux x86-64. It does not change the behavior of `luavibes --verify`.

## Command line

| Task | Command |
|---|---|
| Recover source to standard output | `luavibes script.luac` |
| Save recovered source | `luavibes --dec script.luac -o recovered.lua` |
| Import debug names and source lines | `luavibes script.luac --symbols debug.luac` |
| Map output lines to bytecode | `luavibes script.luac --source-map -o recovered.lua` |
| Decline known reconstruction risks | `luavibes script.luac --strict` |
| Verify with a compiler | `luavibes script.luac --verify --compiler /path/to/luac` |
| Check LuaJIT writer differences | `luavibes script.luac --verify-jit-history --json` |
| Compare two existing chunks | `luavibes --compare other.luac script.luac` |
| Export a matching symbol map | `luavibes script.luac --export-symbols debug.luac -o map.json` |
| Suggest names for stripped slots | `luavibes --infer-names script.luac` |
| Print the compiler comparison as JSON | `luavibes script.luac --verify --json` |
| Include disassembly comments | `luavibes --annotate script.luac` |
| Inspect a file offline | `luavibes --html script.luac -o program.html` |
| List functions or select one | `luavibes --functions script.luac` or `luavibes -f main.0 script.luac` |
| Disassemble | `luavibes --disasm script.luac` |
| Show instruction bytes and absolute offsets | `luavibes -d --raw script.luac` |
| Write a reversible listing | `luavibes --assembly script.luac -o program.lasm` |
| Assemble a listing | `luavibes --assemble program.lasm -o rebuilt.luac` |
| Save structured disassembly | `luavibes -d --json script.luac -o code.json` |
| Inspect the header and source name | `luavibes --info script.luac` |
| Draw native control flow or direct calls | `luavibes --cfg script.luac -o blocks.dot` or `luavibes --callgraph script.luac` |
| Inspect all call sites | `luavibes --calls script.luac` |
| List constants and string uses | `luavibes --constants script.luac` or `luavibes --strings script.luac` |
| Search string bytes | `luavibes --find print script.luac` or `luavibes --find-hex 00ff script.luac` |
| Locate cross-references | `luavibes --xrefs script.luac` or `luavibes --xref K2 script.luac` |
| Show recorded and inferred intervals | `luavibes --locals script.luac` |
| Inspect blocks, SSA values and lifetimes | `luavibes --ssa-dump script.luac` |
| Write diagnostics to standard error | `luavibes --debug script.luac` |
| Override a changed version byte | `luavibes --lua-version 51 script.luac` |
| Apply a custom opcode map | `luavibes -d --opcode-table custom.txt script.luac` |
| Process a directory tree | `luavibes --recursive scripts/ -o recovered/` |

Use `-` for standard input or output. `--luau` alone lists a known Luau file. Use `--luau --dec` to recover Luau source. `--json` is available for the inspection modes and compiler verification. `--infer-names` is optional. Its labels are hypotheses and can be reviewed in `--source-map` output.

### Recursive output

Use a separate destination for `--recursive`. LuaVibes skips symbolic links in the input tree and excludes the output subtree from batch conversion. A single `module.luac` becomes `module.lua`. If another input already needs that name, LuaVibes retains the input extension or appends a number. Multiple chunks in one input get their own subdirectory.

The CLI reports individual failures on standard error and continues processing other chunks. Exit status 1 means at least one operation failed. Inspect the diagnostics even if some output files exist.

### Embedded chunks

```sh
luavibes --scan tests/fixtures/containers/sample.so
luavibes --scan --json tests/fixtures/containers/universal.macho
luavibes --extract tests/fixtures/containers/sample.exe -o chunks/
luavibes --extract --dec tests/fixtures/containers/sample.dll -o recovered/
luavibes --disasm --offset 0x860 tests/fixtures/containers/sample.so
```

Scanning reports the container CPU, absolute file offset, parsed length, Lua version, representation and available source metadata. The sample ELF has two valid chunks and a deliberately false signature. Its first chunk is big-endian even though its container is x86-64.

Use `luavibes --recursive --scan --include-unsupported --json rootfs` to include files with a known [unsupported signature](docs/versions.md#unsupported-signatures). These entries carry `status: "unsupported"` and have no decoded instructions.

Use `--offset` for one chunk or `-o DIR` for multiple chunks. Plain `--extract` writes exact `.luac` byte ranges. Combining it with `--dec` writes source instead. Raw files require an explicit `--scan`, `--extract` or `--offset`. The scanner does not decompress, decrypt or emulate the container.

### Python API

```python
from luavibes import decompile, disassemble, listing, load, scan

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

## Firmware formats

The analyzer recognizes Lua 5.1 LNUM32 and LNUM64 integers, a compact little-endian Lua 5.4 header, and LuaJIT dump revisions 1 and 2. A leading shebang works with `load`, direct CLI input and recursive processing. The file offset is the start of the binary signature.

```sh
luavibes --info tests/fixtures/dialects/lnum32-strip.luac
luavibes -d tests/fixtures/dialects/jit-mips64-debug.luac
luavibes --disasm --json tests/fixtures/dialects/luajit-v2.0-strip.luac -o jit.json
luavibes tests/fixtures/dialects/compact54-le-debug.luac
```

Version 0.2.1 preserves ordered table writes, close scopes across loop exits, long expression chains, and the distinction between LNUM integers and floats. The [edge-case guide](docs/edge-cases.md) shows how to compare reconstructed code with the original compiler outputs.

See the [dialect guide](docs/dialects.md) for the wire layouts, LuaJIT limitations, and reproducible compiler checks.

## Compatibility

The main Lua 5.1–5.5 runtime distribution covers the following Linux targets. Additional historical and Luau reference compilers are separate development builds. The same decoder handles all supported CPUs. Numeric widths and byte order come from the chunk itself. A standalone chunk often cannot identify the CPU that produced it.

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

- The register readers support 32-bit instructions and four- or eight-byte numeric fields, including eight-byte storage for Lua 5.0 words. Historical stack and Luau formats have separate readers. Modified instruction sets without a compatible mapping and native machine code are outside these formats.
- Source recovery aims to preserve behavior. Original formatting, comments, stripped names and exact lexical scopes cannot always be recovered. Stack traces, names and line numbers in error messages, debug introspection and iteration over unordered keys may differ.
- Unusual control flow can retain labels, explicit temporary variables or helper functions. Some patterns cannot be reconstructed safely. In that case the CLI reports an error and `-d` remains useful. Unknown instructions retain their raw word in the listing.
- Treat recovered code as untrusted. Inspect it before deciding whether to run it.

## License and credits

LuaVibes is licensed under [AGPL-3.0-only](LICENSE). Third-party components retain their own licenses. See [NOTICE](NOTICE) for copyright notices and attribution for adapted materials.

We drew inspiration from many Lua decompilers, disassemblers and research projects. Our [credits and research notes](docs/research.md#credits) link to those projects and explain how they shaped LuaVibes.
