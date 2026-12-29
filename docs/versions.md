# Historical Lua and standalone Luau

## Identify the file

For a PUC-Lua or LuaJIT file, start with `luavibes --info file.luac`. For a file you already know is Luau, use `luavibes --luau --info file.luac`. Byte order and storage widths come from the serialized representation. Use the containing executable to identify a processor when possible. Different processors can emit identical standalone files.

| Producer | Format | Listing and assembly | Source recovery |
|---|---|---|---|
| Lua 2.4 | `1b 4c 75 61 23` | Yes | Yes |
| Lua 2.5 and 3.0 | `1b 4c 75 61 25` | Yes, shared format | Yes |
| Lua 3.1 | `31` after the Lua signature | Yes | Yes |
| Lua 3.2, 3.2.1 and 3.2.2 | `32` after the Lua signature | Yes, text and native numbers | Yes |
| Lua 4.0 and 4.0.1 | `40` after the Lua signature | Yes | Yes |
| Lua 5.0 through 5.0.3 | `50` after the Lua signature | Yes | Yes |
| Lua 5.1 through 5.5 | `51` through `55` | Yes | Yes |
| LuaJIT 2.0 and 2.1 | `1b 4c 4a` followed by dump revision 1 or 2 | Yes | Yes, see [dialects](dialects.md) |
| Luau revisions 1 through 14 | Explicit `--luau` | Yes | Ordinary language operations, with the limits below |
| Luau experimental revision 100 | Explicit `--luau` | Experimental, checked against 0.751 | No |

The Lua versions in this table describe formats read by the program. Every individual instruction sequence still needs to be representable by the requested output. The [official distribution archive](https://www.lua.org/ftp/) includes several early releases without a `luac` tool. The first inspected release with a writer was 2.4. It labels the format `0x23`. Lua 2.5 and 3.0 share a version marker, so LuaVibes reports `2.5-3.0` unless a version was explicitly supplied. It does not infer a unique patch release from a shared header.

## Unsupported signatures

An input starting with the Fate/Z marker, including one after an interpreter line ending within the first 4,096 bytes, has no supported instruction decoder. Decompilation, extraction and disassembly remain unavailable. The default scan lists parsed chunks only.

```sh
luavibes --info --include-unsupported --json script.lua
luavibes --scan --recursive --include-unsupported --json rootfs -o inventory.json
```

With this option a matching file gets one metadata entry based on its leading signature. The entry has `status` set to `unsupported`, `format` set to `Fate/Z`, the marker's absolute `offset` and the total `file_size` in bytes. The chunk `length` and Lua `version` remain null. This mode makes no assumptions about the payload. In Python, `luavibes.unsupported_format(path_or_bytes)` returns the same identification or `None`.

## Stack programs

```sh
luavibes -d --raw tests/fixtures/legacy/x86-2.4-debug.luac
luavibes --functions tests/fixtures/legacy/mips64-3.2.2-native.luac
luavibes --cfg tests/fixtures/legacy/x86-4.0-strip.luac -o blocks.dot
luavibes --html tests/fixtures/legacy/ppc64-4.0.1-debug.luac -o history.html
luavibes --dec tests/fixtures/legacy/x86_64-4.0.1-debug.luac --verify -o restored.lua
luavibes --ssa-dump --json tests/fixtures/legacy/x86-3.1-debug.luac
```

- Use `pc` for the one-based row number within the function. `byte` is the zero-based position in the function's original code vector. The `offset` in JSON is the absolute position in the input file. A jump distance in bytes can span a different number of rows.
- Lua 2.x and 3.0 use linked name records. The reader follows each relocation chain, assigns a local constant ID and attaches it to every use. A compiler's transient symbol-table indices are unavailable. Function pointer slots are treated as placeholders. Their bytes survive assembly.
- The `STACK` and `ARGS` or `VARARGS` rows describe the two header bytes in a 3.1 or 3.2 code vector. The names of small-operand 3.1 instructions can encode the operand. Lua 3.2 supports `LONGARG` prefixes. Local debug events record a line and a name or an end marker.
- Lua 3.1 and 3.2 use big-endian sizes even when numbers use native little-endian storage. The `variant` field describes the numbers. `stack32-text` has `number_size` zero. Early formats without a recorded stack size use zero in the common model.
- Lua 4.0 stores string and number constants separately. The JSON listing gives each one a `pool` and a unique `K` index. The printed instruction retains the compiler's original pool-relative operand. Line deltas and sparse PC positions expand to one source position per instruction.

The reader propagates stack depth along both edges of each branch. JSON `stack_before`, `stack_after` and `stack_taken` describe the incoming, fall-through and taken frames. Each `top` counts the fixed entries. A true `open` means a variable-length result list begins there. A missing frame can indicate a return, a jump without fall-through or unreachable code. If `stack_analysis_error` is present, use the raw disassembly. A stack join with different incoming depths stops source recovery.

Source recovery maps stack positions to temporary registers and computes SSA over that normalized program. Each recovered statement retains its original byte offset. Debug events on source lines in 3.x remain in `--locals`. They do not identify exact instruction-level scopes. Lua 4.0 records those scopes explicitly. The output uses the [original language grammar](https://www.lua.org/manual/4.0/manual.html), including `%name` copied captures, `arg` for variadic arguments, and the old two-variable table loop. Use a matching compiler. A newer Lua interpreter can reject or reinterpret these constructs.

For 2.4 through 3.0 an exported function uses a named global declaration. The earliest lexers lack decimal byte escapes. Recovery declines null bytes and strings without a lossless UTF-8 source spelling in those formats. The normalized frame is limited to 255 slots and a historical compiler can impose a smaller local-variable limit. Macro settings that change field flush widths are absent from the wire format. The defaults follow the reference builds. Use lossless [assembly](assembly.md) when source cannot represent an input.

Several historical behaviors affect recovered text.

- The early compiler resets main-program local names after each named function. Generated temporaries end before the next declaration, and any remaining stack entries keep their order.
- Lua 3 uses distinct tag methods for `>`, `>=`, `<` and `<=`. A comparison can return a tag method's actual result. Pre-5.0 `not` produces `1` or `nil`.
- The 3.1 and 3.2 decimal readers round differently. LuaVibes tests numeric spellings with the matching arithmetic. Lua 3.2's default text dump saves 16 significant digits, so precision lost before loading cannot be recovered. Verification also requests a native numeric dump with `-n`. The receipt reports `native_number_status` and `text_redump_status`. A second rounding can produce a structural result when the native values agree and the differences are entirely explained by that conversion.
- Lua 4.0 can thread an empty-loop path directly to an enclosing loop or past an alternative branch. The source emitter checks that the physical loop words agree with the resolved destinations. Unreachable nested functions appear in disabled blocks, with placeholder captures labeled in the source and map.

The compiler check compares native stack listings and pools first. For differing encodings it checks the normalized functions, constants, calls, returns and arithmetic. It selects 3.0 for the shared 2.5–3.0 marker, 3.2.2 for 3.2, and 4.0.1 for 4.0. Supply `--lua-version 2.5` or an explicit matching `--compiler` when the producer is known. Historical symbol import is independent of the stack analysis and remains unavailable for these early formats.

## Lua 5.0

```sh
luavibes -d tests/fixtures/legacy/armv7-5.0-debug.luac
luavibes tests/fixtures/legacy/x86_64-5.0.3-strip.luac \
  --symbols tests/fixtures/legacy/ppc64-5.0.3-debug.luac \
  --source-map -o capture.lua --verify
```

The [5.0 writer](https://www.lua.org/source/5.0/ldump.c.html) serializes the debug records, constants and child functions before the code. Both four-byte and eight-byte storage for 32-bit instructions are supported. The high bits of an eight-byte instruction must be zero. The [instruction layout](https://www.lua.org/source/5.0/lopcodes.h.html) places the destination register in the high bits, and mixed register/constant operands begin the constant range at 250.

The source emitter accounts for the explicit subtraction and jump before a numeric loop, the initial jump to a `while` condition stored after the body, the implicit `arg` table in variadic functions, and 32-element table flushes. A 5.0 loop can share a captured variable across iterations. An unreachable test after a constant short circuit can contain a dead back edge. When the emitter omits that test, an `unreachable-condition` diagnostic records its PCs. The full instructions remain in `--annotate` and `--disasm`. Run recovered source with a matching language version if using trusted examples. Later Lua versions can parse the same text with different behavior.

## Luau

```sh
luavibes --luau tests/fixtures/luau/v07-table.luac
luavibes --luau --dec tests/fixtures/luau/v14-shared.luac -o shared.luau
luavibes --luau --functions --json tests/fixtures/luau/v14-shared.luac
luavibes --luau -f '#0' --dec tests/fixtures/luau/v14-shared.luac
luavibes --luau --html tests/fixtures/luau/v12-closure.luac -o luau.html
```

Luau uses a version byte without a fixed signature. Searching an arbitrary container for that byte would return many unrelated matches. Supply a known offset with `--luau --offset N`. A standalone CLI input must end at the end of its single chunk. The Python API `load_luau(path_or_bytes, offset=0)` returns the parsed offset and length.

Each prototype retains its native zero-based `id`. Path selection additionally accepts `#ID`. A prototype can be shared after compiler inlining. Repeated uses of one `DUPCLOSURE` constant can share a function value. LuaVibes binds a zero-capture constant once. With ordinary copied values it can generate a factory that checks the captured values using raw equality. A self-capture, unusual environment change or distinct lexical parent can require different handling. The listing presents it once. When the source needs two closure instances, the emitter can bind them in separate lexical contexts and map both occurrences to the original instructions. The listing includes every `AUX` word and `PREPVARARGS`, even when the upstream compiler's text printer hides them. Version 12 can omit a zero feedback count in a sized prototype without an inlining cost. The reader requires the declared record end in that case.

Use `--luau --dec` for source. The source backend translates supported native operations into register instructions for analysis. It reconstructs import paths, ordinary calls, method calls, numeric and generic loops, table templates, conditional jumps, copied captures and shared upvalues. Fast calls use their ordinary fallback call sequence. Type annotations and original spelling are unavailable. Type data remains in the JSON listing. Unusual environment changes, function identity, userdata behavior, coverage counters and profiler observations can differ. Luau 8 integer literals and vector constants require compatible language and runtime settings. Class-specific instructions and unsupported intrinsics stop recovery with a diagnostic. Revision 100 is experimental. Recheck its [upstream layout](https://github.com/luau-lang/luau/blob/658989e5a686c2983fc47bbf28c20a4733aef232/Common/include/Luau/Bytecode.h) when switching compiler builds. Symbol import currently targets PUC-Lua register chunks and LuaJIT.

`--luau --verify` looks for a matching reference compiler or accepts `--compiler /path/to/luau-compile`. The local driver uses the [recorded revision switches](../src/luavibes/luau/profiles.py). The upstream CLI has its own format defaults and must pass a probe. The receipt identifies the optimization level used for the comparison. The verifier can retry at other optimizer levels. With the reference driver it matches the optional call feedback mode on revisions 12 and 13 and can try all optimization and coverage combinations when coverage instructions are present. Where a native layout cannot be lowered, exact native comparison can still work on supplied source text. Experimental revision 100 remains inspection-only. Exact comparison includes native fields. A structural result compares normalized functions, calls, constants, returns and operations. Optimizations can change the result of these checks. Neither grade establishes behavioral equivalence.

## Build and repeat

```sh
python tools/build_legacy.py --all
python tools/check_legacy.py --all
python tools/build_luau.py --test-vm
python tools/check_luau.py
python tools/check_luau_behavior.py --seeds 30
```

Use `--offline` on the two builders after the archives are cached. The historical builder uses the pinned Linux GCC toolchains. The Luau builder requires GNU C++17 on Linux. Its default compiler-only driver links the compiler and bytecode components. The optional test runtime is separate, used only with the short generated programs in the behavior check. The CLI never executes a reconstructed function. No external files enter the behavior generator.

The historical build set includes the published compiler sources in [legacy.json](../toolchains/legacy.json). Lua 2.4 has a fixed four-byte pointer field in its writer. It is built for x86 and ARMv7. The test interpreter initializes its standard I/O streams when opening the library so modern C libraries can compile it. This adjustment does not change the compiler or the VM. Other historical releases are built for all seven targets. The 3.1 reference uses the documented native number mode on LP64 because its portable double writer assumes 32-bit longs. The original 3.2 compiler stopped on an ordinary example during listing. That attempt is excluded from successful results. The 3.2 format is compared against the 3.2.1 and 3.2.2 maintenance releases.

Ten [pinned Luau compilers](../toolchains/luau.json) produce 15 formats including the experimental one. The listing gate checks emitted words, printed mnemonics, selected operands, line numbers and labeled jumps. The behavior test compiles the original and reconstructed text with the same 0.751 test runtime. Its inputs include reconstructions from older compilers. It does not claim to execute historical Luau runtimes.

### Recursive Luau selection

Use `--luau --recursive` for a directory of Luau dumps. The revision byte alone can resemble a tab, a newline or the letter `d` in text. For revisions 4 and later, the batch reader checks the type version too. Files named `.luac` or `.luauc` with a recognized revision still report an invalid type tag. Standalone `--luau` input receives the full format checks regardless of filename.
