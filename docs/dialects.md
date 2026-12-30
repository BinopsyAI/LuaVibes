# Embedded Lua layouts and LuaJIT

The package auto-detects the following layouts. No target interpreter is required for normal use. A leading `#!` line ending within the first 4096 bytes is accepted if a complete binary signature immediately follows. The parser measures length and alignment from the signature. A scan can find the same signature at an arbitrary offset.

| Format | Recognition | Handling |
|---|---|---|
| Lua 5.1 LNUM | Last header byte is 4 or 8 | Separate signed integer constants with tag 9, plus ordinary Lua numbers. The integer width is independent of `size_t`. |
| Compact Lua 5.4 | Observed 4/8/8 layout with a zero byte replacing the usual integer and floating-point sentinels | Read little-endian instructions and values, then check the prototype, main upvalue count and all references. Detection is limited to this observed layout. |
| LuaJIT 2.0 | `1b 4c 4a 01` | Dump revision 1 with its own opcode numbering. |
| LuaJIT 2.1 | `1b 4c 4a 02` | Dump revision 2 with FR1 and FR2 call frames, both byte orders and optional bit-operation instructions. |

For these dialects, the JSON header field `variant` is `standard`, `lnum32`, `lnum64`, `compact54-le`, `luajit-v1` or `luajit-v2`. LuaJIT listings have a separate `objects` pool for strings, table templates, cdata and child functions. The LuaJIT header flags are retained in `dump_flags`.

## How to inspect a dump

```sh
luavibes --info --json tests/fixtures/dialects/lnum64-debug.luac
luavibes --disasm tests/fixtures/dialects/jit-armv7-debug.luac
luavibes -d --json tests/fixtures/dialects/jit-mips64-strip.luac -o mips.json
luavibes --ssa-dump tests/fixtures/dialects/luajit-fr1-debug.luac
luavibes --annotate tests/fixtures/dialects/luajit-v2.1-debug.luac
```

```python
from luavibes import decompile, listing, load

chunk = load("tests/fixtures/dialects/jit-mips64-debug.luac")
assert chunk.is_jit and chunk.header.endian == "big"
first = listing(chunk)["functions"][0]["instructions"][0]
print(first["name"], first["operands"], first["roles"])
print(decompile(chunk))
```

## Format details

LuaJIT uses little-significance-first base-128 integers, a postorder prototype stream and a zero-length terminator. The first byte in an instruction word is the low eight bits after converting from the dump byte order. The decoder retains both the ABC and AD fields, signed short immediates, biased jumps and the original PC. GC constants are addressed in reverse wire order. Numeric constants can have an extra tag bit. Debug records have variable-width line deltas, terminated upvalue names and compressed local lifetimes.

The native disassembler operates directly on the dump. For SSA and source reconstruction the translator maps LuaJIT operations into the register semantics used by LuaVibes, records PC relocations, preserves the FR2 argument gap and handles table templates, open results and captures. A LuaJIT close instruction can branch to an appended copy of a return instruction. The translator reconnects that return to its original expression. The lifted instruction sequence is internal and is never sent to a Lua VM. `--ssa-dump` labels its normalized PC numbering explicitly.

The disassembler shows the function register, fixed argument range, open tail and result range for each call. For example, `CALLMT 1 3` under FR2 calls `R1` with the three fixed arguments in `R3..R5` followed by any results starting at `R6`. The gap at `R2` is part of the frame layout. The JSON fields `argument_base`, `fixed_arguments` and `open_arguments` describe the input. `result_count` is null for a call that produces an open result list and absent for a tail call. The `reads` and `writes` lists show potential registers inside the declared frame. They cannot determine the number of values in an open list at runtime.

`LOOP` and `ILOOP` mark a region. Their JSON rows report `region_end` and have no branch `target`. The assembly representation keeps the encoded displacement. A `TSETM` row shows the table register, the first destination index and the register holding the first value. Closure captures are displayed in the child's upvalue order.

A long string preview ends at an escape boundary and reports the full byte count. The constant pool and JSON hex value retain every byte. For specialized iteration, `ISNEXT` initializes an internal control slot and `ITERN` can advance it. A key-only loop can also write a value to an in-frame scratch slot. Inspect `control_register`, `scratch_register` and `result_count` separately. A generic iterator uses the copy on `ITERL`.

LuaJIT method recovery checks the definition read by both the receiver copy and field lookup. It also checks the two call operands, register lifetimes and the FR1 or FR2 argument position. A long constant pool can require `KSTR` followed by `TGETV` in place of `TGETS`. Both forms can recover `Build():render(Input()):finish(...)`. An ordinary `t.render(t, ...)` can observe a different receiver after an effectful lookup, so LuaVibes keeps its original operation order.

A literal can be split among a template, individual field stores and an open result list. LuaVibes uses the template's pool position as a clue to where the constant fields belong and reads the list offset from `TSETM`. The compiler can discard the placement of isolated `nil` entries and the order of unrelated constant fields. Where that information is ambiguous, equivalent source can produce a different pool layout. LuaVibes preserves the order of dynamic expressions. Conflicting keys or very sparse positions can still require separate assignments or a helper.

An open list can include explicit keys and a variable number of final values. The `TSETM` offset gives the number of preceding positions, including holes. LuaVibes keeps runtime writes in order if a computed index could alias a reserved field. It folds a final call or vararg expression only when it can account for the table's earlier uses. This avoids extra lookups of `select` in ordinary constructors.

LuaJIT trims trailing nils from a dumped array. Even an empty `TDUP` can allocate different storage from `TNEW`. LuaVibes checks candidate placements of constant numeric fields against the serialized array boundary and the compiler's table growth rules. It keeps calls and runtime writes in their recorded order. For example, `{f(), nil}` and `{f(), nil, nil}` can produce the same dump. One nil is enough to keep the call closed at a single result.

LuaJIT 2.0 can record a hash key whose value is nil. Resizing can remove that reservation. In a sparse, entirely constant constructor, an earlier value can be overwritten before any code runs and still affect the allocation. When recovering such a layout requires a temporary value, LuaVibes marks a `false` placeholder inline and reports `template-overwrite` at the native `TDUP`. The original value and the precise source spelling are unknown. An explicit nil in the recovered constructor can likewise represent an erased hole.

When a table has holes, several boundaries may be valid for `#t`. A LuaJIT dump can lose information about the original allocation. On the pinned builds, `local t={1,nil,4,x=2} print(#t)` can print 1 when parsed from source and 3 after an ordinary dump and reload. Compare two serialized programs when checking the recovered bytecode. No tool can infer the discarded allocation from identical dumps.

PUC-Lua custom opcode tables and `--lua-version` overrides do not apply to LuaJIT. Unknown instructions retain diagnostic words in listings. Runtime-only trace operations, private dump revisions, non-literal complex cdata and some unusual control flow can be unavailable for source recovery. Recovered FFI literals or newer bitwise syntax require a compatible LuaJIT compiler. The bytecode cannot recreate external environment or upvalue contents.

## Historical LuaJIT writers

LuaJIT 2.0 and 2.1 have separate dump revisions. Within each revision the writer can serialize a table in several ways. A constructor such as `{a=1, zz=f(2), foo=3}` can place the constants in a `TDUP` template and write `zz` with `TSETS`. A [change to the LuaJIT writer](https://github.com/LuaJIT/LuaJIT/commit/9cdd5a9479d2265f42dfefc17d068174969bbcff) retained nil-valued key reservations that earlier writers could omit. An otherwise identical program can therefore get a structural grade.

On Linux x86-64, run these commands from a trusted checkout.

```sh
python tools/build_dialects.py --jit-history
luavibes --verify-jit-history --verify-report comparison.json \
  tests/fixtures/dialects/luajit-fr1-debug.luac -o recovered.lua
```

The builder checks the source archive digests. It builds FR1 for LuaJIT 2.0 and both FR1 and FR2 for the two LuaJIT 2.1 references. Add `--offline` to use cached archives. The references stay in `.cache/dialects`. The [pinned revisions and flags](../src/luavibes/jit/profiles.py) are part of the source distribution.

| Reference | What the comparison checks |
|---|---|
| Default compiler | The normal `--verify` result, including exact template storage and pair order |
| [2.0, January 2024](https://github.com/LuaJIT/LuaJIT/tree/14987af80ab583514f19ef36d1023655324fc757/src) | Revision 1 before the writer saved nil-valued hash reservations |
| [2.1, January 2024](https://github.com/LuaJIT/LuaJIT/tree/5e5d542c9970c4e55235930e7f9b7b9b4e022531/src) | Deterministically sorted output from before the reservation change |
| [2.1.0-beta3](https://github.com/LuaJIT/LuaJIT/tree/8271c643c21d1b2f344e339f559f2de6f3663191/src) | Earlier output in physical table order |

The [Lua 5.1 rules for length](https://www.lua.org/manual/5.1/manual.html#2.5.5) allow multiple borders when an array contains holes. A table compiled directly from recovered source can have different spare capacity from a template reloaded from disk. This can change the number of values returned by `unpack(t)`, even after an exact recompile. Use [runtime comparisons](runtime.md#comparing-source-and-reloaded-bytecode) to exercise both cases.

LuaVibes applies the following adjustments only when the template and register stores establish the relevant layout. Each diagnostic records the native `TDUP` position.

| Diagnostic | What changed in the recovered source |
|---|---|
| `serialized-array-border` | Compile-time placeholders followed by keyed nils avoid spare hash storage in a growing sparse array. |
| `open-template-border` | A keyed nil reserves space before a final expanding call or vararg. The final expression stays open. |
| `closed-template-border` | Explicit numeric keys keep later single-valued fields outside the template's initial array. |
| `iterated-template` | An empty revision-1 template and ordered field writes preserve the initial hash layout for a table traversed with `pairs`. |

Explicit writes can change constant-pool indexes and instruction operands. Lua leaves [key traversal order](https://www.lua.org/manual/5.1/manual.html#pdf-next) unspecified. The recovered order can still vary across interpreters or runs. LuaVibes compares the actual recompiled fields and reports any difference.

LuaVibes models the physical order of string fields in little-endian LuaJIT 2.0 dumps and in older 2.1 dumps with unsorted keys and no reserved nil keys. It checks the complete sequence before moving literal pairs. Runtime expressions keep their original evaluation order. A retained nil reservation needs a matching dynamic field before the model can use it. A `template-order` diagnostic identifies inferred placement. Several source spellings can produce the same dump.

The parser grows a table as it reads fields. The dump reader knows the field count and allocates space up front. Even an exact recompile can therefore change what `next(t)` sees when the recovered text runs directly. For a fully literal string-keyed template, LuaVibes also models the reader's insertion order. When it detects local iteration through `pairs`, `next` or a generic loop, it targets the loaded order. Use `--jit-live-tables` for iteration outside the current function. A `template-iteration` diagnostic marks a difference between the two targets. A source spelling that preserves iteration can receive a structural grade.

Some literal orders work in memory and change again after another dump and reload. LuaVibes models that second load too. If either step would change the order, a supported record can use keys such as `[("name" .. "")]`. This generated expression keeps the key bytes intact. It makes the compiler allocate the hash part before inserting the fields in the order used by the reader. The diagnostic identifies these generated concatenations.

LuaJIT 2.0 can also store a mixture of constants and placeholders for runtime expressions. For example, `{g=f(), y=false, i=2}` can have a reserved slot for `g`. When the reader inserts that slot, the value is still nil. A different key may reuse it before `f()` runs. A source constructor that reserves the name while parsing can therefore visit a different key first.

For supported mixed records, `jit-record-order` identifies this risk or reports the replayed insertions. LuaVibes uses the recorded allocation, inserts the serialized fields, then preserves the order of runtime writes. It can use separate assignments for an unexposed local. A nested record can use a generated `store_field` function so expressions still see the previous binding. These transformations need no standard library functions. A returned record can opt in with `--jit-live-tables`.

An open final call needs a [different treatment](recovery.md#sparse-luajit-lists). The `jit-record-limit` diagnostic identifies cases where the layout remains uncertain. For example, a dump can reserve two array slots including slot zero, while the source compiler reserves at least three for a nonempty `TNEW` array. That difference can affect both `#t` and iteration after later writes.

Older writers can also omit the reserved keys of a nested record. A parent `TDUP` can refer to a later object slot than its child because the compiler finished parsing the child before interning the parent template. LuaVibes checks the surrounding object slots and the uses of both tables before nesting the fields. The `template-nesting` diagnostic identifies this case. Use `--jit-live-tables` to keep those dynamic writes separate when another function will iterate the returned table.

This model covers string records of up to 256 fields. Mixed numeric keys, erased nil fields, unknown runtime keys and other writer versions can remain ambiguous. A LuaJIT 2.1 dump containing only sorted keys may also lack the evidence needed to identify the older writer. The [verification report](recovery.md#compiler-selection) lists every compiler attempt, including unavailable builds.

For LuaJIT 2.1, `jit-traversal` marks a possible use of a record with several named fields through `pairs` or `next`. The check follows direct aliases and counts initial field writes within the allocation block. Unknown values can turn out to be nil. Calls through upvalues, merged aliases and later field writes can escape this check. The note is informational, so strict mode still accepts the source when there are no warnings. The source map and explorer point to the original allocation.

For example, a loop might collect the keys of a table of functions and join them into a string. The same keys can appear in a different sequence when running text directly, loading a dump or starting a new interpreter. An exact recompile can still show that difference. The live table option cannot guarantee a fixed sequence. If the sequence affects the result, compare several runs and a [separate dump replay](runtime.md). Keep the actual observed output when deciding whether two runs agree.

## Numeric values and global names

LNUM distinguishes integer `2` from floating-point `2.0`. The text listing and reconstructed source retain that distinction. The JSON constant type is `integer` or `number` respectively. The difference can affect arithmetic at large magnitudes.

Check `header.number_size` to distinguish single-precision numbers from doubles in an `lnum32` dump. On Linux x86-64, prepare the optional compiler for the little-endian Lua 5.1 layout with 4-byte integers, string lengths, instructions, and numbers.

```sh
python tools/runtime_engines.py lnum32-float
```

The helper builds from checksum-verified local archives. `--verify` checks the compiler's local build receipt before compiling recovered text. If the compiler is unavailable or the single-precision layout differs from the supported layout, supply a matching executable with `--compiler PATH`. Double-precision LNUM continues to use the existing dialect compiler lookup.

Compiler-pattern reports identify this layout as `Lua 5.1 lnum32 float32/i32`. The pattern builder and independent checks use the same verified single-precision build for debug and stripped output. They keep its evidence separate from the double-precision LNUM profiles.

Lua 5.1 and LuaJIT accept `goto` as a global identifier. LuaJIT also accepts high bytes in identifiers. The emitter can reproduce valid UTF-8 identifiers directly. If a byte sequence cannot round-trip through UTF-8, the recovered code indexes the current function's environment using an escaped byte string. It captures `getfenv` when the chunk begins, so assigning to that global later does not change the lookup. The `byte_global` diagnostic program intentionally contains Latin-1 bytes.

## Reproduction

These optional checks require GCC, Make and GNU patch. Install the main project first. To test the native variants, run the following from the checkout.

```sh
python tools/build_lua.py --arch x86_64 --version 5.4
python tools/build_dialects.py
python tools/check_dialects.py --seeds 150
```

Add the project's cross toolchains and QEMU to exercise real x86, ARMv7, AArch64 and big-endian MIPS64 LuaJIT binaries.

```sh
python tools/build_dialects.py --cross
python tools/check_dialects.py --cross --seeds 150
python tools/make_dialect_corpus.py
```

The 32-bit builds use a static i686 build helper. The Linux x86-64 build host must be able to run it. `--offline` on the build command reuses verified archives. `make_dialect_corpus.py` rebuilds the small synthetic fixtures used by pytest. It needs the optional cross builds as well as the standard x86-64 Lua 5.4 build.

The LNUM variants use the published Lua 5.1.5 source plus [OpenWrt's 24.10.0 Lua patches](https://github.com/openwrt/openwrt/tree/v24.10.0/package/utils/lua/patches). The compact 5.4 test uses a deliberately shortened header on a stock compiler output. No claim is made about the identity of its original vendor compiler. The [LuaJIT 2.0](https://github.com/LuaJIT/LuaJIT/tree/d7b8df8edd962bd5acb800c86be5ad88d407bd37/src) and [LuaJIT 2.1](https://github.com/LuaJIT/LuaJIT/tree/b82d612fe6d4d9901e63cb9fb9d7ddd201b03180/src) builds use pinned commits. `toolchains/dialects.json` records the standard downloads and SHA-256 digests. `check_dialects.py` compares native opcode names, fields and compiler listings before comparing behavior on trusted and generated cases.

## Repeated compiler comparisons

The pinned LuaJIT 2.1 reference compiler uses the [deterministic `string.dump` mode](https://luajit.org/extensions.html) when verifying recovered text. It retains debug records and gives stable hash-table template order for repeat compilations. The 2.0 driver uses its original boolean argument. `--compare` still reports the serialized order in the two files supplied by the caller.
