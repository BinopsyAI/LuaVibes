# Validation

The release suite executes only reviewed test programs and cases generated from fixed grammars. The optional [runtime comparison tool](runtime.md) runs explicitly selected inputs in separate guest processes. The analysis package does not import the build tools. Never put arbitrary samples into the trusted manifest.

## Commands

Run from the project root after the [build steps](build.md).

```sh
pytest
python tools/validate.py --arch armv7,aarch64
python tools/validate.py --arch x86_64 --version 5.5
python tools/validate.py --cross-architecture
python tools/validate.py --all
python tools/check_references.py --offline
python tools/build_numeric.py --all
python tools/check_numeric.py --all
python tools/check_large_chunks.py
python tools/stress.py --seeds 1000
python tools/check_upstream.py
python tools/check_releases.py
python tools/build_dialects.py --cross
python tools/build_dialects.py --jit-history
python tools/runtime_engines.py lnum32-float
python tools/check_dialects.py --cross --seeds 150
python tools/check_recovery.py --dialects --matrix
python tools/build_legacy.py --all
python tools/check_legacy.py --all
python tools/check_legacy_sources.py
python tools/build_luau.py --test-vm
python tools/check_luau.py
python tools/check_luau_behavior.py --seeds 70
python tools/build_patterns.py --check
python tools/check_patterns.py --all --training
python tools/check_community.py
python tools/check_inspection.py --all
python tools/make_edge_pack.py
```

Omit `--offline` on the first independent compiler run to populate the additional archive cache. `--all` includes cross-architecture validation. The separate `--cross-architecture` invocation also defaults to all targets and can be combined with `--arch` to check a smaller set. A selected subset is useful for iteration and cannot satisfy `tools/package_release.py`.

See the [recovery guide](recovery.md) for verification and line-map semantics. See the [0.2.1 review](review-0.2.1.md) for the behavior covered by the additional regressions.

## What counts as passing

1. Verify the official archive hashes and compare every ordinal, name and instruction mode to the pinned `lopcodes.c`. Require every mnemonic to appear in the test listings for each producer and version.
2. Require the matching GCC, static Python, `lua`, `luac`, library and headers. Inspect the ELF class, encoding and machine, compare build hashes and run both Lua tools. Check Python version, pointer width and byte order inside the target interpreter.
3. Compile all applicable trusted fixtures twice, with line/local metadata and with `-s`. Save the chunks, original stdout and stderr, and normalized `luac -p -l -l` results. Compare PC, line, mnemonic and numeric operands, omitting pointer addresses and presentation-specific comments.
4. Run the unit, container and CLI tests under each target Python. The launcher invokes the CLI module separately with the target runner so QEMU works without a host binfmt registration. A missing tool or skipped target test fails the run.
5. Parse, disassemble and decompile each producer's files with its own target Python. Recompile the recovered text with that producer's compiler and run the resulting trusted chunk under the matching Lua VM. Require successful exits and identical standard output and standard error.
6. Run every other target Python on those same chunks. Each must match the producer's compiler listing and generate byte-identical disassembly, source and source maps. Equal outputs share the producer's runtime comparison.
7. Reject a change to the implementation, tools, tests or fixtures while the matrix is running. Save results to `artifacts/validation/all/report.json`. Only a report with `status` equal to `passed` is a completed run.

The full grid has 35 local architecture/version combinations and 245 ordered producer/consumer/version combinations, including the local ones. The fixture counts below include both debug modes.

| Version | Opcodes | Cases per producer |
|---|---:|---:|
| Lua 5.1 | 38 | 130 |
| Lua 5.2 | 40 | 136 |
| Lua 5.3 | 47 | 146 |
| Lua 5.4 | 83 | 158 |
| Lua 5.5 | 85 | 162 |
| **Total** | **293** | **732** |

This gives 5,124 runtime comparisons and 35,868 target analyses. Each comparison covers the paths the fixture exercises. For example, a function defined but never called can still have its instructions checked and its recovered source compiled.

## Test inputs

- `tests/fixtures/trusted.json` pins the supported minimum version and SHA-256 of each executable source. `tools/validate.py` checks the file path and digest before any interpreter invocation. Runtime commands use an isolated working directory, explicit input, timeouts, CPU and virtual memory limits, bounded output files and disabled core dumps. These resource limits are for test reliability and do not make untrusted Lua safe to run.
- `runtime/` and `reference/` contain adaptations from the Pascal project's runtime and edge cases. Changes include supplying missing example globals, replacing address and elapsed-time prints with deterministic observations, calling returned functions, shortening the Life run and making printed iteration order reproducible. [NOTICE](../NOTICE) gives the original commit and license.
- `features/` contains additional cases for integer bounds, float representations, embedded NULs, closure lifetimes, control flow, metamethod argument order, varargs, multiple results and resource closing. A small extended-constant case is deliberate. For Lua 5.2 and later `tools/extended.py` replaces two adjacent loads in the reviewed fixture with a legal `LOADKX` and `EXTRAARG` referencing the same live constant. This exercises the large-index encoding without shipping hundreds of thousands of constants. The matching compiler lists the resulting instructions.
- `bytecode/shopcommon.luac` is a source-less sample. Tests compare its 818 instruction rows to the stored Lua 5.1 listing and validate its pinned digest. They do not run the sample or claim source-level behavioral equivalence.
- `chunks/` holds a small 70-file ABI corpus and SHA-256 digests of normalized compiler listings. `python tools/make_corpus.py` rebuilds it from `features/numeric.lua` after all compilers are built.
- `containers/` holds actual ELF, PE and Mach-O images, including a two-slice universal file. Each thin image carries two valid chunks with different byte orders and one false signature. `python tools/make_containers.py` rebuilds them with GCC, Clang, `lld-link` and `ld64.lld`. The container tests read the resulting files statically.
- `tools/stress.py` generates bounded boolean expressions, nested conditionals, table constructors, loops, closures with mutable captured values and functions returning multiple results. A trace function records operand evaluation order. A run with 1,000 seeds compares 60,000 outputs across the five native Lua releases and both debug modes.

## What the tests catch

An output can compile while omitting a function or moving an observable operation. The register-pressure cases explicitly compare the child function count and retain an otherwise unreachable string. The loop and boolean cases record calls in order. Wide assignments use up to 195 results, nil holes, and a counter that must be incremented exactly once. Additional probes cover 200 parameters and closures at the 60 or 255 upvalue limit. The large-input probe also checks the returned values at batch boundaries. The bytecode-only corpus lets these checks run independently of any user files.

## Compiler-derived patterns

Run `python -m pytest tests/regression/test_compiler_bindings.py` for focused comparisons of local lifetimes, operand order, multiple returns, and constructors. The tests compile authored programs with and without symbols, recover source with and without a source map, and compare executable fields after recompilation. Runtime cases use the matching interpreter to check observable results and side effects. The Lua 5.5 probes place a table at several frame depths to exercise list widths from one through 50. Sparse cases compare the length chosen by the same runtime as well as the indexed values.

`tools/build_patterns.py --check` repeats the controlled compilations and compares all three packaged resources byte for byte. The generator uses locally verified compiler builds. `tools/check_numeric.py --all` tests floating-point and integer width handling on all seven Linux targets. The default checks ARMv7 and PowerPC64. It requires the complete installation, including the patch releases, historical builders, dialects, cross targets and Luau profiles. See the [pattern guide](patterns.md) for the fingerprint contents and treatment of collisions.

`tools/check_patterns.py --all --training` runs separate comparisons for the calibration examples and independent source cases. It recompiles both baseline and pattern-guided source with the same producer. A lost exact result or an unsuccessful comparison fails the gate. Inspection-only cases are counted separately. The behavior comparisons execute only short local examples from `tools/pattern_cases.py` and their reconstructions. The tool checks that its portable fixtures reproduce the bytes in `tests/fixtures/compiler-patterns.json`. It saves the counts, option profiles and source digests in `artifacts/validation/patterns.json`.

## Recovery checks

`python tools/check_recovery.py` checks the architecture fixtures. Add `--dialects` after building the optional compilers and `--matrix` after the full matrix run. The complete set covers 822 inputs, checks both plain and annotated maps and validates their offsets and line tables. The debug pairs are tested as both a binary reference and a serialized symbol map. The report separates exact and structural comparisons and strict refusals. The target workers also check source-map digests for every producer and consumer pair.

## Native inspection and source export

`tools/check_inspection.py` reads 124 local examples covering the historical, Luau, LuaJIT, LNUM, compact and ordinary register layouts. It reassembles each chunk and checks graph reachability, block boundaries, branch targets, reference offsets, pool use sites, recorded scopes, SSA intervals, calls, source maps and viewer generation. It hashes outputs independently for each file. `--portable` repeats this corpus on all seven target Python builds. These checks require no Lua compiler.

Add `--all` in place of `--portable` after the full matrix, historical, dialect and Luau builds. The full inspection set includes the 732 x86-64 matrix examples. Each target Python analyzes all 856 inputs, and all 5,124 matrix outputs are separately reassembled on the host. Every eligible nested function is exported and submitted as text to a matching compiler. If `--infer-names` changes the text, LuaVibes also compares the compiled fields of the ordinary and suggested versions. No assembled input is executed by this script.

## Historical and Luau checks

The [version guide](versions.md) describes the separate reference toolchains and historical limits. `tools/check_legacy.py --all` covers 79 compatible reference configurations. For the 2.4 through 4.0.1 stack machines it compares original and recovered text on the matching interpreter, using [local examples](../tools/examples_stack.py) that cover branches, assignments, constructors, copied upvalues and calls. The 5.0 through 5.0.3 checks exercise every opcode on all seven targets. `tools/check_luau.py` compares listings, word boundaries, selected operands, source lines, branch targets and lossless round trips for all 15 Luau profiles. For programs eligible for recovery it also checks the annotated source and native positions. Class-specific programs and revision 100 must decline source recovery.

`tools/check_legacy_sources.py` submits only text to the matching compilers. It checks 240 source entries from the [official releases](https://www.lua.org/ftp/) and [lua4dec tests](https://github.com/styinx/lua4dec/tree/51c6e775d573d0cffec79a9c69459bec914d6570/tests/scripts) under 510 configurations. The first screen included 514 configurations. The 2.4 and 2.5 compilers stopped while recompiling one example in debug mode. Both copies of that file are excluded from the repeatable gate in all modes. The gate records those exclusions in its JSON. No downloaded example or resulting program is executed.

`tools/check_luau_behavior.py` uses fixed examples and six source generators across 14 Luau revisions and four debug and optimization configurations. It compiles both source texts on the same 0.751 test runtime using the same optimization, debug and coverage settings, then compares their traces. Original dumps from previous language versions are never loaded into that VM.

## Public-language examples

`tools/check_community.py` downloads seven pinned snapshots on the first run. Use `--offline` after that. [The input manifest](../toolchains/community.json) records the archives, selected paths, counts and digests of the accepted source selection and the original compiler declines. The script checks the selected member data in memory. It does not import the projects, invoke their build systems or execute their examples. The 1,234 distinct dialect and source pairs give 11,180 compilation attempts. An exact digest of each project's declined source, compiler and debug combinations catches any change to that set. The remaining 10,744 cases must pass byte preservation, control-flow construction, recovery, source mapping and a second compilation. For PUC-Lua the harness also compares the instruction rows with the issuing compiler's own printer. See the [research report](research.md) for how these projects were selected.

## Additional compiler checks

The optional [historical LuaJIT writers](dialects.md#historical-luajit-writers) cover LuaJIT 2.0 FR1 and LuaJIT 2.1 FR1 and FR2 on Linux x86-64. `tests/regression/test_jit_history.py` checks repeated dynamic names, byte strings, ordinary and nested constructors, selected compiler receipts and failure paths. Each exact comparison uses one complete native dump. The runtime tests use the current pinned VM and authored fixtures.

`tests/regression/test_unreachable.py` compares code skipped by `break`, `return` and `goto`. It checks the surviving expressions and their native instruction ranges, then forces garbage collection on live paths to check when weak references disappear.

- `tools/check_upstream.py` downloads five [official Lua test archives](https://www.lua.org/tests/) and checks their published SHA-256 hashes. It compiles all 146 Lua source files with and without debugging information, compares the decoded instruction sequences and recompiles the output. It never runs the downloaded programs. The suites used are 5.1, 5.2.2, 5.3.4, 5.4.9 and 5.5.1.
- `tools/check_releases.py` builds the 30 [official releases](https://www.lua.org/ftp/) from 5.1 through 5.5.1 listed in `toolchains/official.json`. It checks each release against its own compiler and interpreter. Lua 5.4.0 through 5.4.3 omit the k suffix for RETURN and TAILCALL in their listings. The comparison adapts the displayed suffix only. Runtime errors are compared explicitly and recorded separately from normal execution. In both debug modes 5.4.3 and 5.4.4 report the same iterator-close error on the original and recovered `iteration_close_54` program.
- The [dialect checks](dialects.md) include real LNUM and LuaJIT dumps and a synthetic compact Lua 5.4 preamble. The ordinary PUC-Lua grid remains a separate release requirement.
- The focused regression programs use high register numbers, long debug lifetimes, live phi inputs at a final instruction, unreachable closures, threaded loop exits, and variable-length result lists. `tools/edge_programs.py` generates wide assignments with nil holes to expose truncation or re-evaluation.

## Reconstruction review

`tests/regression/test_jit_layout.py` compares original and recompiled dumps from authored LuaJIT programs. It checks table lengths, individual entries, write order, fixed and open calls, the 255 to 256 key transition and native instruction spans. Loading both dumps matters because serialization can discard empty slots before the program runs.

`tests/regression/test_nested_constructors.py` exercises Lua 5.1, both LNUM profiles and the supported LuaJIT call layouts with debug information present and stripped. The runtime checks remove the global `select` function and compare call order, captured values, sparse table lengths and list entries with the original synthetic program. Other tests cover repeated constructors, wrapped source maps and ambiguous keys that must retain a diagnostic.

`tests/regression/test_output_review.py` compares generated programs with the pinned compilers and checks behavior on local examples. Cases cover predicate order, loop latches, reusing a captured variable, mixed table fields, open calls, large constant pools, empty parameter scopes, and individual source-map anchors. The suite also tests direct field assignments whose closures capture the destination table. `tests/regression/test_structural_evidence.py` includes negative controls for shifted or closed open lists, argument counts, swapped multiple-result widths and modifications to a packed result.

These checks cannot recover original names from stripped programs or prove semantic equivalence. A pair of dumps can agree on counts while differing in operand order, branch polarity or target identity. Inspect the listing alongside the source, particularly around conditional writes, helper calls and closure boundaries.

## Portable example archive

The [edge-case walkthrough](edge-cases.md) identifies individual instruction sequences, expected outputs and failure modes.

After running the build and release checks above, `python tools/make_edge_pack.py` assembles `dist/luavibes-0.7.1-edge-cases.zip`. It pairs each compiled input with a source fixture, an instruction listing, recovered Lua and the output of the original program. It verifies those outputs against the recompiled source before packaging. Its TSV index maps each case name to its directory and records compiler configuration, byte order, format, size and SHA-256.

The collection uses 30 x86-64 Lua releases, 30 additional PUC-Lua architecture/version combinations, seven LuaJIT configurations, two LNUM layouts and one synthetic compact header. The count is per producer and debug setting. Multiple compilers can emit identical bytes. The source comes from reviewed fixtures and fixed generators. No external firmware is included.

## Large stock chunks

`python tools/check_large_chunks.py` uses the unmodified native compilers to generate table constructors that exceed the short instruction encodings. It exercises the raw Lua 5.1 `SETLIST` continuation, and actual `LOADKX` instructions on 5.2 through 5.5. The largest input has 262,151 distinct table elements. The script compares compiler listings, recompiles recovered source and checks both length and selected elements. This standalone stress check needs more time and memory than the compact extended-constant fixture used throughout the target grid.

## Revision checks

The matrix and the optional validation tools record SHA-256 hashes of the code, harness, tests, fixtures and pinned input manifests. The matrix also checks the packaged Python and Lua trees before and after the run, including library files and executable permissions. The packager repeats those checks. Generated bytecode caches are excluded from both the fingerprint and the archive. The release packager checks the wheel and source archive against the working tree and excludes optional reports from other revisions. In the independent compiler, alternate numeric and large-input reports, the per-configuration data is under `results`. The adjacent `source_sha256` field identifies the tested files. The example archive records the same inputs in `revision.json`.

## Alternate numeric layouts

`python tools/check_numeric.py` builds temporary 32-bit-number variants for ARMv7 and big-endian PowerPC64 from the pinned source cache. Lua 5.1 and 5.2 use a float configuration. Lua 5.3 onward also use 32-bit Lua integers. The tool compares real debug and stripped compiler listings, recompiles recovered output and checks behavior on each target. It leaves the standard toolchain artifacts intact.

## Independent references

`tools/check_references.py` uses a separate compiler from each of [Debian](https://packages.debian.org/) and [LuaBinaries](https://luabinaries.sourceforge.net/) for each minor version. It verifies the downloaded archives against `toolchains/references.json` and uses only the compiler member. For each applicable fixture it compares the disassembly and recompiles the reconstructed source. These compiler-only checks are additional to the local and QEMU behavioral checks. Linux x86-64 and GNU `ar` are required.

## Development checks

```sh
pytest tests/unit tests/integration
pytest tests/regression
ruff check src tools tests
ruff format --check src tools tests
mypy src tools
```

The first command works with the checked-in corpus without a Lua build. The regression tests require the pinned x86-64 tools and the official source archive cache. Run `python tools/build_dialects.py` to include all optional native LNUM and LuaJIT cases. For the optional historical and Luau coverage, follow the [additional build steps](versions.md). The complete matrix additionally requires all the GCC sysroots, Python environments and QEMU tools. Test workers never substitute a host interpreter for a missing foreign target.
