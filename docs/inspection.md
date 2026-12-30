# Inspect a program

Run the examples from the project directory with LuaVibes on your path. All these views work offline. A matching compiler is needed only for the optional source verification step.

```sh
sample=tests/fixtures/chunks/ppc64-5.5-debug.luac
luavibes --html "$sample" -o program.html
luavibes --functions "$sample"
luavibes --patterns "$sample"
luavibes -d --raw -f main.0 "$sample"
```

Open `program.html` locally. The left panel selects a function. Select an instruction to see its file bytes, branch destinations, register and constant references, and matching source line. Use `J` and `K` for adjacent instructions, `/` to filter the current tab and the back button to revisit a location with its filter, page, reference and scroll position. On a phone, open **Functions** or **Inspect** above the title.

Use **Link to this location** in the inspector to bookmark a function, instruction and tab. For example, `program.html#function=main.0&pc=2&view=Bytecode` opens the second instruction of the first child. A link can include `line` to distinguish multiple generated lines at the same PC. A local link works for someone who has the corresponding HTML file.

The **Source** tab shows the complete reconstruction of the selected input, including nested bodies. Follow a PC to the owning function. When several lines map to the same instruction, the inspector offers a link to each occurrence. A closure's capture list shows the receiving child, upvalue slot and binding PC for each value.

The **Flow** tab links blocks to their first instruction. Orange edges marked ↺ return to a dominating block and retain their branch labels. An edge leading off the filtered page is still visible in the inspector. Each graph page contains at most 48 blocks. Use DOT for a complete unpaginated graph.

The **Constants** tab searches displayed values and their raw string hex data. Type `PC 37` to see the entries used at exactly that instruction. **Inspect** opens the matching use. **Show more** expands long lists of references. **Calls** distinguishes a known closure from a dynamic target. **Locals** separates recorded names from inferred value spans.

The **Patterns** tab links each compiler observation to its native instructions. It distinguishes encodings, ambiguous source forms and rules used by source recovery. Use `luavibes --pattern-catalog --html -o patterns.html` to compare the reference compilers without opening a chunk. The [pattern guide](patterns.md) explains the examples and matching criteria.

The viewer embeds the listing, constants, metadata and any recovered source. It loads no remote resources and sends no data to a service. Treat an HTML result as private when its input is private. The **Save Lua** button saves an untrusted text file. It does not run the source.

## Isolate a nested function

```sh
luavibes --functions --json "$sample"
luavibes -pn "$sample"
luavibes -d -ns -f 0 "$sample"
luavibes -f 0_0 "$sample" --source-map -o nested.lua
```

`main` and `0` select the root. `main.0.1` and `0_0_1` select the second child of the root's first child. Paths and offsets in filtered views keep their original numbering. For Luau, `-f '#2'` selects a native prototype ID. The selected function appears first. A shared child keeps its whole-file path, which can lie outside the selected path prefix. Optimized files can also retain detached functions such as `proto0`. Use `--no-children` or `-ns` for just the named prototype in a listing, graph, index, SSA or comparison. Recovered source includes the nested bodies it needs.

From Lua 3.1 onward a selected function with no captures becomes `return function(...) ... end`. Lua 2.4 through 3.0 require a named global declaration instead. Look for the `named-export` diagnostic to find the chosen name. If it reads values from an enclosing scope, the file instead returns a factory. Call that factory with the upvalues in wire order to obtain the selected function. For example, the demonstration's `main.0` needs one captured value named `text`. The factory supplies a new binding. Other closures from the original chunk do not automatically share that binding. If a capture is the function's environment, supply the intended environment explicitly.

For more than 180 slots, pass the upvalues in a single table with one-based indices. Each call copies the slot values into its own bindings, including nil slots. Nested closures share the bindings from their enclosing factory call. Reassigning a capture leaves the caller's table entries intact. Objects supplied as capture values retain their identity.

The map records `selected_function`, `capture_parameters` and `capture_table`. For an exported child, verification compares the child inside its wrapper. The decoded descriptors may differ from the enclosing program. A successful check does not supply the original upvalue contents.

## Inspect values and uses

```sh
luavibes --constants "$sample"
luavibes --strings "$sample"
luavibes --find 'print' "$sample"
luavibes --find-hex '00 7a ff' "$sample"
luavibes -f main --no-children --xref K5 "$sample"
luavibes --xrefs --json "$sample" -o references.json
luavibes --calls "$sample"
luavibes --callgraph "$sample" -o calls.dot
```

All indices in a reference are local to its function. `R3` is a register, `K5` a constant, `GC0` a LuaJIT object and `U0` an upvalue. `PC7` is an instruction destination. `--xref main.0` locates a child creation site. A capture record contains the child path and upvalue slot as well as the binding instruction PC. For Lua 5.0 and 5.1, those binding words look like normal moves but are consumed by `CLOSURE`.

Lua 5.4, 5.5 and LuaJIT include a `binding_kind` on capture references. LuaJIT exposes its immutable bit separately as `immutable`. A clear bit does not prove that an assignment actually occurred. Luau's `capture_mode` distinguishes a copy by value, a shared reference and a parent upvalue. Older Lua versions without a kind field omit it. In the child function, the explorer's **Locals** tab links each capture back to its binding in the parent when available. A selected child can still show its own encoded descriptors when the parent is outside the view.

In Lua 5.4 and 5.5, `TBC` and generic-for preparation can register a resource. A `CLOSE` or flagged `RETURN` may read its slot even when it appears nowhere in the explicit operands. The listing puts these slots in `close_reads` in closing order, the cross-references mark the corresponding reads with `may_close`, and SSA includes those uses. The analysis combines possible registrations along reachable normal paths. Values that turn out to be nil or false require no handler. A captured variable alone does not register a resource.

For LuaJIT `TNEW`, the listing shows the initial array and hash capacities in `allocation`. The 11-bit array code `0x7ff` represents 2,049 slots in the [reference VM](https://github.com/LuaJIT/LuaJIT/blob/d7b8df8edd962bd5acb800c86be5ad88d407bd37/src/vm_x86.dasc). `TDUP` reports the actual serialized `template`. Its `array_slots` includes index zero when present, `array_holes` counts nil slots above zero, and `slot_zero_set` distinguishes an explicit value there. `hash_entries` includes the `nil_hash_values` reservations. None of these counts predicts the result of `#t` for a sparse table. The original instruction word, pool references and template entries remain available alongside these fields.

The constant index includes unused entries. `uses` holds direct instruction PCs. `via` lists Luau templates that refer to the entry by constant index. A LuaJIT table can contain strings inside its array or key/value pairs. `--strings` expands those entries. `--find` uses UTF-8 and `--find-hex` searches arbitrary byte substrings, including embedded zeros. Debug names, comments and file paths are outside this search.

The call analysis identifies direct closure loads and register copies within a basic block. It discards the association at possible side effects. A call through a table, global, callback or unknown register remains dynamic. The graph represents reachable sites and groups unresolved calls by caller. The table includes unreachable sites and marks them. The analysis does not execute calls or resolve external modules.

In LuaJIT, `ITERN` reads the following loop word's displacement. Its specialized path jumps to the loop body (`next-key`) or skips that word when iteration ends (`exhausted`). A matching `ISNEXT` can replace the specialized step with a generic iterator call. Only that path resumes at the loop word (`generic`). Call sites and cross-references label the call with `condition: "generic"`. Both native words remain in the listing.

For a guarded step, `write_edges` lists the registers each path can write. The existing `write_edge` lists only registers exclusive to `next-key`. A shared register has one cross-reference with `condition: "next-key-or-generic"` and both entries in `successors`. Exhaustion leaves those registers untouched. Check the edge kind even when two edges lead to the same PC.

## Analyze control flow and lifetimes

```sh
luavibes --cfg "$sample" -o blocks.dot
luavibes --cfg --json "$sample" -o blocks.json
luavibes --locals "$sample"
luavibes --ssa-dump --json "$sample" -o values.json
```

If Graphviz is installed, `dot -Tsvg blocks.dot -o blocks.svg` renders a local copy. The JSON uses one-based native instruction numbers and zero-based absolute file offsets. Blocks include both endpoints. `idom` and `ipdom` denote immediate dominators and post-dominators. The synthetic exit has ID zero. A missing post-dominator can indicate a loop without a terminating path. A back edge targets a block that dominates its source.

`may_exit` means that a block can finish the current frame directly. In Lua 5.0 through 5.3, a tail call can replace the frame for a Lua callee or resume at the following instruction for a C callee. The graph retains the `c-return` edge and accounts for both outcomes when computing post-dominators. Inspection SSA follows the C return and tracks the resulting register definitions. Lua 5.0 also honors a fixed result count encoded in field C. The synthetic exit never appears as an instruction or reference.

Some PUC instructions assign a value only when one branch is taken. For example, Lua 5.1 `FORLOOP` assigns the next visible index only when iteration continues. In listings and SSA blocks, `write_edge` gives the condition, destination and affected registers. A conditional write reference includes `successor_pc`. The instruction PC remains the location of the assignment. Inspection SSA follows the old value on the other edge and merges versions when paths meet. This also distinguishes a `TESTSET` assignment from a direct jump to its companion instruction.

Lua 5.4 prepares the visible loop index before testing an empty integer range. A skipped floating-point loop preserves its previous slot. If the initial value or step leaves the numeric mode uncertain, `integer_on_skip` identifies the slot that can retain its old value. LuaJIT native listings also report the conditional copies on `ISTC` and `ISFC` and the control update on iterator success. Inspection SSA attaches the copy to the test so a separate jump to its companion cannot perform the assignment.

A conditional test that consumes or skips the following instruction has two possible edges. An arithmetic operation can enter its metamethod companion or skip it. LuaJIT's loop hotness hint does not imply a control transfer. Luau `AUX` words, capture descriptors and PUC data extensions stay attached to the owning instruction. The basic blocks used internally for SSA can group operations differently. A Lua 5.4 or 5.5 arithmetic fallback writes the same slot as the preceding arithmetic instruction. SSA counts the pair as one definition. Custom opcodes with unknown semantics are available in listings and assembly. Flow, call sites and SSA require known instruction semantics.

In Lua 5.0 through 5.3 a tail call to a C function can resume at the next instruction with open results. A native `TAILCALL` listing records `c_return_pc` for that path. The control-flow graph and cross-references label the edge `c-return`. Lua callees reuse the frame. Lua 5.4 and 5.5 handle both paths directly. The source analysis models a tail call as a terminal operation.

Register effects include possible in-place conversions and loop bookkeeping. For example, Luau `FORNPREP` may convert three registers. Specialized generic loops may write a scratch slot beyond the requested result count. Lua 5.5 `VARARGPREP` prepares the slot after the fixed parameters. A `GETVARG` lookup uses a key and the hidden arguments. The source model also retains the named parameter to recover the original indexing expression.

Concatenation can reduce a suffix in its input registers. Iterator calls can copy a function and two arguments into a temporary area even for a single loop variable. `scratch_writes` lists additional in-frame slots the VM can overwrite. They appear in `writes` and carry a `scratch` flag in cross-references. Slots beyond the concatenation operands used only for a possible metamethod call carry `condition: "metamethod"`. A specialized loop's `scratch_register` describes the extra value copied on the fast path. The result count and the source-level SSA assignments retain their original widths.

Recorded local ranges are one-based and end-exclusive in `--locals`. An empty range has no observable active slot in PUC-Lua debug metadata, so the JSON register is `null`. Luau retains every explicit register and alias in this view. Source recovery chooses one outer name when optimized aliases share a live slot. A value such as `R3.2` is the second definition of register 3 in static single assignment form. Its inclusive interval covers the observed definition and uses, including incoming values at control-flow merges. The `uses` list is ordered by native PC. Repeated entries at one PC preserve distinct data-flow uses. A value span is evidence about register use. It cannot restore a deleted source declaration. In normalized LuaJIT and Luau SSA, `native_pc` points back to the original dump. The legacy text SSA labels keep their zero-based block numbering.

### Reading LuaJIT iterator uses

Use `--xrefs` to find individual VM register reads and writes. Use `--ssa-dump --json` to follow values through the normalized loop. For LuaJIT, the JSON sets `block_positions` to `normalized`, and each `native_pc` points back to the corresponding instruction in the dump.

For example, `ISNEXT` checks the iterator inputs. An `ITERN` step can use the displacement of the following `ITERL` without running that instruction. The generic fallback runs the loop test at `ITERL`, which reads the first iterator result. The native listing and cross-references retain these separate accesses.

The normalized form represents the iterator step and the result test together as `TFORLOOP`. The `ISNEXT` and `ITERL` instructions become jumps. A result used only by the native loop test can therefore have an empty SSA `uses` list. Check the native cross-references before concluding that a slot is unused.

## Suggest readable names

```sh
luavibes --assemble tests/fixtures/bytecode/reused-length.lasm -o length.luac
luavibes --infer-names length.luac --source-map -o suggested.lua
luavibes --infer-names --html length.luac -o names.html
```

This stripped example uses a length several times. The suggestion `length` labels the local that holds the result of `#r0`. When a length expression folds directly into a loop limit, there is no visible local to label.

`--infer-names` is optional. It uses local evidence such as a module argument to `require`, a repeated field lookup, an assignment of a closure to a field or a getter call. It leaves existing debug scopes and parameters alone. Ambiguous positions, multiple competing names and merged bindings retain their generated labels. Suggestions never modify the original chunk or a symbol map. Each reported hint includes a register, a PC, a function path, the chosen label and a reason. They appear under `inferred_names` in the source map and verification receipt. The offline explorer shows them in **Locals**. These labels are guesses. LuaJIT can select a specialized iterator from a local name. To avoid introducing that optimization, inferred labels use `next_value` or `pairs_value` where appropriate. Original debug names stay intact.

For a known matching debug build, prefer a portable symbol file.

```sh
target=tests/fixtures/chunks/armv7-5.4-strip.luac
debug=tests/fixtures/chunks/ppc64-5.4-debug.luac
luavibes --export-symbols "$debug" "$target" -o names.json
luavibes --symbols names.json "$target" -o assisted.lua
```

The exporter requires a single complete donor, permits a leading shebang and checks that the new map can be applied. An existing output directory receives `<chunk-sha256>.json`. The [recovery guide](recovery.md) explains how to assess matching donors and the trust limits of a candidate name.

## Compare existing chunks

A filtered comparison covers the selected functions and their own serialized fields. In Lua 5.0, Lua 5.1 and Luau, the capture instructions live in the parent. Include that parent to compare which outer values the child captures.

```sh
luavibes --compare "$debug" "$target"
luavibes --compare "$debug" --json "$target" -o differences.json
luavibes --compare "$debug" - < "$target"
```

`--compare` or `--diff` uses existing files. `--verify` recompiles recovered text. A successful comparison command returns zero when a report was produced. Read `decoded_equal` in its JSON to decide whether the compared fields match. `same_input_bytes` compares the original chunk digests including the wire layout. The report separates signature, stack, capture, instruction and typed constant changes from debug metadata. For a changed vector it records the two lengths and first different position. Different programs can share a structural profile, and different file layouts can represent the same program.

## Python API

```python
from pathlib import Path
from luavibes import (
    calls,
    constants,
    control_flow,
    difference,
    disassemble,
    explorer,
    functions,
    graphviz,
    lifetimes,
    load,
    reconstruct,
    references,
)

c = load("tests/fixtures/chunks/ppc64-5.5-debug.luac")
child = functions(c)["functions"][1]["path"]
print(disassemble(c, function=child, children=False, raw=True))
print(references(c, target="K5"))
print(constants(c, search=b"\x00z\xff"))
print(calls(c))
print(lifetimes(c, ssa=True)["functions"][0]["blocks"][0])
print(difference(c, c)["decoded_equal"])
result = reconstruct(c, function=child, infer_names=True)
print(result.captures, result.inferred_names)
Path("example.dot").write_text(graphviz(control_flow(c)), encoding="utf8")
Path("example.html").write_text(explorer(c), encoding="utf8")
```

See [assembly](assembly.md) for a byte-identical round trip and [format coverage](versions.md) for explicit Luau selection and older virtual machines.
