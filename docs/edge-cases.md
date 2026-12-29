# Reproducing the edge cases

The optional diagnostic ZIP contains 40 small, reviewed or generated programs. It records **3,424 comparisons** from 70 producers. One producer is a particular compiler, target or explicitly transformed header. Several producers can emit identical bytes. Read the index to count distinct input SHA-256 digests in a particular archive. It can be inspected with the Python wheel alone.

When rebuilding this collection, compare the case names, compiler configurations and verification results. LuaJIT 2.1 can serialize hash fields in different orders across compiler runs. This can change the number of distinct binary hashes while leaving the case count and the observed output unchanged. The `sha256` column in `index.tsv` identifies the exact byte sequence in each directory.

## Start with the capture test

Extract `luavibes-0.6.4-edge-cases.zip`, change into `edge-cases` and run these commands.

```sh
sha256sum -c SHA256SUMS
case_dir=cases/linux-x86_64-5.1.5/high_capture-debug
luavibes --disasm "$case_dir/input.luac"
luavibes --ssa-dump "$case_dir/input.luac"
luavibes --dec "$case_dir/input.luac" -o check.lua
diff -u "$case_dir/recovered.lua" check.lua
```

The first two instructions in the outer function create closures in registers 162 and 163. The second closure captures register 162. Even when the emitter stores the first value in a spill table, the binding must survive. The output includes the word `retained` followed by two nils. Eliminating that apparently single-use assignment can leave syntactically valid code that calls a missing function.

## Inspecting compiler differences

The sample `legacy_excess` supplies a fourth expression to a generic `for`. In the original 5.3.3 listing the initializer moves the value from R5 to R7. In 5.3.4 it goes to R6. The first iteration prints `1` and `true` on the older compiler, and `1` and `1` on the newer one. Run the following commands from the extracted example collection to see the two listings.

```sh
for version in 5.3.3 5.3.4; do
  d=cases/linux-x86_64-$version/legacy_excess-debug
  luavibes -d "$d/input.luac"
  cat "$d/stdout.bin"
done
```

## What to look for

Each case has `-debug` and `-strip` variants. The numbers below refer to the debug listings from the indicated producer. Check `index.tsv` for the exact paths.

| Case | Producer | Check |
|---|---|---|
| `ordered_stores` | `linux-x86_64-5.1.5` | A later write to index 1 must survive the constructor's list flush. The first line prints 4 and 3. |
| `open_flush` | `linux-x86_64-5.4.9` | The global `append_values` remains callable after a table helper is introduced and `select` is reassigned. |
| `frame_limits` | `linux-x86_64-5.5.1` | A 200-parameter function leaves no space for an unused local. An arithmetic chain tests parser depth. |
| `close_exits_54` | `linux-x86_64-5.4.9` | A zero-iteration loop reaches its next statement. On the final pass the body runs before the close handler. |
| `for_restart_52` | `linux-x86_64-5.2.4` | A backwards jump restarts the entire numeric or generic loop. |
| `decimal_power` | `lnum64` | Floating-point 2.0 must keep its decimal point. A single-unit increment at 2 to the power 60 leaves the float unchanged. |
| `byte_global` | `luajit-v2.0` | The non-UTF-8 name is resolved in the function's own environment. The inner environment holds 42, the outer environment still holds 1, and the user-defined global keeps 31. |
| `threaded_break` | `linux-x86_64-5.1.5` | In the nested function, PCs 15 and 21 target PC 3. Both exits must leave the inner loop. The outputs are the pairs (0, 0), (33, 4) and (168, 8). |
| `nested_exits` | `linux-x86_64-5.1.5` | Several nested branches reach the same outer test. Lua 5.1 has no goto. A guard must reset before the next iteration. |
| `after_return` | `linux-x86_64-5.1.5` | An unconditional return precedes another closure. The source retains it for inspection while the program still prints only 5. |
| `adjacent_label` | `linux-x86_64-5.2.4` | Eliminating dead instructions can put a jump beside its own label. Check the sequence of calls on all branches, including false values. The generator seed is 596 in the loop grammar. |
| `wide_results` | `linux-x86_64-5.5.1` | A call produces 185 results and must execute once. The printed sequence is 1, 0, nil, nil, 184. |
| `wide_varargs` | `linux-x86_64-5.4.9` | The argument count and positional nil holes must survive splitting a long assignment. |
| `precedence` | `linux-x86_64-5.4.9` | Compare `(-3)^n` with `-3^n` for even and odd exponents. |
| `early_return` | `luajit-fr1` | The early exits use `UCLO` branches to appended return instructions. The first call prints its argument count of five followed by all five arguments, including the trailing nil. |
| `templates` | `jit-mips64` | The dump has big-endian instruction words, constant table fields and a variable-length list tail. |
| `nil_fields` | `luajit-v2.0` | Distinguish a template's nil hash field from unused array storage and preserve explicit nil stores. |
| `shebang` | `lnum32` | The chunk starts at a nonzero offset. The signature follows a line naming the interpreter. |
| `bitwise` | `luajit-v2.1` | The newer bitwise extension distinguishes arithmetic and logical right shift. |
| `vararg_55` | `linux-x86_64-5.5.1` | Indexing a named vararg table and modifying one of its elements can change a later vararg expansion. |

The compiler-specific bytecode is for static analysis. To reproduce a behavioral check, use the matching trusted compiler and VM, or run [the validation tools](validation.md) in the source tree. A successful syntax check alone cannot establish equivalent behavior.
