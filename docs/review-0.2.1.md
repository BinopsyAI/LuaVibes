# LuaVibes 0.2.1 changes and checks

Use `luavibes --version` to identify the installed build. This patch covers the supported PUC-Lua 5.1 to 5.5 and LuaJIT 2.0 and 2.1 formats. The [example collection](edge-cases.md) contains small programs compiled for 70 configurations. The [validation guide](validation.md) gives the commands and prerequisites for repeating the checks.

## Observable differences

| Area | Example | Expected result |
|---|---|---|
| Table writes | Start with `{1, 3}` and then assign 4 to index 1 | The subsequent read returns 4. A constructor flush cannot overwrite the later assignment. |
| LuaJIT table templates | Compute a field with a function, then overwrite it with a constant | The call still runs. The constant wins. A separate assignment to `nil` keeps its bytecode key. |
| Expressions | Long arithmetic chains, repeated field accesses or chained calls | The output compiles without an extra level of nesting for every operation. Right operands retain their grouping. |
| Statement boundaries | A field assignment starts with an expression in parentheses | The expression starts a new statement, even after a call. |
| Closures and names | The program has a global `append_values` and changes `select` | A generated table helper has its own name and retains the original standard function. |
| Resource cleanup | A backward jump is taken only on the first iteration | The final body executes before the last close handler. A loop that runs zero times can still reach the next statement. |
| Register limits | A function has 200 parameters, or a child captures 60 or 255 bindings | Unused spill storage is omitted. Stable captures can share a table to leave room for helper references. |
| LNUM numbers | The compiler stores `2.0` as a floating-point constant | The recovered source preserves the decimal, including when integer and floating-point arithmetic produce different results. |
| LuaJIT global names | A name contains a byte that has no UTF-8 representation | An escaped table key retains the bytes and the current function's active environment. |
| Analysis | The bytecode uses the length operator on a string | JSON labels the operation `LEN`. Constant propagation uses the chunk's number layout. |

A generic loop with more expressions than the iterator protocol consumes is sensitive to compiler revision. The tests exercise Lua 5.1 through 5.3.3 and the changed behavior in 5.3.4 and later. Choose the matching compiler for comparisons. On Lua 5.2, compatible debug records allow the original iterator expressions and first local declaration to be reconstructed together. For stripped code in this unusual form, even changing garbage collection timing in the original runtime can alter the first observed value.

## Batch processing

Recursive processing keeps distinct output paths when a stem and a `.luac` file have the same name. It also checks whether a destination aliases any input, including through a hard link. Metadata reports cannot silently replace recognized binary inputs or truncated chunks. A failed write in a multi-chunk input leaves later chunks eligible for extraction and returns a nonzero exit status.

## Verification and distribution

- The tests compare the original and recompiled behavior of reviewed programs in both debug modes. They separately compare disassembly against the compiler's own listing. A string that happens to contain diagnostic text no longer triggers an operand failure.
- An exception without a message and a missing comparison both fail the stress and dialect checks. Target tests ignore host pytest options that could silently exclude cases.
- The matrix records the supported compiler pins, test inputs, source files and packaged runtime contents. The release process checks those records against the wheel, source archive and Linux runtime trees.
- A rebuild uses fresh target object files and a staged Python installation. The previous installation stays available until the new one passes its interpreter probe.

## Limits of the evidence

The tests exercise individual paths. Recompilation alone cannot establish equivalent behavior. Compiler optimizations can remove debug names permanently, and runtime diagnostics can refer to different lines or names in reconstructed code. Error text, stack inspection, iteration order over unordered keys and host-provided functions may remain observable differences. Source recovery assumes that any required standard helper functions are available at chunk entry. Review recovered text before using it.
