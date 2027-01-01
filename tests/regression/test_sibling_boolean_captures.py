import re
from functools import lru_cache

import pytest
from check_patterns import grade
from pattern_compilers import Compiler
from runtime_engines import engine_path
from validate import execute

from luavibes import reconstruct
from luavibes.decompiler import bindings

SUBJECT = """
local saved = {}
for i, item in ipairs(rows) do
  if item then
    local flag = false
    if mode == 1 then
      flag = true
      push(function() return flag, item end)
    elseif mode == 2 then
      push(function() return flag, item end)
    end
    saved[i] = flag
  end
end
return saved
"""

PROLOGUE = """
local ipairs_builtin = ipairs
local closures = {}
rows = {"a", "b", false, "d", "e", "f", "g"}
local modes = {1, 2, 1, 3, 2, 1, 2}
function ipairs(values)
  local step, state, index = ipairs_builtin(values)
  return function(t, previous)
    local next_index, value = step(t, previous)
    mode = modes[next_index]
    return next_index, value
  end, state, index
end
function push(closure)
  closures[#closures + 1] = closure
  print("push", closure())
end
"""

EPILOGUE = """
for index = 1, #rows do
  print("saved", index, saved[index])
end
for _, closure in ipairs_builtin(closures) do
  print("closed", closure("updated"))
end
for _, closure in ipairs_builtin(closures) do
  print("updated", closure())
end
"""

POSITIVE_CASES = {
    "guarded_loop": SUBJECT,
    "opposite_polarity": SUBJECT.replace("false", "true", 1).replace(
        "flag = true\n      push", "flag = false\n      push", 1
    ),
    "later_mutation": SUBJECT.replace("    saved[i]", "    flag = item\n    saved[i]"),
    "mutation_by_closed_closure": SUBJECT.replace(
        "function() return flag, item end",
        "function(next_flag) local previous = flag; "
        "if next_flag ~= nil then flag = next_flag end; return previous, item end",
    ),
    "nested_loop": SUBJECT.replace(
        "    local flag = false", "    for j = 1, 2 do\n    local flag = false"
    ).replace("    saved[i] = flag", "    saved[i] = flag\n    end"),
    "multiple_captures_per_arm": SUBJECT.replace(
        "      push(function() return flag, item end)",
        "      push(function() return flag, item end)\n"
        "      push(function() return flag, item end)",
    ),
}

NEGATIVE_CASES = {
    "local_on_each_arm": SUBJECT.replace("    local flag = false\n", "")
    .replace("      flag = true", "      local flag = true")
    .replace("    elseif mode == 2 then", "    elseif mode == 2 then\n      local flag = false")
    .replace("    saved[i] = flag", "    saved[i] = item"),
    "later_closure_observes_merge": SUBJECT.replace(
        "    saved[i]", "    push(function() return flag, item end)\n    saved[i]"
    ),
    "loop_carried_flag": SUBJECT.replace(
        "local saved = {}", "local saved = {}\nlocal flag = false"
    ).replace("    local flag = false\n", ""),
    "nested_initialization": SUBJECT.replace(
        "    if mode == 1 then\n      flag = true",
        "    if mode == 1 then\n      if item == 'a' then flag = true end",
    ),
    "intervening_block": SUBJECT.replace(
        "    if mode == 1 then",
        "    if mode == 3 then saved[i] = item end\n    if mode == 1 then",
    ),
    "sibling_is_later_scope": SUBJECT.replace(
        "    elseif mode == 2 then\n      push(function() return flag, item end)\n    end",
        "    end\n    if mode == 2 then\n      push(function() return flag, item end)\n    end",
    ),
}

CLOSED_CASES = {
    "separate_closed_lifetime": SUBJECT.replace(
        "    local flag = false",
        "    do\n      local previous = false\n"
        "      push(function() return previous, item end)\n    end\n"
        "    local flag = false",
    ),
    "slot_reused_after_close": SUBJECT.replace(
        "    local flag = false", "    do\n    local flag = false"
    ).replace(
        "    saved[i] = flag",
        "    saved[i] = flag\n    end\n"
        "    do\n      local later = item\n"
        "      push(function() return later, item end)\n    end",
    ),
}


@lru_cache
def compiler(profile, mode):
    if profile == "lua51":
        result = Compiler("puc", "5.1.5", mode)
    else:
        result = Compiler("lnum", profile, mode)
    result.provenance()
    return result


@lru_cache
def interpreter(profile):
    return str(engine_path(profile))


def run(profile, source):
    program = PROLOGUE + "\nlocal saved = (function()\n" + source + "\nend)()\n" + EPILOGUE
    return execute([interpreter(profile), "-"], program.encode())[0]


@pytest.mark.parametrize("profile", ["lua51", "lnum32-float"])
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize(
    "case, source",
    list(POSITIVE_CASES.items()) + list(NEGATIVE_CASES.items()) + list(CLOSED_CASES.items()),
    ids=list(POSITIVE_CASES) + list(NEGATIVE_CASES) + list(CLOSED_CASES),
)
def test_boolean_capture(profile, mode, case, source, monkeypatch):
    recognized = []
    infer_initializer = bindings._boolean_capture_initializer

    def record_initializer(*args):
        initial = infer_initializer(*args)
        if initial is not None:
            recognized.append(initial)
        return initial

    monkeypatch.setattr(bindings, "_boolean_capture_initializer", record_initializer)
    writer = compiler(profile, mode)
    chunk = writer.compile(source)
    result = reconstruct(chunk)
    recovered = result.source
    assert run(profile, recovered) == run(profile, source), recovered
    fresh_boolean = re.search(r"^ {4,}local captured_\d+ = (?:false|true)$", recovered, re.M)
    if case in CLOSED_CASES:
        # A physical CLOSE separates these two captures even though
        # both local bindings occupy the same register.
        assert result.generated_functions == 0, recovered
        assert grade(writer, chunk, result) == "exact", recovered
        if mode == "strip":
            names = re.findall(r"^ {4,}local (captured_\d+(?:_\d+)?) =", recovered, re.M)
            assert recognized and fresh_boolean, recovered
            assert len(names) == len(set(names)) == 2, recovered
        else:
            assert not recognized, recovered
    elif mode == "strip" and case in POSITIVE_CASES:
        assert fresh_boolean and recognized, recovered
    else:
        assert not recognized, recovered
