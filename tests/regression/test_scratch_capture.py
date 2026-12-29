"""Scope recovery where a captured local reuses an assignment temporary."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.mark.parametrize(
    "family, version",
    [("compact", "5.4"), ("target", "5.4"), ("target", "5.5")],
)
@pytest.mark.parametrize(
    "body",
    [
        "holder.value = provider(make(function() return 1 end))\n"
        "local function counter() return 1 end\n"
        "return function() return counter end",
        "holder.value = build()\n"
        "local count = 0\n"
        "return function() count = count + 1; return count end, "
        "function() return count end",
        "local saved = holder\n"
        "saved.value = build()\n"
        "local function counter() return saved end\n"
        "return function() return counter end",
        "local old\n"
        "do\n"
        "  local value = 1\n"
        "  old = function() value = value + 1; return value end\n"
        "end\n"
        "local value = 10\n"
        "local new = function() value = value + 1; return value end\n"
        "return old, new",
    ],
    ids=["closure", "shared-mutable", "live-capture", "closed-capture"],
)
def test_captured_local_reuses_scratch_slot(family: str, version: str, body: str) -> None:
    compiler = Compiler(family, RELEASES[version][0], "debug")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    original = compiler.compile(body)
    recovered = reconstruct(original, strict=True)
    assert recovered.source_map
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"


@pytest.mark.parametrize("version", ["5.4", "5.5"])
def test_sibling_closures_keep_private_and_shared_slots(version: str) -> None:
    compiler = Compiler("target", RELEASES[version][0], "debug")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    source = """
local a
do
    local count = 100
    a = function() count = count + 2; return count end
end
holder.value = build()
local count = 0
return a, function() count=count+1; return count end, function() return count end
"""
    recovered = reconstruct(compiler.compile(source), strict=True)
    # Only authored controls run here. A previous closed value remains
    # separate while the two later closures share the new local.
    harness = """
holder = {}
function build() return 71 end
local before,inc,read=(function()
%s
end)()
assert(holder.value==71)
assert(read()==0 and before()==102 and inc()==1 and read()==1)
assert(before()==104 and inc()==2 and read()==2)
"""
    for program in (source, recovered.source):
        assert execute(runtime(compiler), (harness % program).encode()) == (b"", b"")
