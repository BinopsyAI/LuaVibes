"""Synthetic Lua 5.1 field stores with a joined method receiver."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

SAMPLE = """local a,b=...
config.title=(lib.obj:get('k',a,'v') or b.default or ''):lower()
config.enabled=true
config.run=function() return a,b end
"""


@pytest.fixture(params=[("lnum", "lnum32"), ("lnum", "lnum64"), ("puc", "5.1.5")])
def compiler(request):
    family, release = request.param
    compiler = Compiler(family, release, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"optional compiler unavailable for {compiler.name}")
    return compiler


def exact(compiler, source):
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    report = compare_chunks(original, compiler.compile(rebuilt.source))
    assert report.status == "exact", (rebuilt.source, report.details)
    return rebuilt.source


@pytest.mark.parametrize(
    "source",
    [
        SAMPLE,
        SAMPLE.replace(":lower()", ":sub(argument(), 4)"),
        SAMPLE.replace(":lower()", ":sub(argument())"),
        SAMPLE.replace("lib.obj:get('k',a,'v') or", "a and"),
    ],
)
def test_recover_joined_method_field(compiler, source):
    rebuilt = exact(compiler, source)
    assert "config.title = ((" in rebuilt


@pytest.mark.parametrize(
    "source, expected",
    [
        (
            SAMPLE.replace("config.title", "local saved=config\nsaved.title").replace(
                "return a,b", "return saved,a,b"
            ),
            ("local r2 = config", "r2.title = (("),
        ),
        (
            SAMPLE.replace(
                "config.title=(lib.obj:get('k',a,'v') or b.default or ''):lower()",
                "local value=lib.obj:get('k',a,'v') or b.default or ''\nconfig.title=value:lower()",
            ),
            ('local r2 = lib.obj:get("k", r0, "v") or', "config.title = r2:lower()"),
        ),
        (
            """local recv=query() or ''
config.title=recv:lower()
config.run=function() return recv end
""",
            ('local r0 = query() or ""', "config.title = r0:lower()"),
        ),
        (
            """local dest=config
local value=(query() or ''):lower()
dest.title=value
observe()
""",
            ("local r1 = ((query() or", "r0.title = r1"),
        ),
        (
            """local dest=config
local function replace() dest=other; return false end
local addr=dest
addr.title=(replace() or 'F'):lower()
config.run=function() return dest end
""",
            ("local r2 = r0", "r2.title = (("),
        ),
    ],
)
def test_preserve_explicit_and_captured_slots(compiler, source, expected):
    rebuilt = exact(compiler, source)
    assert all(text in rebuilt for text in expected)


LIVE_SOURCE = SAMPLE.replace("or ''):lower()", "or 'Backup'):sub(argument())")
HARNESS = """
for mode = 1, 3 do
    local old = setmetatable({}, {
        __newindex = function(t, key, value)
            print("write", key, value)
            rawset(t, key, value)
        end
    })
    local middle, final = {}, {}
    local function target(label)
        return setmetatable({}, {
            __index = function(_, key)
                print("method", label, key)
                return function(_, ...)
                    print("args", select("#", ...), ...)
                    return label
                end
            end
        })
    end
    local b = setmetatable({}, {
        __index = function(_, key)
            print("fallback", key)
            return mode == 2 and target("second") or false
        end
    })
    lib = {obj = {get = function(_, key, a, value)
        print("get", key, a, value)
        config = middle
        return mode == 1 and target("first") or nil
    end}}
    argument = function()
        print("argument")
        config = final
        return 2, nil
    end
    config = nil
    setmetatable(_G, {
        __index = function(_, key)
            assert(key == "config")
            print("address")
            return old
        end
    })
    run(20, b)
    setmetatable(_G, nil)
    local a, captured = final.run()
    assert(a == 20 and captured == b)
    assert(final.enabled and final.title == nil and middle.title == nil)
    assert(old.title == ({"first", "second", "ackup"})[mode])
end
"""


def test_global_address_lookup_precedes_rhs_and_open_arguments(compiler):
    rebuilt = exact(compiler, LIVE_SOURCE)
    expected = (
        b"address\nget\tk\t20\tv\nmethod\tfirst\tsub\nargument\nargs\t2\t2\tnil\n"
        b"write\ttitle\tfirst\naddress\nget\tk\t20\tv\nfallback\tdefault\n"
        b"method\tsecond\tsub\nargument\nargs\t2\t2\tnil\nwrite\ttitle\tsecond\n"
        b"address\nget\tk\t20\tv\nfallback\tdefault\nargument\nwrite\ttitle\tackup\n"
    )
    for source in LIVE_SOURCE, rebuilt:
        program = "local function run(...)\n" + source + "\nend\n" + HARNESS
        assert execute(runtime(compiler), program.encode()) == (expected, b"")


@pytest.mark.parametrize(
    "snapshot, receiver, destination, untouched",
    [
        ("local addr=dest", "addr", "config", "other"),
        ("", "dest", "other", "config"),
    ],
)
def test_access_to_address_changed_during_fallback(
    compiler, snapshot, receiver, destination, untouched
):
    source = f"""local dest=config
local function replace() dest=other; return false end
{snapshot}
{receiver}.title=(replace() or 'F'):lower()
config.run=function() return dest end
"""
    rebuilt = exact(compiler, source)
    harness = f"""
run()
assert({destination}.title == "f" and {untouched}.title == nil)
assert(config.run() == other)
"""
    for text in source, rebuilt:
        program = "config, other = {}, {}\nlocal function run()\n" + text + "\nend\n" + harness
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
