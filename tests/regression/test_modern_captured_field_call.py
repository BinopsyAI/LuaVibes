"""Recompile captured field stores around method and callback register windows."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=["5.4", "5.5"])
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    return Compiler("target", RELEASES[request.param][0], mode)


def recover(compiler: Compiler, program: str) -> str:
    original = compiler.compile(program)
    result = reconstruct(original, strict=True)
    rebuilt = compiler.compile(result.source)
    report = compare_chunks(original, rebuilt)
    assert report.status == "exact", (result.source, report.details)
    return result.source


@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("rebind", [False, True], ids=["stable", "rebound"])
def test_captured_call_result_before_method(compiler: Compiler, rebind: bool) -> None:
    program = """
        local api, target, helper, create = ...
        return function()
            local resource <close> = api.open()
            resource:setup("first", "second", function() return helper end)
            if target.entry then return end
            target.entry = create.make(function(item) return item end)
            target.entry:start(7)
        end
    """
    if rebind:
        program = program.replace("return item end", "target = item; return item end")
    recovered = recover(compiler, program)
    assert ".entry = " in recovered and ".make(function(" in recovered
    driver = """
        local function make(...) %s end
        local events = {}
        local function log(event) events[#events + 1] = event end
        local helper, stored, stored_receiver = {}, nil, nil
        local should_rebind = %s
        local target, replacement = {}, {}
        local receiver = {
            __index = function(self, key)
                assert(key == "entry")
                log("read")
                return self == stored_receiver and stored or nil
            end,
            __newindex = function(self, key, value)
                assert(key == "entry" and type(value) == "table")
                assert(self == (should_rebind and replacement or target))
                stored_receiver, stored = self, value
                log("write")
            end
        }
        setmetatable(target, receiver)
        setmetatable(replacement, receiver)
        local api = {open = function()
            log("open")
            return setmetatable({setup = function(_, a, b, callback)
                assert(a == "first" and b == "second" and callback() == helper)
                log("setup")
            end}, {__close = function(_, err)
                assert(err == nil)
                log("close")
            end})
        end}
        local create = {make = function(callback)
            log("make")
            if should_rebind then assert(callback(replacement) == replacement) end
            return {start = function(self, n)
                assert(self == stored and n == 7)
                if not should_rebind then assert(callback(n) == n) end
                log("start")
            end}, "extra result"
        end}
        local run = make(api, target, helper, create)
        run()
        run()
        assert(table.concat(events, ",") ==
            "open,setup,read,make,write,read,start,close,open,setup,read,close")
    """
    vm = runtime(compiler)
    for text in (program, recovered):
        assert execute(vm, (driver % (text, str(rebind).lower())).encode()) == (b"", b"")


@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_conditional_field_before_captured_callback(compiler: Compiler) -> None:
    program = """
        local api, sink = ...
        return function(item)
            item.id = item.id or api.make()
            sink.call({value = item.id}, {callback = function() return item end})
        end
    """
    recovered = recover(compiler, program)
    driver = """
        local function make(...) %s end
        local events, id = {}, nil
        local function log(event) events[#events + 1] = event end
        local item = setmetatable({}, {
            __index = function(_, key) assert(key == "id"); log("read"); return id end,
            __newindex = function(_, key, value)
                assert(key == "id")
                log("write")
                id = value
            end
        })
        local api = {make = function() log("make"); return 17, 18 end}
        local sink = setmetatable({}, {__index = function(_, key)
            assert(key == "call")
            log("lookup")
            return function(result, handler)
                assert(result.value == id and handler.callback() == item)
                log("call")
            end
        end})
        local run = make(api, sink)
        run(item)
        run(item)
        assert(id == 17 and table.concat(events, ",") ==
            "read,make,write,lookup,read,call,read,write,lookup,read,call")
    """
    vm = runtime(compiler)
    for text in (program, recovered):
        assert execute(vm, (driver % text).encode()) == (b"", b"")


@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize(
    "body",
    [
        'do local saved = create.make("new key"); target.entry = saved end; target.entry:start(7)',
        "do local saved = create(); target.entry = saved end; target.entry:start(7)",
        "local saved = create.make(); target.entry = saved; target.entry:start(7); return saved",
    ],
    ids=["constant-order", "capture-order", "live-local"],
)
def test_method_does_not_force_unproven_field_fold(compiler: Compiler, body: str) -> None:
    recover(compiler, f"local target, create = ...; return function() {body} end")


@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_conditional_field_before_resource_initializer(compiler: Compiler) -> None:
    program = """
        local api, sink, finish, marker = ...
        return function(item)
            item.id = item.id or api.make()
            local resource <close> = sink.call({value = item.id}, {
                callback = function(value) return item, value end
            })
            local first, second = resource.value:next()
            resource.item = first
            if not first then return nil, second end
            return finish(item, marker)
        end
    """
    recovered = recover(compiler, program)
    driver = """
        local function make(...) %s end
        local events, item, marker, ready = {}, {}, {}, false
        local function log(event) events[#events + 1] = event end
        local api = {make = function() log("make"); return 17, 18 end}
        local sink = {call = function(data, options)
            log("open")
            local callback_item, argument = options.callback(marker)
            assert(callback_item == item and argument == marker and data.value == item.id)
            return setmetatable({value = {
                next = function(self)
                    assert(self.next)
                    log("next")
                    return ready and data.value or nil, "fallback"
                end
            }}, {
                __close = function(self, err)
                    assert(err == nil and self.item == (ready and 17 or nil))
                    log("close")
                end
            })
        end}
        local function finish(input, arg)
            assert(input == item and arg == marker)
            log("finish")
            return input.id, marker
        end
        local action = make(api, sink, finish, marker)
        local first, second = action(item)
        assert(first == nil and second == "fallback")
        ready = true
        first, second = action(item)
        assert(first == 17 and second == marker)
        assert(table.concat(events, ",") == "make,open,next,close,open,next,finish,close")
    """
    vm = runtime(compiler)
    for text in (program, recovered):
        assert execute(vm, (driver % text).encode()) == (b"", b"")


@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_resource_initializer_above_live_conditional_result(compiler: Compiler) -> None:
    recover(
        compiler,
        """
        local api, sink = ...
        return function(item)
            local saved = item.id or api.make()
            item.id = saved
            local resource <close> = sink.call({value = item.id}, {
                callback = function(value) return item, value end
            })
            return resource, saved
        end
        """,
    )
