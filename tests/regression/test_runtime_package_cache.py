"""Exercise the synthetic package view only in the isolated interpreter."""

from __future__ import annotations

import os

import pytest
from check_runtime import evaluate, read_vectors
from runtime_compare import Fixtures, Invocation, Returns, compare, outcome, packet, prepare
from runtime_vm import run_guest

PROFILES = (
    "lua51",
    "lua52",
    "lua53",
    "lua54",
    "lua55",
    "lnum32",
    "lnum32-float",
    "luajit-v2.0",
    "luajit-fr1",
)


def test_package_cache_requires_explicit_substitutes() -> None:
    (row,) = read_vectors(b'[{"args":[],"module_cache":true}]')
    fixtures = row["fixtures"]
    data = packet("T", b"return 1", [], fixtures=fixtures, substitutes="missing")
    assert data.endswith(b"D9\nY2\n")
    with pytest.raises(ValueError, match="explicit substitute"):
        packet("T", b"return 1", [], fixtures=fixtures)
    with pytest.raises(ValueError, match="Booleans"):
        read_vectors(b'[{"args":[],"module_cache":1}]')


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize("profile", PROFILES)
    def test_package_cache_identity_and_data(profile: str) -> None:
        (row,) = read_vectors(
            b'[{"args":[{"n":0}],"module_cache":true,"modules":'
            b'{"kit":{"$ref":1},"empty":null,"off":false},'
            b'"recorders":{"package.seeall":{"$returns":[{"$ref":1}]}}}]'
        )
        body = b"""
    local fixture=...
    local cache=package.loaded
    assert(cache==package.loaded and next(cache)==nil)
    assert(package.path=='' and package.cpath=='')
    assert(cache.kit==nil and cache.os==nil)
    assert(require('kit')==fixture and cache.kit==fixture)
    assert(package.seeall(fixture)==fixture)
    assert(require('empty')==nil and cache.empty==nil)
    assert(require('off')==false and cache.off==false)
    assert(rawget(cache,'kit')==fixture and rawget(package,'loaded')==cache)
    local found=false
    for key,value in pairs(cache) do
      if key=='kit' then found=value==fixture end
    end
    assert(found)

    local proxy=require('virtual')
    assert(proxy==cache.virtual and proxy==require('virtual'))
    cache.virtual=nil
    local fresh=require('virtual')
    assert(fresh~=proxy and fresh==cache.virtual)
    cache.kit=false
    assert(require('kit')==fixture)
    assert(rawset(cache,'kit',proxy)==cache and require('kit')==proxy)
    cache.kit=nil
    assert(require('kit')==fixture)
    package.path='first'
    package.cpath='second'
    assert(package.path=='first' and package.cpath=='second')
    return cache, fixture
    """

        def payload(source: bytes) -> bytes:
            return packet(
                "T",
                source,
                row["args"],
                fixtures=row["fixtures"],
                libraries=True,
                substitutes="missing",
            )

        same, repeat, path, cpath = run_guest(
            profile,
            [
                payload(body),
                payload(body),
                payload(body.replace(b"'first'", b"'other'")),
                payload(body.replace(b"'second'", b"'other'")),
            ],
        )
        assert list(map(outcome, (same, repeat, path, cpath))) == ["ok"] * 4
        assert compare(same, repeat) == "behavior-match"
        assert compare(same, path) == "behavior-mismatch"
        assert compare(same, cpath) == "behavior-mismatch"

    def test_package_cache_tracks_mutations_and_retains_live_limits() -> None:
        enabled = Fixtures(modules=(("fixture", {"nested": {"name": "start"}}),), module_cache=True)
        body = b"""
    local cache=package.loaded
    local proxy=require('virtual')
    local fixture=require('fixture')
    return function()
      proxy.x='proxy-edit'
      fixture.nested.name='fixture-edit'
      cache.custom={nested={}}
      cache.custom.nested.name='cache-edit'
    end
    """

        def payload(source: bytes, *invocations: Invocation) -> bytes:
            return packet(
                "T",
                source,
                [],
                fixtures=enabled,
                libraries=True,
                substitutes="missing",
                invoke=invocations,
            )

        full_cache = b"""
    local cache=package.loaded
    local function fill(first,last)
      for i=first,last do cache[tostring(i)]=false end
    end
    fill(1,128)
    """
        fill = full_cache + b"return fill"
        reclaimed = (
            full_cache
            + b"""
    return function()
      fill(129,254)
      cache['1']=nil
      cache.last=true
      return cache['1']==nil and cache.last
    end
    """
        )
        follow = Invocation(())
        same, proxy, fixture, manual, capacity, replaced, too_many, events = run_guest(
            "lua54",
            [
                payload(body, follow),
                payload(body.replace(b"proxy-edit", b"other"), follow),
                payload(body.replace(b"fixture-edit", b"other"), follow),
                payload(body.replace(b"cache-edit", b"other"), follow),
                payload(fill, Invocation((129, 256))),
                payload(reclaimed, follow),
                payload(fill, Invocation((129, 257))),
                payload(b"for i=1,257 do require('virtual') end"),
            ],
        )
        assert list(
            map(outcome, (same, proxy, fixture, manual, capacity, replaced, too_many, events))
        ) == (["ok"] * 6 + ["unsupported", "event-limit"])
        for changed in (proxy, fixture, manual):
            assert compare(same, changed) == "behavior-mismatch"

    def test_package_cache_does_not_expose_real_package_operations() -> None:
        enabled = Fixtures(module_cache=True)
        recorder = Fixtures(recorders=(("package.seeall", Returns((True,))),))

        def payload(source: bytes, fixtures: Fixtures | None = enabled) -> bytes:
            return packet("T", source, [], fixtures=fixtures, libraries=True, substitutes="missing")

        disallowed = [
            b"return package.searchers",
            b"return package.loaders",
            b"return package.loadlib",
            b"return package.preload",
            b"return package.seeall",
            b"package.preload={}",
            b"package.loaded={}",
            b"package.path={}",
            b"package.loaded[1]=true",
            b"rawset(package.loaded,'io',true)",
            b"table.insert(package.loaded,true)",
            b"table.insert(package,true)",
            b"return require({})",
        ]
        suppressed = (
            "debug io os jit ffi package coroutine load loadstring dofile loadfile collectgarbage "
            "getmetatable setmetatable getfenv setfenv _G"
        ).split()
        disallowed.extend(f"return require('{name}')".encode() for name in suppressed)
        replies = run_guest(
            "lua51",
            [payload(source) for source in disallowed]
            + [
                payload(b"return package.loaded", None),
                payload(b"return package.loaded", recorder),
                payload(b"return package.seeall()", recorder),
                payload(b"assert(require('virtual')==require('virtual'))", None),
            ],
        )
        assert list(map(outcome, replies)) == ["blocked"] * (len(disallowed) + 2) + ["ok", "ok"]

    def test_package_write_events_keep_transient_values_and_recorded_callbacks() -> None:
        fixtures = Fixtures(recorders=(("package.seeall", Returns(())),), module_cache=True)
        body = b"""
    local cache=package.loaded
    cache.temp='cache-data'
    cache.temp=nil
    package.path='path-data'
    package.path=''
    local prior=package.seeall
    package.seeall=function(x) return x+2 end
    package.seeall=prior
    rawset(cache,'callback',function(x) return x*4 end)
    rawset(cache,'callback',nil)
    return true
    """
        (row,) = read_vectors(
            b'[{"args":[],"invoke":[{"event":5,"argument":2,"args":[3]},'
            b'{"event":7,"argument":2,"args":[5]}]}]'
        )

        def payload(source: bytes) -> bytes:
            return packet(
                "T",
                source,
                [],
                fixtures=fixtures,
                libraries=True,
                substitutes="missing",
                invoke=row["invoke"],
            )

        baseline, *variants = run_guest(
            "lua54",
            [payload(body)]
            + [
                payload(body.replace(before, after))
                for before, after in (
                    (b"cache-data", b"other"),
                    (b"path-data", b"other"),
                    (b"x+2", b"x+3"),
                    (b"x*4", b"x*5"),
                )
            ],
        )
        assert list(map(outcome, [baseline, *variants])) == ["ok"] * 5
        assert all(compare(baseline, changed) == "behavior-mismatch" for changed in variants)

    def test_compiled_module_and_reconstruction_use_the_same_package_cache() -> None:
        source = b"""
    local cache=package.loaded
    local initial=require('kit')
    cache.kit={value=initial.value+2}
    package.path='synthetic'
    return require('kit').value
    """
        (compiled,) = run_guest("lua54", [packet("C", source, [])])
        assert compiled.status == 0 and compiled.output.startswith(b"\x1bLua")
        pair = prepare(compiled.output, "main", module=True)
        vectors = read_vectors(b'[{"args":[],"module_cache":true,"modules":{"kit":{"value":5}}}]')
        report = evaluate(pair, vectors, samples=2, substitutes="missing")
        assert report["grade"] == "behavior-match"
        assert report["vectors"][0]["fixtures"] == {
            "globals": 0,
            "modules": 1,
            "module_cache": True,
        }

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "lnum32", "luajit-fr1"])
    def test_package_and_prototypes_do_not_share_driver_tables(profile: str) -> None:
        (row,) = read_vectors(
            b'[{"args":[],"module_cache":true,"table_prototypes":true,'
            b'"modules":{"example":{"key":7}},"recorders":{"os.time":{"$returns":[4]}},'
            b'"mock_results":[[1]],"allow_global_writes":true}]'
        )

        def make(body: str) -> bytes:
            data = packet(
                "T",
                body.encode(),
                [],
                substitutes="object",
                libraries=True,
                fixtures=row["fixtures"],
                mock_results=row["mock_results"],
                allow_global_writes=True,
            )
            assert b"\nY3\nP1\n" in data
            return data

        body = """
        local parent=require('example')
        assert(parent==package.loaded.example)
        local obj=setmetatable({value=os.time()}, {__index=parent})
        active=obj
        assert(active.key==7 and active.value==4)
        package.loaded.example=nil
        assert(active.key==7)
        rawset(package.loaded,'example',{key=9})
        getmetatable(active).__index=require('example')
        assert(active.key==9 and active.value==4)
        return active
        """
        protected = [
            "return setmetatable(package.loaded, {})",
            "return getmetatable(package)",
            "return getmetatable(math)",
            "return setmetatable({}, {__index=package.loaded})",
        ]
        answers = run_guest(profile, [make(body), make(body), *[make(s) for s in protected]])
        assert compare(answers[0], answers[1]) == "behavior-match"
        assert all(outcome(r) == "blocked" for r in answers[2:])
