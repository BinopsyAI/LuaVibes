"""Recover the private fields of an empty LuaJIT 2.0 template."""

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, load, reconstruct
from luavibes.jit.reader import Table

HISTORICAL = "luajit-2.0-2024-01-fr1"
FIELDS = "id=convert(v.id) or k, value=v.data, flag=v.flag"


def writer(profile):
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("optional LuaJIT compiler")
    result = Compiler("luajit", profile, "strip")
    result.provenance()
    return result


def program(body):
    return f"""
local input = ...
local output = {{}}
for k,v in pairs(input) do
  if v.id ~= 'drop' then
    {body}
  end
end
return output
"""


def check_behavior(compiler, raw, recovered, assertions, trace, *, iteration=False):
    original = "".join(f"\\{byte:03d}" for byte in raw)
    harness = f"""
local original = assert(loadstring("{original}"))
local recovered = function(...) {recovered} end
local observed
function inspect(record)
  assert(observed == nil and record.value == "payload" and record.flag == false)
  observed = record
end
for _, mode in ipairs({{"hit", "false", "nil", "zero"}}) do
  local expected_order
  for i, run in ipairs({{original, recovered}}) do
    local log = {{}}
    observed = nil
    function convert(id)
      assert(id == mode)
      log[#log + 1] = "convert"
      if id == "hit" then return "converted", "ignored" end
      if id == "false" then return false, "ignored" end
      if id == "zero" then return 0, "ignored" end
      return nil, "ignored"
    end
    local row = setmetatable({{}}, {{__index = function(_, key)
      log[#log + 1] = key
      if key == "id" then return mode end
      if key == "data" then return "payload" end
      if key == "flag" then return false end
      if key == "status" then return "status" end
      error(key)
    end}})
    local output = run({{fallback = row, skip = {{id = "drop"}}}})
    assert(#output == 1)
    local record = output[1]
    local expected = mode == "hit" and "converted" or mode == "zero" and 0 or "fallback"
    {assertions}
    if {str(iteration).lower()} then
      local keys = {{}}
      for key in pairs(record) do keys[#keys + 1] = key end
      local order = table.concat(keys, ",")
      if i == 1 then expected_order = order else assert(order == expected_order) end
    end
    assert(table.concat(log, ",") == "{trace}")
  end
end
"""
    assert execute(runtime(compiler), harness.encode()) == (b"", b"")


@pytest.mark.parametrize("profile", (HISTORICAL, "luajit-v2.0", "luajit-v2.1"))
@pytest.mark.parametrize(
    ("fields", "assertions", "trace"),
    [
        (FIELDS, 'assert(record.value == "payload" and record.flag == false)', "data,flag"),
        ("id=convert(v.id) or k", "assert(record.value == nil and record.flag == nil)", ""),
        (
            'id=convert(v.id) or k, ["data!"]=v.data, flag=v.flag',
            'assert(record["data!"] == "payload" and record.flag == false)',
            "data,flag",
        ),
    ],
)
def test_private_record_recompiles_exactly(profile, fields, assertions, trace):
    compiler = writer(profile)
    raw = compiler.dump(program(f"output[#output+1] = {{{fields}}}"))
    chunk = load(raw)
    if profile == HISTORICAL:
        assert [table for table in chunk.main.objects if isinstance(table, Table)] == [
            Table((), ())
        ]
    rebuilt = reconstruct(chunk, strict=True).source
    assert "{id = (convert(" in rebuilt
    assert compiler.dump(rebuilt) == raw
    log = ",".join(filter(None, ("id,id,convert", trace)))
    check_behavior(compiler, raw, rebuilt, "assert(record.id == expected)\n" + assertions, log)


@pytest.mark.parametrize(
    ("body", "assertions", "trace"),
    [
        (
            "output[#output+1] = {id=convert(v.id) or k, value=v.data, id=v.id, flag=v.flag}",
            'assert(record.id == mode and record.value == "payload" and record.flag == false)',
            "data,id,flag",
        ),
        (
            "output[#output+1] = {id=convert(v.id) or k, tag='fixed', value=v.data, flag=v.flag}",
            'assert(record.id == expected and record.tag == "fixed" and record.flag == false)',
            "data,flag",
        ),
        (
            "output[#output+1] = {id=convert(v.id) or k, 6, value=v.data, flag=v.flag}",
            "assert(record.id == expected and record[1] == 6 and record.flag == false)",
            "data,flag",
        ),
        (
            f"local index=#output+1; local record={{{FIELDS}}}; inspect(record); output[index]=record",
            "assert(record == observed and record.id == expected)",
            "data,flag",
        ),
        (
            "local index=#output+1; local record={id=convert(v.id) or k,value=v.data}; "
            "record.flag=v.status; output[index]=record",
            'assert(record.id == expected and record.flag == "status")',
            "data,status",
        ),
        (
            "local index=#output+1; local record={id=convert(v.id) or k,value=v.data}; "
            "record.flag=record.value; output[index]=record",
            'assert(record.id == expected and record.flag == "payload")',
            "data",
        ),
        (
            "local index=#output+1; local record={nil}; record.id=convert(v.id) or k; "
            "record.value=v.data; record.flag=v.flag; output[index]=record",
            'assert(record.id == expected and record.value == "payload" and record.flag == false)',
            "data,flag",
        ),
    ],
)
def test_ambiguous_or_observed_fields_keep_order(body, assertions, trace):
    compiler = writer(HISTORICAL)
    raw = compiler.dump(program(body))
    chunk = load(raw)
    rebuilt = reconstruct(chunk, strict=True).source
    assert "{id = (convert(" not in rebuilt and ".id = convert(" in rebuilt
    assert compare_chunks(chunk, compiler.compile(rebuilt)).passed
    check_behavior(compiler, raw, rebuilt, assertions, "id,id,convert," + trace)


def test_short_circuit_and_recompiles_exactly():
    compiler = writer(HISTORICAL)
    fields = FIELDS.replace(" or k", " and k")
    raw = compiler.dump(program(f"output[#output+1] = {{{fields}}}"))
    rebuilt = reconstruct(load(raw), strict=True).source
    assert "{id = (convert(" in rebuilt
    assert compiler.dump(rebuilt) == raw
    check_behavior(
        compiler,
        raw,
        rebuilt,
        """
    local id
    if mode == "hit" or mode == "zero" then id = "fallback" end
    if mode == "false" then id = false end
    assert(record.id == id and record.value == "payload" and record.flag == false)
""",
        "id,id,convert,data,flag",
    )


def test_template_after_fresh_field_name_stays_separate():
    compiler = writer(HISTORICAL)
    fields = FIELDS.replace("id=", "alternate=")
    raw = compiler.dump(program(f"output[#output+1] = {{{fields}}}"))
    chunk = load(raw)
    rebuilt = reconstruct(chunk, strict=True).source
    assert "{nil}" in rebuilt and ".alternate = " in rebuilt
    assert compare_chunks(chunk, compiler.compile(rebuilt)).passed
    check_behavior(
        compiler,
        raw,
        rebuilt,
        'assert(record.alternate == expected and record.value == "payload" and record.flag == false)',
        "id,id,convert,data,flag",
    )


def test_live_mode_keeps_original_field_insertions():
    compiler = writer(HISTORICAL)
    raw = compiler.dump(program(f"output[#output+1] = {{{FIELDS}}}"))
    rebuilt = reconstruct(load(raw), strict=True, jit_live_tables=True).source
    assert "{nil}" in rebuilt and ".id = convert(" in rebuilt
    check_behavior(
        compiler,
        raw,
        rebuilt,
        'assert(record.id == expected and record.value == "payload" and record.flag == false)',
        "id,id,convert,data,flag",
        iteration=True,
    )
