"""Release evidence must describe the files that were actually tested."""

from __future__ import annotations

import json
from pathlib import Path

import package_release
import pytest
import validate


def test_validation_report_pins_executable_inputs() -> None:
    names = validate.source_hashes()
    for path in (
        "src/luavibes/cli.py",
        "src/luavibes/inspection/explorer.js",
        "src/luavibes/patterns/browser.html",
        "src/luavibes/patterns/browser.css",
        "src/luavibes/patterns/browser.js",
        "src/luavibes/patterns/catalog.json",
        "src/luavibes/patterns/programs.json",
        "src/luavibes/patterns/rules.json",
        "src/luavibes/inspection/explorer.html",
        "src/luavibes/inspection/explorer.css",
        "docs/research/catalog.json",
        "docs/research/catalog.html.in",
        "tools/research_catalog.py",
        "tools/validate.py",
        "tools/validation_worker.py",
        "tools/stress.py",
        "tests/integration/test_cli.py",
        "tests/fixtures/trusted.json",
        "tests/fixtures/features/open_flush.lua",
        "toolchains/references.json",
        "toolchains/wheels.sha256",
        "toolchains/dialects.json",
        "toolchains/official.json",
        "toolchains/legacy.json",
        "toolchains/luau.json",
        "tools/luau_fixture.cpp",
        "toolchains/SHA512SUMS",
    ):
        assert path in names
    assert all(
        name.startswith(("src/luavibes/", "tests/", "tools/", "toolchains/"))
        or name
        in {
            "pyproject.toml",
            "MANIFEST.in",
            "docs/research/catalog.json",
            "docs/research/catalog.html.in",
        }
        for name in names
    )


def test_report_rejects_revision_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "checks.json"
    before = {"module.py": "before"}
    monkeypatch.setattr(validate, "source_hashes", lambda: before)
    validate.save_report(output, {"checks": 8}, before)
    assert json.loads(output.read_text()) == {"checks": 8, "source_sha256": before}
    monkeypatch.setattr(validate, "source_hashes", lambda: {"module.py": "after"})
    with pytest.raises(RuntimeError, match="changed"):
        validate.save_report(output, {"checks": 12}, before)
    assert json.loads(output.read_text())["checks"] == 8


def test_release_requires_complete_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = tmp_path / "report.json"
    monkeypatch.setattr(package_release, "REPORT", report)
    revision = validate.source_hashes()
    results = {"status": "passed", "source_sha256": revision, "combinations": []}
    report.write_text(json.dumps(results))
    with pytest.raises(ValueError, match="incomplete release matrix"):
        package_release.check_report()
    revision.pop("src/luavibes/cli.py")
    report.write_text(json.dumps(results))
    with pytest.raises(ValueError, match="revision"):
        package_release.check_report()


@pytest.mark.parametrize("fail", ["empty_exception", "partial"])
def test_dialect_and_stress_reports_reject_incomplete_runs(
    fail: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    import check_dialects
    import stress

    def incomplete(*args) -> int:
        if fail == "empty_exception":
            raise AssertionError
        return 1

    monkeypatch.setattr(check_dialects, "check_jit", incomplete)
    monkeypatch.setattr(check_dialects, "check_puc", incomplete)
    for kind in ("luajit-v2.1", "lnum32"):
        _, _, reason = check_dialects.check((kind, "case", b""))
        assert reason and ("AssertionError" if fail == "empty_exception" else "missing") in reason
    monkeypatch.setattr(stress, "check", incomplete)
    monkeypatch.setattr(stress, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["stress.py", "--seeds", "1", "--jobs", "1"])
    with pytest.raises(SystemExit) as error:
        stress.main()
    assert error.value.code == 1
    result = json.loads((tmp_path / "validation/stress.json").read_text())
    assert result["cases"] == 0 and result["status"] == "failed"
    assert (
        len(result["failures"])
        == result["expected"] // 2
        == len(stress.MODES) * len(stress.RELEASES)
    )


def test_target_test_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    from build_targets import python_env
    from targets import TARGETS

    t = TARGETS["x86_64"]
    monkeypatch.setenv("PYTEST_ADDOPTS", "--deselect=tests/integration")
    monkeypatch.setenv("PYTEST_PLUGINS", "unrelated")
    env = python_env(t)
    assert "PYTEST_ADDOPTS" not in env and "PYTEST_PLUGINS" not in env
    monkeypatch.setattr(validate, "execute", lambda *a, **kw: (b"1 passed, 2 deselected", b""))
    with pytest.raises(RuntimeError, match="incomplete target tests"):
        validate.target_tests(t)


def test_runtime_digest_includes_libraries_and_executable_bits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import targets

    monkeypatch.setattr(targets, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(validate, "ARTIFACTS", tmp_path)
    t = targets.TARGETS["x86_64"]
    (t.runtime / "lib").mkdir(parents=True)
    lua = tmp_path / t.name / "5.1/luac"
    lua.parent.mkdir()
    lua.write_text("stub")
    lua.chmod(0o600)
    module = t.runtime / "lib/sample.py"
    module.write_text("original")
    baseline = validate.runtime_digest(t, ["5.1"])
    module.with_suffix(".pyc").write_bytes(b"cache")
    assert validate.runtime_digest(t, ["5.1"]) == baseline
    module.write_text("changed")
    assert validate.runtime_digest(t, ["5.1"]) != baseline
    module.write_text("original")
    lua.chmod(0o700)
    assert validate.runtime_digest(t, ["5.1"]) != baseline


def test_validation_does_not_parse_diagnostic_text_in_strings(tmp_path: Path) -> None:
    from targets import ARTIFACTS
    from validation_worker import process

    compiler = str(ARTIFACTS / "x86_64/5.4/luac")
    chunk = validate.execute([compiler, "-o", "-", "-"], b'print(" ; invalid: ")')[0]
    path = tmp_path / "message.luac"
    path.write_bytes(chunk)
    oracle = validate.execute([compiler, "-p", "-l", "-l", "-"], chunk)[0]
    _, recovered = process(path, "5.4", validate.signature(oracle), False, "little", 64)
    assert '" ; invalid: "' in recovered


def test_cached_toolchain_repair_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import tarfile

    import targets

    monkeypatch.setattr(targets, "TOOLS", tmp_path)
    target = targets.TARGETS["x86_64"]
    target.directory.mkdir()
    stamp = target.directory / ".sha512"
    stamp.write_text("old stamp")
    archive = tmp_path / (target.directory.name + ".tgz")
    compiler = Path(target.tool("gcc"))
    payload = b"test compiler"
    with tarfile.open(archive, "w:gz") as output:
        entry = tarfile.TarInfo(str(compiler.relative_to(tmp_path)))
        entry.size = len(payload)
        output.addfile(entry, io.BytesIO(payload))
    checksum = targets.digest(archive, "sha512")
    monkeypatch.setattr(targets, "SOURCES", tmp_path)
    (tmp_path / "SHA512SUMS").write_text(f"{checksum}  {archive.name}\n")
    target.install(True)
    assert compiler.read_bytes() == payload and stamp.read_text() == checksum

    rename = Path.rename

    def fail_publish(self: Path, other: Path) -> Path:
        if self != target.directory and self.name == target.directory.name:
            raise OSError("simulated installation failure")
        return rename(self, other)

    monkeypatch.setattr(Path, "rename", fail_publish)
    stamp.write_text("different")
    with pytest.raises(OSError, match="installation failure"):
        target.install(True)
    assert compiler.read_bytes() == payload and stamp.read_text() == "different"


def test_research_catalog_and_offline_script(tmp_path: Path) -> None:
    from base64 import b64encode
    from hashlib import sha256

    from research_catalog import NOTES, inventory, render

    doc = inventory()
    assert set(NOTES) <= {r["name"] for r in doc["archives"]}
    assert doc["summary"]["archives"] == 446 and doc["summary"]["source_trees"] == 373
    jte = next(row for row in doc["archives"] if row["name"] == "jte/lua-decompiler")
    assert jte["name"] in NOTES and jte["verified_members"] == 78
    assert set(jte["license_files"]) == {"LICENSE-APACHE", "LICENSE-MIT"}
    html = render(doc)
    assert "<script src=" not in html and "connect-src 'none'" in html
    embedded = json.loads(
        html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    )
    assert embedded.pop("notes") == NOTES and embedded == doc
    js = html.split("<script>")[1].split("</script>")[0]
    assert "sha256-" + b64encode(sha256(js.encode()).digest()).decode() in html
    with pytest.raises(ValueError, match="missing or changed"):
        inventory(archives=tmp_path)
    doc["archives"].pop()
    stale = tmp_path / "catalog.json"
    stale.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="summary"):
        inventory(stale)


def test_catalog_matches_the_compiler_corpora() -> None:
    from check_legacy_sources import ARCHIVE, REVISION, SHA256
    from research_catalog import inventory
    from targets import TOOLS

    records = {r["name"]: r for r in inventory()["archives"]}
    references = json.loads((TOOLS / "community.json").read_bytes())
    references.append(dict(name="styinx/lua4dec", revision=REVISION, url=ARCHIVE, sha256=SHA256))
    for pin in references:
        row = records[pin["name"]]
        assert (row["revision"], row["download"], row["sha256"]) == (
            pin["revision"],
            pin["url"],
            pin["sha256"],
        )
    for row in records.values():
        if row["host"] == "SourceForge":
            assert not row["project"].endswith("/download")


def test_catalog_download_and_verified_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import io
    import urllib.request
    import zipfile

    from research_catalog import download

    source = io.BytesIO()
    data = b"return 1\n"
    with zipfile.ZipFile(source, "w") as z:
        z.comment = b"abcdef"
        z.writestr("snapshot-abcdef/program.lua", data)
        info = z.infolist()[0]
    blob = source.getvalue()
    members = [["program.lua", len(data), info.external_attr, hashlib.sha256(data).hexdigest()]]
    pin = dict(
        file="local.zip",
        download="https://example.org/archive/abcdef",
        revision="abcdef",
        bytes=len(blob),
        sha256=hashlib.sha256(blob).hexdigest(),
        verified_members=1,
        members_sha256=hashlib.sha256(
            json.dumps(members, separators=(",", ":")).encode()
        ).hexdigest(),
    )

    class Response(io.BytesIO):
        url = pin["download"]

    requests = []

    def provide(request, timeout):
        requests.append(request.full_url)
        return Response(blob)

    monkeypatch.setattr(urllib.request, "urlopen", provide)
    doc = dict(archives=[pin])
    download(doc, tmp_path)
    download(doc, tmp_path)
    assert requests == [pin["download"]]
    assert list(tmp_path.iterdir()) == [tmp_path / "local.zip"]
    (tmp_path / "local.zip").write_bytes(b"previous")
    with pytest.raises(ValueError, match="changed"):
        download(doc, tmp_path)
    assert (tmp_path / "local.zip").read_bytes() == b"previous"
    assert requests == [pin["download"]]
