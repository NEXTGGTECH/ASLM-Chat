# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from browser import camoucat_executable
from browser_process import BrowserProcessManager, _json_safe_context
from camoucat.pkgman import CamoucatFetcher, PKGMAN
from camoucore import fpgen_model
from camoucore.exceptions import CorruptedDownload
from Settings import first_run


# Verify that the official catalog resolves native builds and uses x64 only where Windows needs emulation.
@pytest.mark.unit
@pytest.mark.parametrize(("system", "machine", "asset_arch"), [
    ("win", "AMD64", "x86_64"),
    ("win", "ARM64", "x86_64"),
    ("lin", "x86_64", "x86_64"),
    ("mac", "x86_64", "x86_64"),
    ("mac", "arm64", "arm64"),
])
def test_camoucat_release_platform(monkeypatch, system, machine, asset_arch) -> None:
    monkeypatch.setattr(first_run.platform, "machine", lambda: machine)
    monkeypatch.setattr(PKGMAN, "os_name", system)
    assets = [
        {"name": f"camoucat-159.0-beta.48-{name}.{arch}.zip", "browser_download_url": f"{name}/{arch}"}
        for name, arch in (("win", "x86_64"), ("lin", "x86_64"), ("mac", "x86_64"), ("mac", "arm64"))
    ]
    monkeypatch.setattr("camoucat.pkgman.github_api", lambda path: [{"assets": assets}])

    source = first_run._camoucat_release_source(PKGMAN)
    assert source.get_arch() == asset_arch
    assert first_run._latest_camoucat_release(PKGMAN, source).url == f"{system}/{asset_arch}"


# Verify that refreshing installs the new available build and that a failed refresh preserves the active one.
@pytest.mark.unit
def test_camoucat_installs_latest_and_preserves_previous_build(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(first_run.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(PKGMAN, "install_dir", tmp_path / "browsers" / "camoucat")
    monkeypatch.setattr(fpgen_model, "ensure_fpgen_model", lambda: None)
    monkeypatch.setattr(PKGMAN, "ensure_browser_profile_dir", lambda: None)
    source = first_run._camoucat_release_source(PKGMAN)
    platform_suffix = f"{PKGMAN.os_name}.{source.get_arch()}"

    # Provide matching release metadata and a tiny archive using the SDK's real installer.
    archive = io.BytesIO()
    executable = Path(PKGMAN.launch_files[PKGMAN.os_name])
    if PKGMAN.os_name == "mac":
        executable = Path(PKGMAN.product.mac_app) / "Contents" / "MacOS" / executable.name
    with ZipFile(archive, "w") as bundle:
        bundle.writestr(executable.as_posix(), b"test executable")
        bundle.writestr("application.ini", b"test metadata")
    asset = archive.getvalue()
    digest = hashlib.sha256(asset).hexdigest()

    available_builds = ["beta.41"]

    # Expose only official releases and use the same checksum metadata as GitHub.
    def releases(path):
        assert path == "repos/daijro/camoucat/releases"
        return [
            {"assets": [{
                "name": f"camoucat-159.0-{build}-{platform_suffix}.zip",
                "browser_download_url": f"https://example.test/{build}.zip",
                "digest": f"sha256:{digest}",
            }]}
            for build in reversed(available_builds)
        ]

    # Count archive downloads and simulate a damaged network response for one release.
    downloads = []

    def download(stream, url):
        downloads.append(url)
        stream.write(b"bad archive" if url.endswith("/beta.43.zip") else asset)
        return stream

    monkeypatch.setattr("camoucat.pkgman.github_api", releases)
    monkeypatch.setattr(CamoucatFetcher, "download_file", staticmethod(download))

    old_executable = first_run.install_camoucat_browser()
    available_builds.append("beta.42")
    new_executable = first_run.install_camoucat_browser()
    assert "beta.42" in new_executable
    assert camoucat_executable() == new_executable
    assert Path(old_executable).is_file()
    assert first_run.install_camoucat_browser() == new_executable
    assert downloads == ["https://example.test/beta.41.zip", "https://example.test/beta.42.zip"]

    available_builds.append("beta.43")
    with pytest.raises(CorruptedDownload):
        first_run.install_camoucat_browser()
    assert camoucat_executable() == new_executable


# Verify that the worker context drops the MCP session, keeps plain values and always carries the module
# and project directories.
@pytest.mark.unit
def test_json_safe_context_strips_mcp_session() -> None:
    safe = _json_safe_context(
        {
            "mcp_session": object(),
            "engine": "ollama-service",
            "module_dir": "/tmp/project",
        }
    )
    assert "mcp_session" not in safe
    assert safe["engine"] == "ollama-service"
    assert "module_dir" in safe
    assert "project_dir" in safe


# Verify that bound methods and arbitrary runtime objects are dropped at every nesting level, and that the
# result can be serialized to JSON unchanged.
@pytest.mark.unit
def test_json_safe_context_drops_methods_and_runtime_objects_recursively() -> None:
    # Runtime object with a bound method, standing in for a lock, event or session.
    class RuntimeObject:
        # Provide a bound method, which is callable and must be dropped.
        def callback(self) -> None:
            return None

    # Build a context with runtime-only values at the top level and inside a nested dict and list.
    runtime = RuntimeObject()
    safe = _json_safe_context(
        {
            "callback": runtime.callback,
            "cancel_event": runtime,
            "nested": {
                "label": "browser",
                "callback": runtime.callback,
                "items": ["kept", runtime.callback, runtime],
            },
        }
    )

    # Only the plain values survive, and the result round-trips through JSON.
    assert "callback" not in safe
    assert "cancel_event" not in safe
    assert safe["nested"] == {"label": "browser", "items": ["kept"]}
    assert json.loads(json.dumps(safe)) == safe


# Verify that only worker exit and broken-pipe errors are retryable, while successful responses and
# ordinary tool errors are not.
@pytest.mark.unit
def test_worker_response_is_retryable_only_for_transient_errors() -> None:
    manager = BrowserProcessManager()
    assert manager._worker_response_is_retryable({"ok": False, "error": "browser worker exited"})
    assert manager._worker_response_is_retryable({"ok": False, "error": "broken pipe while writing"})
    assert not manager._worker_response_is_retryable({"ok": True})
    assert not manager._worker_response_is_retryable({"ok": False, "error": "element ref not found"})


# Verify that the stale-refs notice is prepended both to a plain string result and to the model_context
# of a structured result.
@pytest.mark.unit
def test_restored_refs_message_prepends_note_for_string_and_dict() -> None:
    manager = BrowserProcessManager()
    text = manager._restored_refs_message("snapshot body")
    assert "previous browser refs are no longer valid" in text
    assert "snapshot body" in text

    structured = manager._restored_refs_message(
        {"model_context": "ctx", "ui": {"status": "done"}}
    )
    assert isinstance(structured, dict)
    assert "previous browser refs are no longer valid" in structured["model_context"]
