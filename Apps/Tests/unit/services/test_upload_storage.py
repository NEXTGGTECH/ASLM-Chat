# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
from pathlib import Path

import pytest

from Services import upload_storage
from Services.upload_storage import UploadStorageTarget, save_upload_to_sandbox
from Services.upload_storage import (
    display_kind_for_upload,
    load_upload_manifest,
    migrate_legacy_uploads,
    model_upload_payload,
    normalize_tool_server_ids,
    public_upload_payload,
    resolve_uploaded_file_host_path,
)


pytestmark = [pytest.mark.unit]


# Minimal stand-in for a Django uploaded file.
class _FakeUpload:
    # Build one upload with a declared name and content type.
    def __init__(self, name: str, content: bytes, content_type: str = ""):
        self.name = name
        self.content = content
        self.size = len(content)
        self.content_type = content_type

    # Return the whole payload (Django files also expose chunks()).
    def read(self) -> bytes:
        return self.content


# Redirect the sandbox, upload and manifest roots into a temporary directory; return the upload root
# and the external manifest root.
@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    sandbox_root = tmp_path / "_sandbox"
    legacy_root = sandbox_root / "User"
    manifest_root = tmp_path / "user_files"
    upload_root = manifest_root / "uploads"
    monkeypatch.setattr(upload_storage, "SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr(upload_storage, "LEGACY_USER_UPLOAD_ROOT", legacy_root)
    monkeypatch.setattr(upload_storage, "USER_UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(upload_storage, "USER_FILE_MANIFEST_ROOT", manifest_root)
    return upload_root, manifest_root


# Request normalization and routing

# Verify that tool server ids are trimmed, lowercased, de-duplicated and stripped of empty values.
def test_normalize_tool_server_ids_dedupes_and_lowercases():
    assert normalize_tool_server_ids(["Sandbox", "sandbox", " other ", "", None]) == ["sandbox", "other"]
    assert normalize_tool_server_ids(None) == []


# Verify that uploads for the sandbox tool server are routed into the persistent upload folder with
# the matching read-only model path prefix.
def test_resolve_upload_storage_target_routes_to_sandbox(isolated_storage):
    target = upload_storage.resolve_upload_storage_target(["sandbox"])

    assert isinstance(target, UploadStorageTarget)
    assert target.server_id == "sandbox"
    assert target.model_prefix == "/workspace/user_files"


# Stored names and scopes

# Verify that a run of characters that are unsafe in file names collapses to one underscore in the
# stored name, which is prefixed with the file id.
def test_stored_file_name_sanitizes_hostile_names():
    name = upload_storage._stored_file_name("abc123", 'weird<>:"|?*name.txt')

    assert name == "abc123__weird_name.txt"


# Verify that scopes are normalized to path-safe segments and empty or missing scopes fall back to
# "pending".
def test_safe_scope_normalizes_and_falls_back_to_pending():
    assert upload_storage._safe_scope("chat/1") == "chat_1"
    assert upload_storage._safe_scope("") == "pending"
    assert upload_storage._safe_scope(None) == "pending"


# Saving uploads

# Verify that saving an upload stores one file under the persistent upload root, writes the manifest
# under the external root by content hash, and returns the public payload.
def test_save_upload_persists_file_and_manifest(isolated_storage):
    upload_root, manifest_root = isolated_storage
    upload = _FakeUpload("notes.txt", b"hello upload", "text/plain")

    # Act: save the upload.
    manifest, payload = save_upload_to_sandbox(upload)

    # Assert: the file landed under the persistent upload root and the manifest describes it.
    stored_files = [path for path in upload_root.rglob("*") if path.is_file()]
    assert len(stored_files) == 1
    assert manifest.name == "notes.txt"
    assert manifest.sandbox_path.startswith("/workspace/user_files/")
    assert manifest.sandbox_path.endswith("__notes.txt")
    assert manifest.recommended_tools == ["sandbox"]
    assert not (upload_root / "_incoming").exists()

    # The manifest is stored per content hash under the external root.
    assert (manifest_root / manifest.sha256).is_dir()
    reloaded = load_upload_manifest(manifest.file_id)
    assert reloaded is not None
    assert reloaded["sha256"] == manifest.sha256

    # Assert: the returned public payload identifies the file and links its content.
    assert payload["file_id"] == manifest.file_id
    assert payload["content_url"] == f"/api/uploads/{manifest.file_id}/content/"
    assert payload["display_kind"] == "text"
    assert payload["pasted"] is False


# Verify that a pasted-text upload is marked in the manifest and in the public payload.
def test_save_pasted_upload_marks_manifest_and_payload(isolated_storage):
    manifest, payload = save_upload_to_sandbox(
        _FakeUpload("pasted.txt", b"long pasted text", "text/plain"),
        pasted=True,
    )

    assert manifest.pasted is True
    assert payload["pasted"] is True
    assert payload["display_kind"] == "pasted"
    assert payload["type_label"] == "Pasted"
    reloaded = load_upload_manifest(manifest.file_id)
    assert reloaded is not None
    assert reloaded["pasted"] is True
    assert public_upload_payload(reloaded)["pasted"] is True


# Verify that saving the same content twice yields the same file id and a single stored file.
def test_save_upload_is_deduplicated_by_content(isolated_storage):
    upload_root, _manifest_root = isolated_storage
    first = save_upload_to_sandbox(_FakeUpload("a.txt", b"same bytes", "text/plain"))
    second = save_upload_to_sandbox(_FakeUpload("a.txt", b"same bytes", "text/plain"))

    assert first[0].file_id == second[0].file_id
    stored_files = [path for path in upload_root.rglob("*") if path.is_file()]
    assert len(stored_files) == 1


# Verify that equal pasted-text uploads are kept as separate stored attachments with distinct ids.
def test_save_pasted_uploads_are_not_deduplicated(isolated_storage):
    upload_root, _manifest_root = isolated_storage
    first_manifest, _first_payload = save_upload_to_sandbox(
        _FakeUpload("pasted.txt", b"same pasted text", "text/plain"),
        pasted=True,
    )
    second_manifest, _second_payload = save_upload_to_sandbox(
        _FakeUpload("pasted.txt", b"same pasted text", "text/plain"),
        pasted=True,
    )

    assert first_manifest.file_id != second_manifest.file_id
    stored_files = [path for path in upload_root.rglob("*") if path.is_file()]
    assert len(stored_files) == 2
    assert load_upload_manifest(first_manifest.file_id) is not None
    assert load_upload_manifest(second_manifest.file_id) is not None


# Verify that a path-traversal upload name is reduced to its safe basename in the returned payload.
def test_save_upload_sanitizes_hostile_names(isolated_storage):
    _manifest, payload = save_upload_to_sandbox(
        _FakeUpload("../../etc/passwd.txt", b"x", "text/plain")
    )

    assert payload["name"] == "passwd.txt"
    assert ".." not in payload["name"]


# Verify that an upload whose declared size exceeds the limit is rejected with a "too large" error.
def test_save_upload_rejects_oversized_declared_size(monkeypatch):
    upload = _FakeUpload("big.bin", b"x")
    upload.size = upload_storage.MAX_UPLOAD_BYTES + 1

    with pytest.raises(ValueError, match="too large"):
        save_upload_to_sandbox(upload)


# Verify that the chunked streaming path enforces the size limit while reading even when the declared
# size is zero.
def test_save_upload_enforces_size_limit_while_streaming(isolated_storage, monkeypatch):
    # Upload stand-in that only offers chunks() and declares no size.
    class _ChunkedUpload:
        name = "stream.bin"
        size = 0
        content_type = "application/octet-stream"

        # Yield two chunks that together exceed the configured limit.
        def chunks(self):
            yield b"x" * 8
            yield b"y" * 8

    monkeypatch.setattr(upload_storage, "MAX_UPLOAD_BYTES", 10)

    with pytest.raises(ValueError, match="too large"):
        save_upload_to_sandbox(_ChunkedUpload())


# Host path resolution

# Verify that a model sandbox path maps back to the stored host file inside the upload root.
def test_resolve_host_path_maps_model_path_back_to_disk(isolated_storage):
    upload_root, _manifest_root = isolated_storage
    manifest, _payload = save_upload_to_sandbox(_FakeUpload("findme.txt", b"content", "text/plain"))

    host_path = resolve_uploaded_file_host_path({"sandbox_path": manifest.sandbox_path})

    assert host_path.is_file()
    assert host_path.read_bytes() == b"content"
    assert host_path.parent.parent == upload_root.resolve()


# Verify that a legacy manifest path falls back to the migrated file under the persistent upload root.
def test_resolve_host_path_accepts_legacy_prefix_for_migrated_file(isolated_storage):
    upload_root, _manifest_root = isolated_storage
    relative = Path("abc123") / "file__old.txt"
    target = upload_root / relative
    target.parent.mkdir(parents=True)
    target.write_bytes(b"migrated")

    resolved = resolve_uploaded_file_host_path({
        "sandbox_path": f"/workspace/_sandbox/User/{relative.as_posix()}",
    })

    assert resolved == target.resolve()


# Verify that empty paths, paths outside the upload prefixes and paths that escape them with ".."
# raise an error instead of resolving.
def test_resolve_host_path_rejects_escapes_and_missing_files():
    with pytest.raises(FileNotFoundError):
        resolve_uploaded_file_host_path({"sandbox_path": ""})
    with pytest.raises(FileNotFoundError):
        resolve_uploaded_file_host_path({"sandbox_path": "/workspace/Other/file.txt"})
    with pytest.raises((FileNotFoundError, ValueError)):
        resolve_uploaded_file_host_path({"sandbox_path": "/workspace/_sandbox/User/../secret.txt"})
    with pytest.raises((FileNotFoundError, ValueError)):
        resolve_uploaded_file_host_path({"sandbox_path": "/workspace/user_files/../secret.txt"})


# Legacy sidecar manifests

# Verify that a manifest stored next to the file in the legacy sidecar layout still loads by file id
# and unknown or empty ids return None.
def test_load_upload_manifest_falls_back_to_legacy_sidecars(isolated_storage):
    _upload_root, _manifest_root = isolated_storage
    legacy_root = upload_storage.LEGACY_USER_UPLOAD_ROOT
    sidecar = legacy_root / "legacy"
    sidecar.mkdir(parents=True)
    document = {"file_id": "abc123", "sha256": "abc", "name": "old.txt"}
    sidecar.joinpath("abc123__old.txt.manifest.json").write_text(
        json.dumps(document), encoding="utf-8"
    )

    assert load_upload_manifest("abc123") == document
    assert load_upload_manifest("missing-id") is None
    assert load_upload_manifest("") is None


# Verify that migrating legacy uploads moves the referenced file, rewrites the manifest sandbox path,
# and is idempotent on the second run.
def test_migrate_legacy_uploads_moves_files_and_rewrites_manifests(isolated_storage):
    upload_root, manifest_root = isolated_storage
    legacy_root = upload_storage.LEGACY_USER_UPLOAD_ROOT
    relative = Path("abc123") / "file__old.txt"
    legacy_file = legacy_root / relative
    legacy_file.parent.mkdir(parents=True)
    legacy_file.write_bytes(b"legacy")
    manifest_path = manifest_root / "abc123" / "file.manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest = {
        "file_id": "file",
        "name": "old.txt",
        "mime": "text/plain",
        "size_bytes": 6,
        "sha256": "abc123",
        "sandbox_path": f"/workspace/_sandbox/User/{relative.as_posix()}",
        "text_available": True,
        "text_preview": "legacy",
        "text_total_chars": 6,
        "text_truncated": False,
        "vision_available": False,
        "archive_tree": None,
        "table_preview": None,
        "recommended_tools": ["sandbox"],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = migrate_legacy_uploads()

    assert result == {"moved_files": 1, "updated_manifests": 1}
    assert (upload_root / relative).read_bytes() == b"legacy"
    assert not legacy_file.exists()
    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated["sandbox_path"] == f"/workspace/user_files/{relative.as_posix()}"
    assert migrate_legacy_uploads() == {"moved_files": 0, "updated_manifests": 0}


# Verify that migrating an old pasted-text manifest adds the pasted flag so the card keeps its identity.
def test_migrate_legacy_uploads_marks_old_pasted_text_manifest(isolated_storage):
    upload_root, manifest_root = isolated_storage
    legacy_root = upload_storage.LEGACY_USER_UPLOAD_ROOT
    relative = Path("pasted-sha") / "pasted__pasted.txt"
    legacy_file = legacy_root / relative
    legacy_file.parent.mkdir(parents=True)
    legacy_file.write_text("old pasted text", encoding="utf-8")
    manifest_path = manifest_root / "pasted-sha" / "pasted.manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest = {
        "file_id": "pasted",
        "name": "pasted.txt",
        "mime": "text/plain",
        "size_bytes": 15,
        "sha256": "pasted-sha",
        "sandbox_path": f"/workspace/_sandbox/User/{relative.as_posix()}",
        "text_available": True,
        "text_preview": "old pasted text",
        "text_total_chars": 15,
        "text_truncated": False,
        "vision_available": False,
        "archive_tree": None,
        "table_preview": None,
        "recommended_tools": ["sandbox"],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    migrate_legacy_uploads()

    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated["pasted"] is True
    assert (upload_root / relative).read_text(encoding="utf-8") == "old pasted text"
    assert public_upload_payload(updated)["display_kind"] == "pasted"


# Display kinds and payloads

# Verify that the display kind and label of an upload follow its MIME type and file extension.
@pytest.mark.parametrize(
    ("name", "mime", "kind", "label"),
    [
        ("photo.PNG", "image/png", "image", "Image"),
        ("song.mp3", "", "audio", "Audio"),
        ("clip.mkv", "", "video", "Video"),
        ("bundle.zip", "", "archive", "ZIP archive"),
        ("docs.rar", "", "archive", "Archive"),
        ("paper.pdf", "", "document", "PDF document"),
        ("report.docx", "", "document", "Word document"),
        ("table.xlsx", "", "table", "Excel spreadsheet"),
        ("rows.csv", "", "table", "CSV table"),
        ("deck.pptx", "", "presentation", "PowerPoint presentation"),
        ("main.py", "", "code", "Code file"),
        ("notes.md", "", "text", "Text file"),
        ("mystery.xyz", "", "file", "File"),
    ],
)
def test_display_kind_for_upload(name, mime, kind, label):
    assert display_kind_for_upload(name, mime) == (kind, label)


# Verify that the public payload is identical whether built from a manifest object or its dictionary.
def test_public_payload_accepts_manifest_or_dict():
    from Services.file_manifests import build_uploaded_file_manifest

    manifest = build_uploaded_file_manifest(b"content", name="a.txt", mime="text/plain")
    from_manifest = public_upload_payload(manifest)
    from_dict = public_upload_payload(manifest.to_dict())

    assert from_manifest == from_dict
    assert from_dict["display_kind"] == "text"


# Verify that the model payload hides the sandbox path and the sandbox tool recommendation when the
# sandbox is disabled and passes the manifest through unchanged when it is enabled.
def test_model_payload_hides_sandbox_state_when_disabled():
    manifest = {
        "sandbox_path": "/workspace/_sandbox/User/a.txt",
        "recommended_tools": ["sandbox", "archive"],
    }

    disabled = model_upload_payload(manifest, sandbox_enabled=False)
    enabled = model_upload_payload(manifest, sandbox_enabled=True)

    assert disabled["sandbox_path"] is None
    assert disabled["recommended_tools"] == ["archive"]
    assert enabled == manifest
