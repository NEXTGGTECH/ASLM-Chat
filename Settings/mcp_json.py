# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

# Project root, the MCP folder inside it and the user-editable mcp.json file.
BASE_DIR = Path(__file__).resolve().parent.parent
MCP_DIR = BASE_DIR / "MCP"
MCP_JSON_PATH = MCP_DIR / "mcp.json"

# Content of a freshly created mcp.json: an empty mcpServers object.
DEFAULT_MCP_JSON = (
    "{\n"
    '  "mcpServers": {\n'
    "  }\n"
    "}\n"
)

# Fields the form can edit for each transport, in display order.
STDIO_FIELDS = ("command", "args", "env", "cwd")
HTTP_FIELDS = ("url", "headers")
EDITABLE_FIELDS = (*STDIO_FIELDS, *HTTP_FIELDS)

# Transport of a user MCP server: a local process over stdio or a remote HTTP endpoint.
TransportKind = Literal["stdio", "http"]


# One normalized MCP server entry from mcpServers. An entry is either stdio (command, args,
# env, cwd set) or http (url, headers set); the fields of the other transport stay empty.
@dataclass(frozen=True)
class UserMcpServerEntry:
    config_key: str
    server_id: str
    display_name: str
    transport: TransportKind
    command: str | None
    args: list[str]
    env: dict[str, str] | None
    cwd: str | None
    url: str | None
    headers: dict[str, str] | None


# A validation failure with the path or source location the editor can highlight.
class McpConfigError(ValueError):
    # Keep the error code independent of the fallback text sent to other callers.
    def __init__(self, code: str, message: str, path: tuple[str, ...] = (), **location: int):
        super().__init__(message)
        self.details = {"code": code, "path": path, **location}


# The unmerged pairs of one JSON object, kept until duplicate keys can be reported with their path.
class _ObjectPairs(list):
    pass


# Build a stable slug from a display name for MCP server ids.
def _slugify(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")
    return normalized or "mcp"


# Create MCP/ and a default mcp.json when the file is missing.
def ensure_default_mcp_json() -> None:
    MCP_DIR.mkdir(parents=True, exist_ok=True)
    if MCP_JSON_PATH.is_file():
        return
    MCP_JSON_PATH.write_text(DEFAULT_MCP_JSON, encoding="utf-8")


# Return path and mtime for cache invalidation, or None when the file is absent.
def mcp_json_signature_for(module_dir: Path | None = None) -> tuple[str, int] | None:
    path = (Path(module_dir) if module_dir is not None else BASE_DIR) / "MCP" / "mcp.json"
    if not path.is_file():
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return (str(path.resolve()), stat.st_mtime_ns)


# Return path and mtime for cache invalidation, or None when the file is absent.
def mcp_json_signature() -> tuple[str, int] | None:
    return mcp_json_signature_for(BASE_DIR)


# Pick a unique server id that does not collide with reserved ids.
def _unique_server_id(base: str, taken: set[str]) -> str:
    candidate = base
    if candidate not in taken:
        return candidate
    prefixed = f"user_{base}"
    if prefixed not in taken:
        return prefixed
    index = 2
    while True:
        probe = f"user_{base}_{index}"
        if probe not in taken:
            return probe
        index += 1


# Parse one module's mcp.json and return user server entries with stable ids.
def iter_user_mcp_entries_for(module_dir: Path, reserved_ids: set[str]) -> list[UserMcpServerEntry]:
    # Read the module's MCP/mcp.json; a missing, unreadable or malformed file yields no entries.
    path = Path(module_dir) / "MCP" / "mcp.json"
    if not path.is_file():
        return []

    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError, ValueError):
        return []

    if not isinstance(data, dict):
        return []

    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        return []

    taken: set[str] = set(reserved_ids)
    result: list[UserMcpServerEntry] = []

    for raw_key, raw_entry in servers.items():
        # Skip entries that are not objects, have no name, or are neither or both of url/command.
        if not isinstance(raw_entry, dict):
            continue
        key = str(raw_key or "").strip()
        if not key:
            continue

        url = str(raw_entry.get("url") or "").strip() or None
        command = str(raw_entry.get("command") or "").strip() or None

        if url and command:
            continue
        if not url and not command:
            continue

        # Derive a stable server id from the entry name that avoids reserved and earlier ids.
        base_id = _slugify(key)
        server_id = _unique_server_id(base_id, taken)
        taken.add(server_id)

        # Normalize the optional args, env, cwd and headers fields, dropping values of the wrong type.
        args_raw = raw_entry.get("args")
        args: list[str] = []
        if isinstance(args_raw, list):
            args = [str(a) for a in args_raw]

        env: dict[str, str] | None = None
        if isinstance(raw_entry.get("env"), dict):
            env = {str(k): str(v) for k, v in raw_entry["env"].items()}

        cwd_raw = raw_entry.get("cwd")
        cwd = str(cwd_raw).strip() if isinstance(cwd_raw, str) and str(cwd_raw).strip() else None

        headers: dict[str, str] | None = None
        if isinstance(raw_entry.get("headers"), dict):
            headers = {str(k): str(v) for k, v in raw_entry["headers"].items()}

        # An http entry keeps only url and headers; a stdio entry keeps command, args, env and cwd.
        if url:
            result.append(
                UserMcpServerEntry(
                    config_key=raw_key,
                    server_id=server_id,
                    display_name=key,
                    transport="http",
                    command=None,
                    args=[],
                    env=None,
                    cwd=None,
                    url=url,
                    headers=headers,
                )
            )
            continue

        result.append(
            UserMcpServerEntry(
                config_key=raw_key,
                server_id=server_id,
                display_name=key,
                transport="stdio",
                command=command,
                args=args,
                env=env,
                cwd=cwd,
                url=None,
                headers=None,
            )
        )

    return result


# Parse mcp.json and return user server entries with stable ids.
def iter_user_mcp_entries(reserved_ids: set[str]) -> list[UserMcpServerEntry]:
    ensure_default_mcp_json()
    return iter_user_mcp_entries_for(BASE_DIR, reserved_ids)


# Return mcp.json contents, creating a default file when needed.
def load_raw_text() -> str:
    ensure_default_mcp_json()
    return MCP_JSON_PATH.read_text(encoding="utf-8")


# Parse mcp.json into a dictionary.
def load_parsed() -> dict[str, Any]:
    ensure_default_mcp_json()
    raw = MCP_JSON_PATH.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {MCP_JSON_PATH}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("mcp.json root must be a JSON object")
    return data


# Decode strict JSON and retain paths to keys that would otherwise be silently overwritten.
def _parse_editor_document(text: str) -> dict[str, Any]:
    # Reject repeated keys before reducing the ordered pairs to ordinary dictionaries.
    def merge_pairs(value, path: tuple[str, ...]):
        if isinstance(value, _ObjectPairs):
            result = {}
            for key, child in value:
                child_path = (*path, key)
                if key in result:
                    raise McpConfigError("duplicateKey", f"Duplicate key {key!r}", child_path)
                result[key] = merge_pairs(child, child_path)
            return result
        if isinstance(value, list):
            return [merge_pairs(child, (*path, str(index))) for index, child in enumerate(value)]
        return value

    # Reject the non-finite numeric literals accepted by Python's default decoder.
    def reject_constant(value: str):
        raise McpConfigError("invalidJson", f"Invalid JSON constant {value}")

    try:
        pairs = json.loads(text, object_pairs_hook=_ObjectPairs, parse_constant=reject_constant)
        data = merge_pairs(pairs, ())
    except json.JSONDecodeError as exc:
        raise McpConfigError(
            "invalidJson", f"Invalid JSON: {exc}", line=exc.lineno, column=exc.colno,
        ) from exc
    except RecursionError as exc:
        raise McpConfigError("invalidJson", "The JSON is nested too deeply") from exc
    except McpConfigError:
        raise
    except ValueError as exc:
        raise McpConfigError("invalidJson", "The JSON contains an out-of-range number") from exc
    validate_mcp_document(data)
    return data


# Check that the configured URL names an HTTP endpoint with a valid host and port.
def _is_http_endpoint(value: str) -> bool:
    url = value.strip()
    if any(char.isspace() or ord(char) < 32 or char == "\\" for char in url):
        return False
    try:
        parsed = urlsplit(url)
        port = parsed.port
        return parsed.scheme in {"http", "https"} and bool(parsed.hostname) and port != 0
    except ValueError:
        # urlsplit rejects malformed bracketed hosts and non-numeric or out-of-range ports.
        return False


# Require a string-to-string mapping for headers or environment variables when supplied.
def _validate_string_map(value: Any, path: tuple[str, ...]) -> None:
    if value is not None and (
        not isinstance(value, dict)
        or any(not isinstance(key, str) or not isinstance(item, str) for key, item in value.items())
    ):
        raise McpConfigError("expectedMap", "Expected an object with string values", path)
    if isinstance(value, dict) and any(not key.strip() for key in value):
        raise McpConfigError("required", "A name cannot be empty", path)


# Reject entries the selected transport would ignore or could not open.
def validate_mcp_document(data: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        raise McpConfigError("expectedObject", "Root value must be a JSON object")
    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        raise McpConfigError("expectedObject", "'mcpServers' must be an object", ("mcpServers",))

    for key, entry in servers.items():
        path = ("mcpServers", key)
        if not key.strip():
            raise McpConfigError("required", "The server name cannot be empty", (*path, "name"))
        if not isinstance(entry, dict):
            raise McpConfigError("expectedObject", "Expected a server object", path)

        # Accept the legacy use of null for an unset optional field.
        command = entry.get("command")
        url = entry.get("url")
        if (command is None) == (url is None):
            raise McpConfigError("pickTransport", "Specify exactly one of 'command' or 'url'", path)
        required_field, required_value = ("command", command) if command is not None else ("url", url)
        if not isinstance(required_value, str) or not required_value.strip() or "\0" in required_value:
            raise McpConfigError("required", "Expected a non-empty string", (*path, required_field))

        foreign_fields = HTTP_FIELDS if command is not None else STDIO_FIELDS
        for field in foreign_fields:
            if entry.get(field) is not None:
                raise McpConfigError("wrongTransport", "Field belongs to the other transport", (*path, field))

        if url is not None:
            if not _is_http_endpoint(url):
                raise McpConfigError("invalidUrl", "Enter an absolute HTTP or HTTPS URL", (*path, "url"))
            _validate_string_map(entry.get("headers"), (*path, "headers"))
            continue

        args = entry.get("args")
        if args is not None and (not isinstance(args, list) or any(not isinstance(arg, str) for arg in args)):
            raise McpConfigError("expectedList", "Expected an array of strings", (*path, "args"))
        cwd = entry.get("cwd")
        if cwd is not None and (not isinstance(cwd, str) or not cwd.strip() or "\0" in cwd):
            raise McpConfigError("required", "Expected a non-empty string", (*path, "cwd"))
        _validate_string_map(entry.get("env"), (*path, "env"))


# Give the form ordered, editable fields while keeping extension data in the source text.
def _editor_servers(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"name": name, "config": {field: entry[field] for field in EDITABLE_FIELDS if field in entry}}
        for name, entry in data["mcpServers"].items()
    ]


# Apply form edits to the source document without sending unknown fields through the browser's JSON parser.
def _apply_editor_servers(data: dict[str, Any], rows: list) -> None:
    original = data["mcpServers"]
    updated = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("config"), dict):
            raise ValueError("Expected a list of server edits")
        name, source = row.get("name"), row.get("source")
        if not isinstance(name, str) or source is not None and (
            not isinstance(source, str) or source not in original
        ):
            raise ValueError("Invalid server name or source")
        if name in updated:
            raise McpConfigError("duplicateKey", f"Duplicate server {name!r}", ("mcpServers", name, "name"))
        config = {key: value for key, value in row["config"].items() if key in EDITABLE_FIELDS}
        updated[name] = {
            field: value for field, value in original.get(source, {}).items()
            if field not in EDITABLE_FIELDS or field in config
        }
        updated[name].update(config)
    data["mcpServers"] = updated
    validate_mcp_document(data)


# Read or preview the current draft. Only form edits need to regenerate the source text here.
def prepare_editor_document(text: str, rows: list | None = None) -> dict[str, Any]:
    data = _parse_editor_document(text)
    if rows is not None:
        _apply_editor_servers(data, rows)
        text = _format_document(data)
    return {"content": text, "servers": _editor_servers(data)}


# Format ordered JSON consistently for both the form preview and the file on disk.
def _format_document(data: dict[str, Any]) -> str:
    try:
        text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        text.encode("utf-8")
        return text
    except UnicodeError as exc:
        raise McpConfigError("invalidJson", "The JSON contains an invalid Unicode escape") from exc
    except ValueError as exc:
        raise McpConfigError("invalidJson", "The JSON contains an out-of-range number") from exc


# Validate JSON and atomically write mcp.json.
def save_raw_text(text: str, rows: list | None = None) -> dict[str, Any]:
    data = _parse_editor_document(text)
    if rows is not None:
        _apply_editor_servers(data, rows)

    # Write the normalized JSON to a temporary file in the same folder and replace mcp.json with it,
    # so readers never see a half-written file.
    ensure_default_mcp_json()
    normalized = _format_document(data)

    fd, tmp_path = tempfile.mkstemp(prefix="mcp_", suffix=".json", dir=str(MCP_DIR))
    try:
        import os

        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(normalized)
        Path(tmp_path).replace(MCP_JSON_PATH)
    except Exception:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except OSError:
            # The leftover temporary file is harmless; the original write error is re-raised below.
            pass
        raise
    return {"content": normalized, "servers": _editor_servers(data)}
