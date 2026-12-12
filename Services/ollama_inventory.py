# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Event
from urllib.error import URLError

import requests

from Settings import settings

MODEL_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,79}")
MODEL_BLOB = re.compile(r'^FROM\s+.*[/\\]blobs[/\\]sha256[-:]([a-f0-9]{64})"?$', re.IGNORECASE | re.MULTILINE)
HF_HOSTS = {"hf.co", "huggingface.co"}
OLLAMA_HOSTS = {"registry.ollama.ai", "ollama.com"}
REQUEST_TIMEOUT = (0.35, 2.0)
POLL_INTERVAL_SECONDS = 20
MAX_VARIANT_SIZE = (1 << 63) - 1


# A model tag reported by the active Ollama instance and its catalog identity.
@dataclass(frozen=True)
class LocalModel:
    reference: str
    provider: str
    family: str
    tag: str
    size: int
    capabilities: tuple[str, ...]


# Read the configured loopback port used by the managed Ollama service.
def _runtime_port() -> int:
    try:
        port = int(settings.get("ollama-service_port"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid Ollama runtime port") from exc
    if not 1 <= port <= 65535:
        raise ValueError("Invalid Ollama runtime port")
    return port


# Query the active runtime without using a system proxy or following redirects.
def _request(port: int, endpoint: str, *, model: str | None = None) -> dict:
    with requests.Session() as session:
        session.trust_env = False
        url = f"http://127.0.0.1:{port}/api/{endpoint}"
        if model is None:
            response = session.get(url, timeout=REQUEST_TIMEOUT, allow_redirects=False)
        else:
            response = session.post(url, json={"model": model}, timeout=REQUEST_TIMEOUT, allow_redirects=False)
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError("Unexpected response from Ollama")
        payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Invalid response from Ollama")
    return payload


# Split registry, family and tag without equating a Hugging Face alias with another local tag.
def _parse_model(entry: dict) -> LocalModel | None:
    raw_reference = entry.get("name") or entry.get("model")
    if not isinstance(raw_reference, str) or not raw_reference.strip():
        raise ValueError("Ollama returned a model without a name")
    reference = raw_reference.strip()
    if entry.get("remote_model") or entry.get("remote_host"):
        return None

    # Ollama omits the public registry and the default library namespace from short names.
    *prefix, last = reference.split("/")
    tag_name, _, tag = last.partition(":")
    tag = tag or "latest"
    host = prefix[0].lower() if prefix else ""
    provider = "hf" if host in HF_HOSTS else "ollama"
    if host in HF_HOSTS | OLLAMA_HOSTS:
        prefix = prefix[1:]
    if len(prefix) > 1 or (provider == "hf" and not prefix):
        return None
    if provider == "ollama" and prefix and prefix[0] == "library":
        prefix = []
    if not all(MODEL_COMPONENT.fullmatch(part) for part in [*prefix, tag_name, tag]):
        return None

    size = entry.get("size")
    if type(size) is not int or not 0 < size <= MAX_VARIANT_SIZE:
        size = 0
    # Older versions mark cloud-only tags by their suffix and omit the local weight format.
    details = entry.get("details")
    cloud_tag = tag.lower() == "cloud" or tag.lower().endswith("-cloud")
    if cloud_tag and isinstance(details, dict) and not details.get("format"):
        return None
    capabilities = entry.get("capabilities")
    return LocalModel(
        reference=reference,
        provider=provider,
        family="/".join([*prefix, tag_name]),
        tag=tag,
        size=size,
        capabilities=tuple(value for value in capabilities if isinstance(value, str))
        if isinstance(capabilities, list) else (),
    )


# Read the current model inventory from Ollama. A failed request is distinct from an empty directory.
def list_models() -> tuple[LocalModel, ...]:
    entries = _request(_runtime_port(), "tags").get("models")
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("Ollama did not return a model list")
    models = {}
    for entry in entries:
        model = _parse_model(entry)
        if model is not None:
            models.setdefault(model.reference.casefold(), model)
    return tuple(models.values())


# Read the digest of a local GGUF using Ollama's generated Modelfile.
def gguf_digest(model: LocalModel) -> str:
    payload = _request(_runtime_port(), "show", model=model.reference)
    modelfile = payload.get("modelfile")
    match = MODEL_BLOB.search(modelfile) if isinstance(modelfile, str) else None
    return match.group(1).lower() if match else ""


# Publish a complete snapshot after each successful scan so ASLM can also recover its persisted state.
def watch_models(stop: Event) -> None:
    from Apps.UI.locale_catalog import translate
    from Services.aslm_interop_client import can_report_download_inventory, report_download_inventory
    from Services.downloads_bridge import inventory_resources

    if not can_report_download_inventory():
        return
    refresh_catalog = True
    while not stop.is_set():
        try:
            if settings.get("ollama-service", False):
                observed_at = datetime.now(timezone.utc)
                categories = inventory_resources(list_models())
                title = translate("downloadsBridge.inventorySynchronized")
                report_download_inventory(categories, observed_at, title, refresh_catalog=refresh_catalog)
                refresh_catalog = False
        except (requests.RequestException, ValueError, URLError, TimeoutError):
            # The next successful scan also replaces any catalog reply cached during the outage.
            refresh_catalog = True
        stop.wait(POLL_INTERVAL_SECONDS)
