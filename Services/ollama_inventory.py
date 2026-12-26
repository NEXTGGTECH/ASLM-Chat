# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import os
import re
import time
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Event, Lock
from urllib.error import URLError

import requests

from Settings import settings

MODEL_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,79}")
MODEL_BLOB = re.compile(r'^FROM\s+.*[/\\]blobs[/\\]sha256[-:]([a-f0-9]{64})"?$', re.IGNORECASE | re.MULTILINE)
HF_HOSTS = {"hf.co", "huggingface.co"}
OLLAMA_HOSTS = {"registry.ollama.ai", "ollama.com"}
REQUEST_TIMEOUT = (0.35, 2.0)
POLL_INTERVAL_SECONDS = 20
MODEL_LIST_TTL_SECONDS = 5.0
MAX_VARIANT_SIZE = (1 << 63) - 1

# Share successful catalog reads and concurrent requests for the same port and models directory.
_catalog_lock = Lock()
_catalog_snapshot: tuple[tuple[int, str], float, list[dict]] | None = None
_catalog_requests: dict[tuple[int, str], Future[list[dict]]] = {}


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


# Scope catalog data to the same loopback listener and models folder used for the launch.
def model_directory() -> str:
    configured = settings.get("ollama-service_models") or "~/.ollama/models"
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(configured))))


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


# Read the full catalog for chat and let simultaneous readers share one Ollama request.
def read_model_entries(*, refresh: bool = False) -> list[dict]:
    global _catalog_snapshot

    scope = (_runtime_port(), model_directory())
    with _catalog_lock:
        request = _catalog_requests.get(scope)
        cached = _catalog_snapshot
        if (request is None and not refresh and cached and cached[0] == scope
                and time.monotonic() - cached[1] < MODEL_LIST_TTL_SECONDS):
            return deepcopy(cached[2])
        fetch = request is None
        if fetch:
            request = _catalog_requests[scope] = Future()

    if not fetch:
        return deepcopy(request.result())

    # Track empty successes too. A failed or superseded read must not look like an empty catalog.
    try:
        entries = _request(scope[0], "tags").get("models")
        if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
            raise ValueError("Ollama did not return a model list")
        if scope != (_runtime_port(), model_directory()):
            raise ValueError("Ollama catalog changed while reading models")
        snapshot = deepcopy(entries)
    except Exception as exc:
        with _catalog_lock:
            if _catalog_snapshot and _catalog_snapshot[0] == scope:
                _catalog_snapshot = None
        request.set_exception(exc)
        raise
    else:
        with _catalog_lock:
            _catalog_snapshot = (scope, time.monotonic(), snapshot)
        request.set_result(snapshot)
        return entries
    finally:
        with _catalog_lock:
            del _catalog_requests[scope]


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


# Project raw Ollama entries into the downloaded-model catalog.
def _local_models(entries: list[dict]) -> tuple[LocalModel, ...]:
    models = {}
    for entry in entries:
        model = _parse_model(entry)
        if model is not None:
            models.setdefault(model.reference.casefold(), model)
    return tuple(models.values())


# Read the current model inventory for the downloads bridge from the active Ollama instance.
def list_models() -> tuple[LocalModel, ...]:
    return _local_models(read_model_entries(refresh=True))


# Read the digest of a local GGUF using Ollama's generated Modelfile.
def gguf_digest(model: LocalModel) -> str:
    payload = _request(_runtime_port(), "show", model=model.reference)
    modelfile = payload.get("modelfile")
    match = MODEL_BLOB.search(modelfile) if isinstance(modelfile, str) else None
    return match.group(1).lower() if match else ""


# Warm the chat catalog and periodically publish a live inventory to ASLM.
def watch_models(stop: Event) -> None:
    from Services.aslm_interop_client import can_report_download_inventory, report_download_inventory

    publish_inventory = can_report_download_inventory()
    next_report = 0.0
    refresh_catalog = True
    retry_delay = 0.25
    while not stop.is_set():
        if not settings.get("ollama-service", False):
            stop.wait(MODEL_LIST_TTL_SECONDS)
            continue

        observed_at = datetime.now(timezone.utc)
        report_due = publish_inventory and time.monotonic() >= next_report
        try:
            entries = read_model_entries(refresh=report_due)
        except (requests.RequestException, ValueError):
            # Wake promptly during startup while keeping retries bounded when Ollama is offline.
            refresh_catalog = True
            stop.wait(retry_delay)
            retry_delay = min(retry_delay * 2, MODEL_LIST_TTL_SECONDS)
            continue

        if report_due:
            # Give the first selector read a usable snapshot before importing the bridge.
            from Apps.UI.locale_catalog import translate
            from Services.downloads_bridge import inventory_resources

            next_report = time.monotonic() + POLL_INTERVAL_SECONDS
            try:
                categories = inventory_resources(_local_models(entries))
                title = translate("downloadsBridge.inventorySynchronized")
                report_download_inventory(categories, observed_at, title, refresh_catalog=refresh_catalog)
                refresh_catalog = False
            except (requests.RequestException, ValueError, URLError, TimeoutError):
                # The next report also replaces any catalog reply cached during the outage.
                refresh_catalog = True

        retry_delay = 0.25
        stop.wait(MODEL_LIST_TTL_SECONDS)
