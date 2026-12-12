# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any

from Settings.proxy_policy import urlopen_with_loopback_bypass


# Resolve the ASLM host module interop base URL from the environment.
def _base_url() -> str:
    url = (os.environ.get("ASLM_MODULE_INTEROP_BASE_URL") or "").strip()
    if not url:
        raise RuntimeError(
            "ASLM_MODULE_INTEROP_BASE_URL is not set. "
            "The host starts this service automatically; ensure moduleInterop.client is enabled in the module manifest."
        )
    return url.rstrip("/") + "/"


# Fetch installed and running modules from GET /v1/registry.
def get_registry() -> dict[str, Any]:
    req = urllib.request.Request(_base_url() + "v1/registry", method="GET")
    with urlopen_with_loopback_bypass(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


# Ask ASLM to start the given module ids via POST /v1/modules/start.
def request_start(*, caller_module_id: str, module_ids: list[str]) -> dict[str, Any]:
    body = json.dumps(
        {"callerModuleId": caller_module_id, "moduleIds": list(module_ids)},
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        _base_url() + "v1/modules/start",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    try:
        with urlopen_with_loopback_bypass(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as ex:
        payload = ex.read().decode("utf-8", errors="replace")
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            raise RuntimeError(f"HTTP {ex.code}: {payload}") from ex


# Return whether this run has a credential for publishing an inventory.
def can_report_download_inventory() -> bool:
    return bool(os.environ.get("ASLM_DOWNLOAD_INVENTORY_TOKEN") and os.environ.get("ASLM_MODULE_INTEROP_BASE_URL"))


# Report the successful scan to ASLM and let the host compute additions and removals.
def report_download_inventory(
    categories: dict[str, list[str]], observed_at: datetime, notification_title: str, *, refresh_catalog: bool,
) -> None:
    body = json.dumps({
        "categories": categories,
        "observedAtUtc": observed_at.isoformat(),
        "complete": True,
        "refreshCatalog": refresh_catalog,
        "notificationTitle": notification_title,
    }, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        _base_url() + "v1/downloads/inventory",
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "X-ASLM-Download-Inventory": os.environ["ASLM_DOWNLOAD_INVENTORY_TOKEN"],
        },
    )
    with urlopen_with_loopback_bypass(request, timeout=5) as response:
        response.read()
