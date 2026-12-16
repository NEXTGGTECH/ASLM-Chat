# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import control as research_control
from .orchestrator import run_deep_research_v2


# Runtime metadata and per-session event log paths.
RUNTIME_METADATA_FILE = Path(__file__).resolve().parents[2] / "Tools" / "model_runtime_metadata.json"
LOGS_DIR = research_control.CONTROL_ROOT / "logs"


# Runtime model

# Read the shared runtime model metadata JSON object. Raise RuntimeError when the file is
# unreadable, malformed or not a JSON object.
def _read_runtime_metadata(metadata_path: Path = RUNTIME_METADATA_FILE) -> dict[str, Any]:
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read runtime model metadata: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Runtime model metadata must contain a JSON object.")
    return payload


# Resolve the caller's current model and enrich it from the shared runtime JSON. The caller's
# engine and model win over the active ones in the metadata. Return the engine, model,
# capabilities, limits and where the choice came from. Raise RuntimeError when no model is
# available or the model does not support tool calling.
def resolve_runtime_model(
    context: Mapping[str, Any] | None,
    *,
    metadata_path: Path = RUNTIME_METADATA_FILE,
) -> dict[str, Any]:
    # Choose the engine and model: caller context first, then the active runtime model.
    metadata = _read_runtime_metadata(metadata_path)
    active = metadata.get("active") if isinstance(metadata.get("active"), dict) else {}
    caller = context if isinstance(context, Mapping) else {}
    engine = str(caller.get("engine") or active.get("engine") or "").strip()
    model = str(caller.get("model_name") or caller.get("model") or active.get("model") or "").strip()
    if not engine or not model:
        raise RuntimeError("No active engine/model is available for deep research.")

    # Find the model record by its engine:model key, else by scanning the records.
    models = metadata.get("models") if isinstance(metadata.get("models"), dict) else {}
    record = models.get(f"{engine}:{model}")
    if not isinstance(record, dict):
        record = next(
            (
                value
                for value in models.values()
                if isinstance(value, dict)
                and str(value.get("engine") or "").strip() == engine
                and str(value.get("model") or "").strip() == model
            ),
            {},
        )

    # Refuse a model that is known not to support tool calling.
    capabilities = record.get("capabilities") if isinstance(record.get("capabilities"), dict) else {}
    if capabilities.get("tools") is False:
        raise RuntimeError(f"The selected model '{model}' does not support tool calling.")

    return {
        "engine": engine,
        "model": model,
        "capabilities": dict(capabilities),
        "limits": dict(record.get("limits") or {}) if isinstance(record.get("limits"), dict) else {},
        "metadata_source": (
            "caller_context"
            if caller.get("engine") and (caller.get("model_name") or caller.get("model"))
            else "runtime_active"
        ),
    }


# Run settings

# Build the generation options: always streaming, plus high-level thinking when the model supports it.
def _generation_options(runtime: dict[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {"stream": True}
    capabilities = runtime.get("capabilities") if isinstance(runtime.get("capabilities"), dict) else {}
    if capabilities.get("thinking") is True:
        options.update({"think": True, "think_level": "high"})
    return options


# Entry point

# Run the deterministic v2 state machine with the caller's selected model. When the model cannot
# be resolved, mark the stored session as failed (if the arguments carry a session id) and
# re-raise the error.
def run_deep_research(
    arguments: Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
    *,
    metadata_path: Path = RUNTIME_METADATA_FILE,
    logs_dir: Path = LOGS_DIR,
) -> dict[str, Any]:
    try:
        runtime = resolve_runtime_model(context, metadata_path=metadata_path)
    except Exception as exc:
        # Record the failure in the session so the UI stops waiting, then re-raise.
        session_id = str(arguments.get("session_id") or "").strip()
        if session_id:
            try:
                research_control.update_state(
                    session_id,
                    status="failed",
                    phase="failed",
                    latest_action="The selected research model could not be initialized",
                    error=f"{type(exc).__name__}: {str(exc)[:300]}",
                    can_approve=False,
                    can_edit=False,
                    can_stop=False,
                )
            except (OSError, ValueError):
                # Recording the failure is best-effort; the original error is re-raised anyway.
                pass
        raise

    # Hand over to the orchestrator with the resolved model.
    generation_options = _generation_options(runtime)
    placement = (context or {}).get("ollama_placement_options")
    if runtime["engine"] in {"ollama", "ollama-service"} and isinstance(placement, dict) and placement:
        generation_options["options"] = placement
    return run_deep_research_v2(
        arguments,
        context,
        runtime=runtime,
        generation_options=generation_options,
        logs_dir=logs_dir,
    )
