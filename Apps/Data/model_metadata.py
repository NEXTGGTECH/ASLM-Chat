# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

from typing import Any

from django.db import transaction

from Apps.Data.models import ModelMetadata
from Settings import settings

# Metadata fields a user may supply for one model, with the value kind each field accepts. Only these
# fields are stored, so a request cannot inject arbitrary keys into the model info payload.
MODEL_METADATA_FIELDS: dict[str, str] = {
    "context_length": "int",
    "output_token_limit": "int",
    "supports_vision": "bool",
    "supports_audio_input": "bool",
    "supports_video_input": "bool",
    "supports_tool_calling": "bool",
    "supports_thinking": "bool",
    "supports_think_level": "bool",
    "think_param_name": "str",
    "think_level_param_name": "str",
    "think_level_options": "list",
}


# Endpoint scope

# Return the endpoint that scopes one engine's metadata: empty for the locally managed Ollama service,
# the effective engine URL without a trailing slash for every other engine.
def _endpoint_scope(engine: str) -> str:
    if settings.is_ollama_engine(engine):
        return ""
    return str(settings.get_engine_url(engine) or "").strip().rstrip("/")


# Value normalization

# Convert a scalar into a positive integer, or return None for booleans and values that are not numbers.
def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


# Return the distinct non-empty strings of a list value in their original order.
def _unique_strings(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    items: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text and text not in items:
            items.append(text)
    return items


# Return the stored form of one metadata config: known fields only, each coerced to its declared kind.
# An explicit False is kept because disabling a capability is a meaningful user choice.
def normalize_metadata_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict):
        return {}

    normalized: dict[str, Any] = {}
    for key, kind in MODEL_METADATA_FIELDS.items():
        if key not in config:
            continue
        value = config[key]
        if kind == "int":
            number = _positive_int(value)
            if number is not None:
                normalized[key] = number
        elif kind == "bool":
            if isinstance(value, bool):
                normalized[key] = value
        elif kind == "str":
            text = str(value or "").strip()
            if text:
                normalized[key] = text
        elif kind == "list":
            items = _unique_strings(value)
            if items:
                normalized[key] = items
    return normalized


# Records

# Return the normalized engine id and model name of one metadata record, or None when either is empty.
def _record_identity(engine: str, model_name: str) -> tuple[str, str] | None:
    normalized_engine = settings.normalize_engine_name(engine)
    normalized_model = str(model_name or "").strip()
    if normalized_engine not in settings.ENGINE_IDS or not normalized_model:
        return None
    return normalized_engine, normalized_model


# Return the user-supplied metadata of one model on the current endpoint, or an empty dict when none
# was saved.
def get_metadata(engine: str, model_name: str) -> dict[str, Any]:
    identity = _record_identity(engine, model_name)
    if identity is None:
        return {}
    normalized_engine, normalized_model = identity
    record = ModelMetadata.objects.filter(
        engine=normalized_engine,
        endpoint_url=_endpoint_scope(normalized_engine),
        model_name=normalized_model,
    ).first()
    if record is None:
        return {}
    return normalize_metadata_config(record.config)


# Save the user-supplied metadata of one model on the current endpoint and return the stored config.
# An empty config removes the record, so the engine values apply again.
def save_metadata(engine: str, model_name: str, config: Any) -> dict[str, Any]:
    identity = _record_identity(engine, model_name)
    if identity is None:
        return {}
    normalized_engine, normalized_model = identity
    normalized = normalize_metadata_config(config)
    endpoint = _endpoint_scope(normalized_engine)
    if not normalized:
        clear_metadata(normalized_engine, normalized_model)
        return {}

    with transaction.atomic():
        ModelMetadata.objects.update_or_create(
            engine=normalized_engine,
            endpoint_url=endpoint,
            model_name=normalized_model,
            defaults={"config": normalized},
        )
    return normalized


# Remove the user-supplied metadata of one model on the current endpoint. Return whether a record was
# deleted.
def clear_metadata(engine: str, model_name: str) -> bool:
    identity = _record_identity(engine, model_name)
    if identity is None:
        return False
    normalized_engine, normalized_model = identity
    deleted, _ = ModelMetadata.objects.filter(
        engine=normalized_engine,
        endpoint_url=_endpoint_scope(normalized_engine),
        model_name=normalized_model,
    ).delete()
    return bool(deleted)
