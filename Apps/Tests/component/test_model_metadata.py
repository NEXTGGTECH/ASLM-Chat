# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch
from django.test import TestCase
from django.urls import reverse
from Apps.API.views import (
    _apply_model_metadata_overrides,
    _build_model_info_payload,
    _clear_model_metadata_caches,
)
from Apps.Data import model_capabilities
from Apps.Data.model_metadata import clear_metadata, get_metadata, save_metadata


pytestmark = [pytest.mark.component]


# Cover storage and merging of user-supplied model metadata.
class ModelMetadataTests(TestCase):
    # Point the engine endpoint at a test URL and the capability cache at a temporary directory.
    def setUp(self):
        super().setUp()
        self.endpoint = "https://first.example/v1"
        url_patch = patch(
            "Apps.Data.model_metadata.settings.get_engine_url",
            side_effect=lambda engine: self.endpoint,
        )
        url_patch.start()
        self.addCleanup(url_patch.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        cache_patch = patch.object(model_capabilities, "CACHE_DIR", Path(temporary.name))
        cache_patch.start()
        self.addCleanup(cache_patch.stop)
        _clear_model_metadata_caches()
        self.addCleanup(_clear_model_metadata_caches)

    # Verify that saved metadata is scoped by engine, endpoint and model, and that clearing removes it.
    def test_metadata_is_scoped_by_engine_endpoint_and_model(self):
        saved = save_metadata("openai", "model-a", {"context_length": 100000})
        self.assertEqual(saved, {"context_length": 100000})
        self.assertEqual(get_metadata("openai", "model-a"), {"context_length": 100000})
        self.assertEqual(get_metadata("openai", "model-b"), {})
        self.assertEqual(get_metadata("lms", "model-a"), {})

        self.endpoint = "https://second.example/v1"
        self.assertEqual(get_metadata("openai", "model-a"), {})
        save_metadata("openai", "model-a", {"context_length": 8})
        self.assertEqual(get_metadata("openai", "model-a"), {"context_length": 8})

        self.assertTrue(clear_metadata("openai", "model-a"))
        self.assertEqual(get_metadata("openai", "model-a"), {})
        self.assertFalse(clear_metadata("openai", "model-a"))

    # Verify that the locally managed Ollama service keeps one metadata record per model regardless of
    # the address it currently runs on.
    def test_ollama_metadata_ignores_the_endpoint(self):
        save_metadata("ollama-service", "llama3", {"output_token_limit": 4096})
        self.endpoint = "http://127.0.0.1:49999"

        self.assertEqual(get_metadata("ollama-service", "llama3"), {"output_token_limit": 4096})

    # Verify that saving an empty config removes the record so the engine values apply again.
    def test_saving_empty_config_removes_the_record(self):
        save_metadata("openai", "model-a", {"context_length": 100000})

        self.assertEqual(save_metadata("openai", "model-a", {}), {})
        self.assertEqual(get_metadata("openai", "model-a"), {})

    # Verify that saved values fill the fields the engine left unknown while unset fields keep engine values,
    # and that the engine snapshot stays available beside the merged ones.
    def test_override_fills_missing_fields_and_keeps_engine_values(self):
        save_metadata(
            "openai",
            "minimal-model",
            {
                "context_length": 1000000,
                "output_token_limit": 262144,
                "supports_vision": True,
                "supports_thinking": True,
                "think_param_name": "enable_thinking",
            },
        )
        payload = {
            "context_length": 0,
            "output_token_limit": None,
            "metadata_complete": False,
            "supports_vision": False,
            "supports_tool_calling": False,
            "supports_thinking": False,
            "supports_think_toggle": False,
            "supports_files": True,
            "supported_parameters": ["temperature"],
            "runtime_limits": {},
            "capabilities": ["files"],
            "think_param_name": "think",
        }

        merged = _apply_model_metadata_overrides("openai", "minimal-model", payload)

        self.assertEqual(merged["context_length"], 1000000)
        self.assertEqual(merged["output_token_limit"], 262144)
        self.assertEqual(merged["runtime_limits"]["output_token_limit"], 262144)
        self.assertTrue(merged["supports_vision"])
        self.assertTrue(merged["metadata_complete"])
        self.assertTrue(merged["metadata_override"])
        self.assertTrue(merged["supports_think_toggle"])
        self.assertEqual(merged["think_param_name"], "enable_thinking")
        self.assertEqual(merged["think_request_style"], "flat")
        self.assertIn("enable_thinking", merged["supported_parameters"])
        self.assertIn("vision", merged["capabilities"])
        self.assertEqual(merged["engine_metadata"]["context_length"], 0)
        self.assertIsNone(merged["engine_metadata"]["output_token_limit"])
        self.assertEqual(payload["context_length"], 0)

    # Verify that thinking without levels gets a working off switch, while disabling thinking also
    # clears its level and toggle capabilities.
    def test_thinking_override_keeps_toggle_and_level_flags_consistent(self):
        payload = {
            "supports_thinking": True,
            "supports_think_toggle": True,
            "supports_think_level": True,
            "think_param_name": "reasoning",
            "supported_parameters": ["reasoning", "reasoning_effort"],
        }
        save_metadata("openai", "reasoning-model", {"supports_thinking": True, "supports_think_level": False})
        without_levels = _apply_model_metadata_overrides("openai", "reasoning-model", payload)
        self.assertTrue(without_levels["supports_think_toggle"])
        self.assertFalse(without_levels["supports_think_level"])

        save_metadata("openai", "reasoning-model", {"supports_thinking": False})
        disabled = _apply_model_metadata_overrides("openai", "reasoning-model", payload)
        self.assertFalse(disabled["supports_think_toggle"])
        self.assertFalse(disabled["supports_think_level"])

    # Verify that a model without saved metadata keeps the payload the engine returned.
    def test_payload_without_override_is_returned_unchanged(self):
        payload = {"context_length": 0, "supports_vision": False}

        self.assertIs(_apply_model_metadata_overrides("openai", "no-override", payload), payload)

    # Verify that saved overrides still complete a fallback payload when the engine metadata request fails.
    @patch("Apps.API.views.llm_api.get_model_settings", side_effect=RuntimeError("metadata unavailable"))
    def test_fallback_payload_keeps_saved_metadata_overrides(self, _mock_settings):
        save_metadata("openai", "offline-model", {"context_length": 131072, "supports_vision": True})

        payload = _build_model_info_payload("openai", "offline-model", allow_fallback=True)

        self.assertTrue(payload["metadata_fallback"])
        self.assertTrue(payload["metadata_complete"])
        self.assertEqual(payload["context_length"], 131072)
        self.assertTrue(payload["supports_vision"])
        self.assertEqual(payload["engine_metadata"]["context_length"], 0)


# Cover the model metadata API used by the editor.
class ModelMetadataApiTests(TestCase):
    # Point the endpoint at a test URL and enable the engine for request resolution.
    def setUp(self):
        super().setUp()
        url_patch = patch(
            "Apps.Data.model_metadata.settings.get_engine_url",
            side_effect=lambda engine: "https://first.example/v1",
        )
        url_patch.start()
        self.addCleanup(url_patch.stop)
        enabled_patch = patch.object(model_capabilities.settings, "is_engine_enabled", return_value=True)
        enabled_patch.start()
        self.addCleanup(enabled_patch.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        cache_patch = patch.object(model_capabilities, "CACHE_DIR", Path(temporary.name))
        cache_patch.start()
        self.addCleanup(cache_patch.stop)
        _clear_model_metadata_caches()
        self.addCleanup(_clear_model_metadata_caches)
        self.url = reverse("model_metadata_api")

    # Verify that the API saves only known fields, reads them back and clears them on delete.
    def test_api_saves_reads_and_clears_metadata(self):
        saved = self.client.post(
            self.url,
            data=json.dumps(
                {"engine": "openai", "model": "model-a", "metadata": {"context_length": 100000, "unknown": 5}}
            ),
            content_type="application/json",
        )
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(saved.json()["metadata"], {"context_length": 100000})

        read = self.client.get(self.url, {"engine": "openai", "model": "model-a"})
        self.assertEqual(read.status_code, 200)
        self.assertEqual(read.json()["metadata"], {"context_length": 100000})

        cleared = self.client.delete(f"{self.url}?engine=openai&model=model-a")
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.json()["metadata"], {})
        self.assertEqual(
            self.client.get(self.url, {"engine": "openai", "model": "model-a"}).json()["metadata"],
            {},
        )

    # Verify that invalid requests are rejected: a missing model, a malformed body and a wrong method.
    def test_api_rejects_invalid_requests(self):
        self.assertEqual(self.client.get(self.url, {"engine": "openai"}).status_code, 400)
        self.assertEqual(
            self.client.post(self.url, data="[broken", content_type="application/json").status_code,
            400,
        )
        self.assertEqual(self.client.put(self.url).status_code, 405)

    # Verify that saving metadata drops the cached model info so the next read returns the saved values.
    @patch(
        "Apps.API.views.llm_api.get_model_settings",
        return_value={"context_length": 0, "supports_vision": False},
    )
    def test_saving_metadata_refreshes_cached_model_info(self, _mock_settings):
        before = _build_model_info_payload("openai", "cached-model")
        self.assertEqual(before["context_length"], 0)

        response = self.client.post(
            self.url,
            data=json.dumps(
                {"engine": "openai", "model": "cached-model", "metadata": {"context_length": 131072}}
            ),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)

        after = _build_model_info_payload("openai", "cached-model")
        self.assertEqual(after["context_length"], 131072)
        self.assertEqual(after["engine_metadata"]["context_length"], 0)