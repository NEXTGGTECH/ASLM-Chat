# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import pytest
from unittest.mock import patch
from django.test import TestCase
from django.urls import reverse
from Apps.API import views
from Apps.API.views import _build_model_info_payload, _clear_model_metadata_caches


pytestmark = [pytest.mark.component]


# Cover the model info payload cache.
class ModelInfoCacheTests(TestCase):
    # Clear the model metadata caches before each test.
    def setUp(self):
        super().setUp()
        _clear_model_metadata_caches()

    # Clear the model metadata caches again so no cached payload leaks into other tests.
    def tearDown(self):
        _clear_model_metadata_caches()
        super().tearDown()

    # Verify that a cached model info payload is returned as a detached copy: mutating the first result does
    # not change the second one, and the engine settings are loaded only once.
    @patch("Apps.API.views.llm_api.get_model_settings")
    def test_model_info_payload_cache_returns_detached_copies(self, mock_get_model_settings):
        mock_get_model_settings.return_value = {
            "context_length": 32768,
            "defaults": {"temperature": 0.7},
            "supports_tool_calling": False,
        }

        first_payload = _build_model_info_payload("openai", "gpt-test")
        first_payload["defaults"]["temperature"] = 99
        second_payload = _build_model_info_payload("openai", "gpt-test")

        self.assertEqual(second_payload["defaults"]["temperature"], 0.7)
        self.assertEqual(second_payload["context_length"], 32768)
        self.assertEqual(second_payload["engine_label"], "OpenAI-Compatible")
        mock_get_model_settings.assert_called_once_with("openai", "gpt-test")

    # Verify that a provisional capability response cannot delay discovery after the engine recovers.
    @patch("Apps.API.views.llm_api.get_model_settings", side_effect=[
        {"metadata_fallback": True},
        {"supports_tool_calling": True},
    ])
    def test_model_info_rechecks_provisional_capabilities(self, mock_get_model_settings):
        initial = _build_model_info_payload("lms", "test-model")
        self.assertTrue(initial["metadata_fallback"])
        self.assertFalse(initial["supports_tool_calling"])
        self.assertTrue(_build_model_info_payload("lms", "test-model")["supports_tool_calling"])
        self.assertTrue(_build_model_info_payload("lms", "test-model")["supports_tool_calling"])
        self.assertEqual(mock_get_model_settings.call_count, 2)

    # Verify that the UI can request tool-capable model settings while discovery is unavailable.
    @patch("Apps.API.views.settings.is_engine_enabled", return_value=True)
    @patch("API.mcp.list_server_catalog", side_effect=AssertionError("Model settings must not discover tools"))
    @patch("Apps.API.views.llm_api.get_model_settings", return_value={"capabilities": ["tools"]})
    def test_ui_can_load_model_info_without_discovering_tools(self, _model_settings, catalog, _engine):
        response = self.client.get(
            reverse("model_info_api"),
            {"engine": "ollama-service", "model": "test-model", "include_tools": "0"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["supports_tool_calling"])
        catalog.assert_not_called()

    # Verify that context polling skips an empty selection and reuses model info once it has loaded.
    @patch("Apps.API.views.settings.is_engine_enabled", return_value=True)
    @patch("Apps.API.views.llm_api.get_model_settings", return_value={"capabilities": ["completion"]})
    def test_context_usage_reuses_selected_model_metadata(self, model_settings, _enabled):
        usage = reverse("context_usage_api")
        with patch.object(views, "_get_remembered_active_model", return_value=""):
            self.assertEqual(self.client.get(usage, {"engine": "ollama-service"}).status_code, 200)
        model_settings.assert_not_called()

        query = {"engine": "ollama-service", "model": "probe", "include_tools": "0"}
        self.assertEqual(self.client.get(reverse("model_info_api"), query).status_code, 200)
        self.assertEqual(self.client.get(usage, query).status_code, 200)
        model_settings.assert_called_once_with("ollama-service", "probe")
