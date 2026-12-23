# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import importlib
import pytest
from unittest.mock import Mock, patch
from django.test import SimpleTestCase
from API import openai as openai_api
from API.openai import _build_openai_request_options, generate as generate_openai, get_model_settings as get_openai_model_settings


pytestmark = [pytest.mark.unit]


# Keep literal inline reasoning tags visible while preserving real control blocks.
class ReasoningTextParserBoundaryTests(SimpleTestCase):
    # Adapter modules that each define their own _ReasoningTextParser; every test runs against all of them.
    PARSER_MODULES = ("API.openai", "API.lms", "API.google_genai")

    # Yield the module name and a fresh reasoning parser for every adapter module.
    def _parsers(self):
        for module_name in self.PARSER_MODULES:
            module = importlib.import_module(module_name)
            yield module_name, module._ReasoningTextParser()

    # Verify that a think tag quoted in the middle of a sentence is left in the visible text.
    def test_inline_quoted_reasoning_block_stays_visible(self):
        source = "The token <think>quoted text</think> stays visible."

        for module_name, parser in self._parsers():
            with self.subTest(module=module_name):
                thinking, visible = parser.feed(source)
                self.assertEqual(thinking, "")
                self.assertEqual(visible, source)

    # Verify that an inline think tag split across two stream chunks is still kept visible and produces no
    # thinking text.
    def test_inline_tag_boundary_survives_stream_chunking(self):
        for module_name, parser in self._parsers():
            with self.subTest(module=module_name):
                first_thinking, first_visible = parser.feed("The token <thi")
                second_thinking, second_visible = parser.feed("nk>quoted</think> stays visible.")
                self.assertEqual(first_thinking + second_thinking, "")
                self.assertEqual(
                    first_visible + second_visible,
                    "The token <think>quoted</think> stays visible.",
                )

    # Verify that a think block is parsed into thinking text when it follows a newline or a colon (optionally
    # followed by a quote) and is removed from the visible text.
    def test_reasoning_block_after_clear_separator_is_parsed(self):
        for module_name, parser in self._parsers():
            with self.subTest(module=module_name):
                source = "Preface:\n  <think>plan</think>Answer"
                thinking, visible = parser.feed(source)
                self.assertEqual(thinking, "plan")
                self.assertEqual(visible, "Preface:\n  Answer")

        for prefix in ("Preface: ", 'Preface: "'):
            for module_name, parser in self._parsers():
                with self.subTest(module=module_name, prefix=prefix):
                    thinking, visible = parser.feed(f"{prefix}<think>plan</think>Answer")
                    self.assertEqual(thinking, "plan")
                    self.assertEqual(visible, f"{prefix}Answer")

    # Verify that a think block at the very start of the response is parsed into thinking text.
    def test_reasoning_block_at_response_start_is_parsed(self):
        for module_name, parser in self._parsers():
            with self.subTest(module=module_name):
                thinking, visible = parser.feed("<think>plan</think>Answer")
                self.assertEqual(thinking, "plan")
                self.assertEqual(visible, "Answer")


# Ensure generic runtime options are safely mapped for OpenAI-compatible APIs.
class OpenAiOptionMappingTests(SimpleTestCase):
    # Verify that supported options are mapped to OpenAI names (num_predict to max_tokens, think_level to
    # reasoning_effort) and unsupported ones are kept in extra_body.
    def test_maps_supported_options_and_keeps_custom_values_in_extra_body(self):
        payload = _build_openai_request_options(
            {
                "temperature": 0.7,
                "num_predict": 256,
                "num_ctx": 4096,
                "top_k": 40,
            },
            think_level="high",
        )

        self.assertEqual(payload["temperature"], 0.7)
        self.assertEqual(payload["max_tokens"], 256)
        self.assertEqual(payload["reasoning_effort"], "high")
        self.assertEqual(payload["extra_body"]["num_ctx"], 4096)
        self.assertEqual(payload["extra_body"]["top_k"], 40)

    # Verify that top_logprobs is dropped unless logprobs output is enabled.
    def test_top_logprobs_requires_logprobs(self):
        disabled_payload = _build_openai_request_options({"top_logprobs": 5})
        enabled_payload = _build_openai_request_options({"logprobs": True, "top_logprobs": 5})

        self.assertNotIn("top_logprobs", disabled_payload)
        self.assertEqual(enabled_payload["top_logprobs"], 5)

    # Verify that the OpenAI client is created with the placeholder API key when no key is configured.
    @patch("openai.OpenAI")
    @patch("API.openai.settings.get_engine_url", return_value="http://127.0.0.1:1234/v1")
    @patch("API.openai.settings.get_openai_api_key", return_value="")
    def test_openai_client_uses_placeholder_api_key_when_not_configured(
        self,
        _mock_api_key,
        _mock_engine_url,
        mock_openai_client,
    ):
        from API.openai import _get_client

        mock_openai_client.return_value = Mock()
        _get_client()

        self.assertEqual(mock_openai_client.call_args.kwargs["api_key"], "not-needed")
        self.assertEqual(mock_openai_client.call_args.kwargs["default_headers"], {"Accept-Encoding": "identity"})


# Cover extended OpenAI-compatible capability parsing and reasoning output.
class OpenAiAdapterTests(SimpleTestCase):
    # Verify that OpenAI-compatible messages encode supported audio media as a native input_audio part.
    def test_openai_messages_include_audio_media_part(self):
        payload = openai_api._build_openai_messages(
            [
                {
                    "role": "user",
                    "content": "Transcribe",
                    "media": [
                        {
                            "kind": "audio",
                            "name": "voice.mp3",
                            "mime_type": "audio/mpeg",
                            "data": "ZmFrZQ==",
                        }
                    ],
                }
            ]
        )

        self.assertEqual(payload[0]["content"][1]["type"], "input_audio")
        self.assertEqual(payload[0]["content"][1]["input_audio"]["format"], "mp3")

    # Verify that get_model_settings reads tool, vision and reasoning capabilities, effort options, context length
    # and supported parameters from the listed and retrieved model payloads.
    @patch("API.openai._get_client")
    def test_get_model_settings_reads_openai_capabilities_and_reasoning(self, mock_get_client):
        # Arrange: a model list entry with capabilities and reasoning, and a retrieved model with parameters.
        client = Mock()
        client.models.list.return_value = Mock(
            data=[
                {
                    "id": "gpt-test",
                    "capabilities": {"tools": True, "vision": True},
                    "reasoning": {
                        "enabled": True,
                        "effort": {
                            "default": "high",
                            "options": ["low", "medium", "high"],
                        },
                    },
                    "context_length": 65536,
                }
            ]
        )
        client.models.retrieve.return_value = {
            "id": "gpt-test",
            "supported_parameters": {
                "tools": {"type": "array"},
                "tool_choice": {"type": "string"},
                "reasoning_effort": {"enum": ["low", "medium", "high"]},
            },
            "defaults": {"temperature": 0.2},
        }
        mock_get_client.return_value = client

        # Act: read the model settings.
        payload = get_openai_model_settings("gpt-test")

        # Assert: capabilities, reasoning effort options, defaults and limits come from the two payloads.
        self.assertTrue(payload["supports_tool_calling"])
        self.assertTrue(payload["supports_vision"])
        self.assertTrue(payload["supports_thinking"])
        self.assertTrue(payload["supports_think_toggle"])
        self.assertTrue(payload["supports_think_level"])
        self.assertTrue(payload["supports_files"])
        self.assertEqual(payload["think_level_param_name"], "reasoning_effort")
        self.assertEqual(payload["defaults"]["temperature"], 0.2)
        self.assertEqual(payload["defaults"]["reasoning_effort"], "high")
        self.assertEqual(payload["think_level_options"], ["low", "medium", "high"])
        self.assertEqual(payload["context_length"], 65536)
        self.assertIn("tool_choice", payload["supported_parameters"])

    # Verify that get_model_settings reads direct feature flags, input modalities and a supported_parameters list
    # of plain names; a bare reasoning flag with a reasoning_effort parameter gives a think level but no toggle.
    @patch("API.openai._get_client")
    def test_get_model_settings_reads_direct_feature_flags_and_scalar_supported_parameters(self, mock_get_client):
        # Arrange: a model list entry with plain boolean flags and modalities, and a parameter name list.
        client = Mock()
        client.models.list.return_value = Mock(
            data=[
                {
                    "id": "gpt-test",
                    "vision": True,
                    "tool_calling": True,
                    "reasoning": True,
                    "input_modalities": ["text", "image", "audio", "video"],
                }
            ]
        )
        client.models.retrieve.return_value = {
            "id": "gpt-test",
            "supported_parameters": ["temperature", "tools", "tool_choice", "reasoning_effort"],
        }
        mock_get_client.return_value = client

        # Act: read the model settings.
        payload = get_openai_model_settings("gpt-test")

        # Assert: the flags and modalities are mapped to the capability keys.
        self.assertTrue(payload["supports_tool_calling"])
        self.assertTrue(payload["supports_vision"])
        self.assertTrue(payload["supports_audio_input"])
        self.assertTrue(payload["supports_video_input"])
        self.assertTrue(payload["supports_thinking"])
        self.assertTrue(payload["supports_think_level"])
        self.assertFalse(payload["supports_think_toggle"])
        self.assertIn("reasoning_effort", payload["supported_parameters"])

    # Verify that a streamed response yields reasoning_content as thinking and regular content as visible text.
    @patch("API.openai._get_client")
    def test_generate_stream_parses_reasoning_and_visible_content(self, mock_get_client):
        client = Mock()
        client.chat.completions.create.return_value = [
            {"choices": [{"delta": {"reasoning_content": "Plan first."}}]},
            {"choices": [{"delta": {"content": "Final answer"}}]},
        ]
        mock_get_client.return_value = client

        chunks = list(
            generate_openai(
                "gpt-test",
                [{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )

        self.assertEqual(chunks[0]["message"]["thinking"], "Plan first.")
        self.assertEqual(chunks[0]["message"]["content"], "")
        self.assertEqual(chunks[1]["message"]["content"], "Final answer")

    # Verify that a streamed response with only plain content yields that content unchanged and never adds a
    # thinking field.
    @patch("API.openai._get_client")
    def test_generate_stream_does_not_duplicate_plain_content_into_thinking(self, mock_get_client):
        client = Mock()
        client.chat.completions.create.return_value = [
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {"content": " world"}}]},
        ]
        mock_get_client.return_value = client

        chunks = list(
            generate_openai(
                "gpt-test",
                [{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )

        self.assertEqual([chunk["message"]["content"] for chunk in chunks], ["Hello", " world"])
        self.assertTrue(all("thinking" not in chunk["message"] for chunk in chunks))

    # Verify that get_model_settings marks a minimal OpenAI-style model listing as incomplete instead of
    # inventing capabilities, context length or output limits, and does not send a generation request.
    @patch("API.openai._get_client")
    def test_get_model_settings_marks_minimal_listing_as_incomplete(self, mock_get_client):
        # Arrange: a standard /models entry with only identity fields, like minimal provider catalogs.
        client = Mock()
        client.models.list.return_value = Mock(
            data=[{"id": "minimal-model", "object": "model", "created": 1, "owned_by": "system"}]
        )
        client.models.retrieve.side_effect = Exception("404 Model not exist")
        mock_get_client.return_value = client

        # Act: read the model settings.
        payload = get_openai_model_settings("minimal-model")

        # Assert: no capability or limit is guessed and the metadata is marked incomplete.
        self.assertFalse(payload["metadata_complete"])
        self.assertEqual(payload["context_length"], 0)
        self.assertIsNone(payload["output_token_limit"])
        self.assertEqual(payload["runtime_limits"], {})
        self.assertFalse(payload["supports_tool_calling"])
        self.assertFalse(payload["supports_vision"])
        self.assertFalse(payload["supports_thinking"])
        self.assertFalse(payload["supports_think_level"])
        client.chat.completions.create.assert_not_called()

    # Verify that a vendor-neutral model payload exposes output limits, modalities, reasoning options and
    # metadata-driven object style for a parameter named reasoning.
    @patch("API.openai._get_client")
    def test_get_model_settings_reads_limits_modalities_and_object_reasoning(self, mock_get_client):
        client = Mock()
        client.models.list.return_value = Mock(
            data=[{
                "id": "vendor/model",
                "context_length": 1000000,
                "top_provider": {"max_completion_tokens": 262144},
                "architecture": {"modality": "text+image->text"},
                "supported_parameters": ["temperature", "reasoning", "max_tokens"],
            }]
        )
        client.models.retrieve.side_effect = Exception("404")
        mock_get_client.return_value = client

        payload = get_openai_model_settings("vendor/model")

        self.assertTrue(payload["metadata_complete"])
        self.assertEqual(payload["context_length"], 1000000)
        self.assertEqual(payload["output_token_limit"], 262144)
        self.assertEqual(payload["runtime_limits"]["output_token_limit"], 262144)
        self.assertTrue(payload["supports_vision"])
        self.assertTrue(payload["supports_thinking"])
        self.assertEqual(payload["think_param_name"], "reasoning")
        self.assertEqual(payload["think_request_style"], "object")

    # Verify that reasoning options for a flat provider stay flat while object style packages them into the
    # reasoning object expected by object-style providers.
    def test_reasoning_request_options_follow_detected_style(self):
        flat = _build_openai_request_options(
            {"max_completion_tokens": 1024},
            think_level="high",
            think_level_param_name="reasoning_effort",
            reasoning_style="flat",
        )
        self.assertEqual(flat["reasoning_effort"], "high")
        self.assertNotIn("extra_body", flat)

        obj = _build_openai_request_options(
            {"max_completion_tokens": 1024},
            think=True,
            think_param_name="reasoning",
            reasoning_style="object",
        )
        self.assertEqual(obj["max_completion_tokens"], 1024)
        self.assertEqual(obj["extra_body"]["reasoning"], {"enabled": True})

    # Verify that native token counting uses the OpenAI Responses input token count endpoint and closes
    # the client.
    @patch("API.openai._close_client")
    @patch("API.openai._get_client")
    def test_count_tokens_uses_responses_input_token_count(self, mock_get_client, mock_close_client):
        client = Mock()
        client.responses.input_tokens.count.return_value = {"input_tokens": 17}
        mock_get_client.return_value = client

        count = openai_api.count_tokens(
            "count-model",
            [{"role": "system", "content": "Rules"}, {"role": "user", "content": "Hello"}],
        )

        self.assertEqual(count, 17)
        mock_close_client.assert_called_once_with(client)

    # Verify that a transient counting failure leaves the native endpoint enabled for the next request.
    @patch("API.openai._close_client")
    @patch("API.openai._get_client")
    def test_count_tokens_keeps_probing_after_transient_failure(self, mock_get_client, _mock_close_client):
        client = Mock()
        client.responses.input_tokens.count.side_effect = [RuntimeError("timeout"), {"input_tokens": 21}]
        mock_get_client.return_value = client
        messages = [{"role": "user", "content": "Hello"}]

        self.assertIsNone(openai_api.count_tokens("retry-count-model", messages))
        self.assertEqual(openai_api.count_tokens("retry-count-model", messages), 21)

    # Verify that an unsupported counting request disables further probes for the endpoint and model.
    @patch("API.openai.settings.get_engine_url", return_value="http://127.0.0.1:65500/v1")
    @patch("API.openai._close_client")
    @patch("API.openai._get_client")
    def test_count_tokens_disables_probe_after_rejected_request(
        self, mock_get_client, _mock_close_client, _mock_engine_url,
    ):
        error = RuntimeError("unsupported endpoint")
        error.status_code = 400
        client = Mock()
        client.responses.input_tokens.count.side_effect = error
        mock_get_client.return_value = client
        probe_key = ("http://127.0.0.1:65500/v1", "rejected-count-model")
        self.addCleanup(openai_api._input_token_count_unavailable.discard, probe_key)
        messages = [{"role": "user", "content": "Hello"}]

        self.assertIsNone(openai_api.count_tokens("rejected-count-model", messages))
        self.assertIsNone(openai_api.count_tokens("rejected-count-model", messages))
        mock_get_client.assert_called_once()

    # Verify that a payload declaring several thinking parameter names resolves them in the declared
    # priority order, so the result never depends on set iteration order.
    @patch("API.openai._get_client")
    def test_get_model_settings_resolves_thinking_names_by_priority(self, mock_get_client):
        client = Mock()
        client.models.list.return_value = Mock(
            data=[{
                "id": "priority-model",
                "context_length": 32768,
                "supported_parameters": [
                    "think", "reasoning", "enable_thinking", "think_level", "reasoning_effort",
                ],
            }]
        )
        client.models.retrieve.side_effect = Exception("404")
        mock_get_client.return_value = client

        payload = get_openai_model_settings("priority-model")

        self.assertEqual(payload["think_param_name"], "enable_thinking")
        self.assertEqual(payload["think_level_param_name"], "reasoning_effort")
        self.assertEqual(payload["think_request_style"], "flat")
