# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

from unittest.mock import patch

import pytest
from django.test import SimpleTestCase

from API import token_counting


pytestmark = [pytest.mark.unit]


# Cover native token counting dispatch, caching and the neutral fallback.
class TokenCountingTests(SimpleTestCase):
    # Clear the token-count cache before and after each test so cached counts do not leak.
    def setUp(self):
        super().setUp()
        token_counting.clear_token_count_cache()

    def tearDown(self):
        token_counting.clear_token_count_cache()
        super().tearDown()

    # Verify that an enabled engine's native counter result is returned as an exact count and cached.
    @patch("API.llm_api.count_tokens", return_value=42)
    @patch("API.token_counting.settings.is_engine_enabled", return_value=True)
    def test_uses_native_counter_and_caches_result(self, _enabled, mock_count):
        messages = [{"role": "user", "content": "Hello"}]

        first = token_counting.count_prompt_tokens("openai", "test-model", messages)
        second = token_counting.count_prompt_tokens("openai", "test-model", messages)

        self.assertEqual(first.tokens, 42)
        self.assertEqual(first.source, "native")
        self.assertTrue(first.exact)
        self.assertEqual(second, first)
        mock_count.assert_called_once()

    # Verify that the neutral fallback is used and marked as estimated when no native counter is available.
    @patch("API.llm_api.count_tokens", return_value=None)
    @patch("API.token_counting.settings.is_engine_enabled", return_value=True)
    def test_falls_back_to_neutral_estimate(self, _enabled, _mock_count):
        result = token_counting.count_prompt_tokens(
            "openai",
            "test-model",
            [{"role": "user", "content": "x" * 300}],
        )

        self.assertEqual(result.tokens, 100)
        self.assertEqual(result.source, "estimated")
        self.assertFalse(result.exact)

    # Verify that an empty prompt counts as zero without calling any engine counter.
    @patch("API.llm_api.count_tokens")
    def test_empty_prompt_gives_zero(self, mock_count):
        result = token_counting.count_prompt_tokens("openai", "test-model", [])

        self.assertEqual(result.tokens, 0)
        self.assertTrue(result.exact)
        mock_count.assert_not_called()

    # Verify that disabling native counting returns the local estimate without calling the engine.
    @patch("API.llm_api.count_tokens")
    @patch("API.token_counting.settings.is_engine_enabled", return_value=True)
    def test_allow_native_false_uses_local_estimate(self, _enabled, mock_count):
        messages = [{"role": "user", "content": "x" * 300}]

        result = token_counting.count_prompt_tokens(
            "openai",
            "test-model",
            messages,
            allow_native=False,
        )

        self.assertEqual(result.tokens, 100)
        self.assertEqual(result.source, "estimated")
        self.assertFalse(result.exact)
        mock_count.assert_not_called()
