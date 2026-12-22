# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import pytest
from django.test import SimpleTestCase
from Apps.API.views import (
    LLM_HISTORY_DEFAULT_TOKEN_BUDGET,
    LLM_SUMMARY_OUTPUT_TOKEN_LIMIT,
    _resolve_history_token_budget,
    _summary_output_options,
)


pytestmark = [pytest.mark.component]


# Cover the token budget that bounds chat history before context compression.
class ContextCompressionBudgetTests(SimpleTestCase):
    # Verify that a known context window becomes the history token budget when no output limit
    # reserves part of the window.
    def test_history_budget_uses_context_window_tokens(self):
        payload = {"context_length": 10000}

        self.assertEqual(
            _resolve_history_token_budget(payload, active_engine="lms", active_model="qwen3"),
            10000,
        )

    # Verify that a configured output limit is reserved from the context window but never reserves
    # more than half of the window.
    def test_history_budget_reserves_output_tokens(self):
        payload = {"context_length": 10000, "defaults": {"max_completion_tokens": 2000}}
        self.assertEqual(
            _resolve_history_token_budget(payload, active_engine="openai", active_model="gpt-test"),
            8000,
        )

        payload = {"context_length": 10000, "defaults": {"max_completion_tokens": 9000}}
        self.assertEqual(
            _resolve_history_token_budget(payload, active_engine="openai", active_model="gpt-test"),
            5000,
        )

    # Verify that an unknown context window uses the documented default token budget.
    def test_history_budget_falls_back_to_default_tokens(self):
        self.assertEqual(
            _resolve_history_token_budget({}, active_engine="lms", active_model="qwen3"),
            LLM_HISTORY_DEFAULT_TOKEN_BUDGET,
        )


# Cover the output option of the auxiliary compression summary request.
class SummaryOutputOptionTests(SimpleTestCase):
    # Verify that every engine receives the summary output cap under the parameter name it understands.
    def test_summary_output_option_uses_engine_parameter_name(self):
        cap = LLM_SUMMARY_OUTPUT_TOKEN_LIMIT

        self.assertEqual(_summary_output_options("ollama-service", {}), {"num_predict": cap})
        self.assertEqual(_summary_output_options("lms", {}), {"maxTokens": cap})
        self.assertEqual(_summary_output_options("google-genai", {}), {"max_output_tokens": cap})
        self.assertEqual(_summary_output_options("openai", {}), {"max_completion_tokens": cap})

    # Verify that a published model limit below the policy cap lowers the summary cap, and that a model
    # declaring only the older OpenAI output parameter receives that name.
    def test_summary_output_option_respects_model_limit_and_declared_name(self):
        self.assertEqual(
            _summary_output_options("ollama-service", {"output_token_limit": 2048}),
            {"num_predict": 2048},
        )
        self.assertEqual(
            _summary_output_options("openai", {"supported_parameters": ["temperature", "max_tokens"]}),
            {"max_tokens": LLM_SUMMARY_OUTPUT_TOKEN_LIMIT},
        )
