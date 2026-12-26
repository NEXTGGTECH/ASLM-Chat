# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import pytest
from django.test import SimpleTestCase
from Apps.Data.model_metadata import normalize_metadata_config


pytestmark = [pytest.mark.unit]


# Cover the stored form of user-supplied model metadata.
class ModelMetadataNormalizationTests(SimpleTestCase):
    # Verify that known fields keep their declared kinds, explicit False is preserved, and unknown,
    # obsolete or invalid values are dropped instead of reaching the model info payload.
    def test_normalize_keeps_known_fields_and_drops_invalid_values(self):
        normalized = normalize_metadata_config(
            {
                "context_length": "131072",
                "output_token_limit": 0,
                "supports_vision": True,
                "supports_tool_calling": False,
                "supports_thinking": "yes",
                "supports_think_toggle": True,
                "think_param_name": "  enable_thinking ",
                "think_level_param_name": "",
                "think_level_options": ["low", "high", "low", "", 7],
                "unknown_field": 1,
            }
        )

        self.assertEqual(
            normalized,
            {
                "context_length": 131072,
                "supports_vision": True,
                "supports_tool_calling": False,
                "think_param_name": "enable_thinking",
                "think_level_options": ["low", "high", "7"],
            },
        )

    # Verify that a non-dict config and a config with no usable values both normalize to an empty dict.
    def test_normalize_turns_unusable_configs_into_empty_dict(self):
        self.assertEqual(normalize_metadata_config(None), {})
        self.assertEqual(normalize_metadata_config(["context_length"]), {})
        self.assertEqual(normalize_metadata_config({"context_length": -5, "supports_vision": 1}), {})