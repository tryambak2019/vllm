# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest

from harness_controls import classify, public_execution


class HarnessControlsTest(unittest.TestCase):
    def test_public_execution_drops_diagnostic_content(self):
        result = {
            "phase": "hf_reference",
            "returncode": 1,
            "_diagnostic_tail": ["private document content"],
            "command": ["private", "arguments"],
            "log_tail": ["another untrusted field"],
        }
        self.assertEqual(
            public_execution(result),
            {"phase": "hf_reference", "returncode": 1},
        )

    def test_offline_artifact_failure_precedes_wrapper_assertion(self):
        result = {
            "_diagnostic_tail": [
                "AssertionError",
                "LocalEntryNotFoundError: outgoing traffic has been disabled",
            ]
        }
        self.assertEqual(classify(result), "offline_artifact_missing")

    def test_generic_assertion_is_not_numerical_mismatch(self):
        self.assertEqual(
            classify({"_diagnostic_tail": ["AssertionError"]}),
            "test_execution_error",
        )

    def test_explicit_token_mismatch_is_numerical_mismatch(self):
        self.assertEqual(
            classify({"_diagnostic_tail": ["Mismatched tokens at position 7"]}),
            "output_parity_mismatch",
        )


if __name__ == "__main__":
    unittest.main()
