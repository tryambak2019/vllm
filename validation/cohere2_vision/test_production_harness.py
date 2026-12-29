# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import production_ppl
import production_runtime


class TestProductionHarness(unittest.TestCase):
    def test_full_ppl_requires_every_sample(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(production_ppl, "RESULTS", Path(directory)),
        ):
            rows = [{"index": i, "tokens": 2, "nll": 1.0} for i in range(2)]
            for name in ("vllm-True.json", "vllm-False.json"):
                production_ppl.save(name, rows)
            production_ppl.save("transformers.json", rows[:1])
            with self.assertRaisesRegex(RuntimeError, "incomplete PPL scores"):
                production_ppl.checked_scores([None] * 2, "ppl-full")

    def test_full_ppl_rejects_missing_tokens(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(production_ppl, "RESULTS", Path(directory)),
        ):
            rows = [{"index": i, "tokens": 2, "nll": 1.0} for i in range(2)]
            for name in ("vllm-True.json", "vllm-False.json"):
                production_ppl.save(name, rows)
            production_ppl.save(
                "transformers.json", [rows[0], {**rows[1], "tokens": 1}]
            )
            with self.assertRaisesRegex(RuntimeError, "token counts differ"):
                production_ppl.checked_scores([None] * 2, "ppl-full")

    def test_smoke_can_reuse_first_full_score(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(production_ppl, "RESULTS", Path(directory)),
        ):
            rows = [{"index": i, "tokens": 2, "nll": 1.0} for i in range(2)]
            for name in ("vllm-True.json", "vllm-False.json", "transformers.json"):
                production_ppl.save(name, rows)
            scores = production_ppl.checked_scores([None], "ppl-smoke")
            self.assertTrue(all(len(score) == 1 for score in scores))

    def test_phase_log_bounds_long_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "phase.log"
            result = production_runtime._run_phase(
                [sys.executable, "-c", "print('x' * 10000)"],
                log,
                {},
                lambda: None,
            )
            self.assertEqual(result["returncode"], 0)
            self.assertLessEqual(log.stat().st_size, production_runtime.MAX_LOG_BYTES)
            self.assertLessEqual(
                max(map(len, result["log_tail"])),
                production_runtime.MAX_LOG_CHUNK_CHARS,
            )


if __name__ == "__main__":
    unittest.main()
