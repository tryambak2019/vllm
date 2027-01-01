# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import production_ppl
import production_runtime
import torch


class TestProductionHarness(unittest.TestCase):
    def test_nonfinite_score_is_not_resumed(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(production_ppl, "RESULTS", Path(directory)),
        ):
            (Path(directory) / "vllm-True.json").write_text(
                '[{"index": 0, "tokens": 1, "nll": NaN}]'
            )
            with self.assertRaisesRegex(RuntimeError, "invalid resume state"):
                production_ppl.load_state("vllm-True.json", [None])

    def test_nonfinite_prompt_logprob_fails_before_save(self):
        output = SimpleNamespace(
            prompt_token_ids=[1, 2],
            prompt_logprobs=[None, {2: SimpleNamespace(logprob=float("nan"))}],
        )
        prefix = SimpleNamespace(
            prompt_token_ids=[1, 2],
            prompt_logprobs=[None, {2: SimpleNamespace(logprob=-1.5)}],
        )
        raw = SimpleNamespace(
            prompt_token_ids=[1, 2],
            prompt_logprobs=[
                None,
                {
                    2: SimpleNamespace(logprob=42.0),
                    4: SimpleNamespace(logprob=float("inf")),
                },
            ],
        )
        outputs = iter([output, prefix, raw])
        modes = []
        model = SimpleNamespace(
            generate=lambda *args, **kwargs: [next(outputs)],
            collective_rpc=lambda func, args: modes.append(args[0]) or ["raw_logprobs"],
        )
        processor = SimpleNamespace(image_token_id=3)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(production_ppl, "RESULTS", Path(directory)),
        ):
            with self.assertRaisesRegex(RuntimeError, "position 1, token 2"):
                production_ppl.score_vllm(processor, [("prompt", None)], True, model)
            self.assertFalse((Path(directory) / "vllm-True.json").exists())
            diagnostic = json.loads(
                (Path(directory) / "diagnostic-vllm-True.json").read_text()
            )
            self.assertEqual(diagnostic["token_ids"], [1, 2])
            self.assertEqual(diagnostic["prefix_logprob"], -1.5)
            self.assertTrue(diagnostic["prefix_ids_match"])
            self.assertEqual(diagnostic["raw_logits"], {"2": 42.0, "4": "inf"})
            self.assertTrue(diagnostic["raw_ids_match"])
            self.assertEqual(modes[1:], [None, "raw_logits", "raw_logprobs"])
            self.assertTrue(modes[0].endswith("logits-row-vllm-True.json"))
            self.assertFalse(diagnostic["full_row_capture"])

    def test_full_row_capture_compares_same_logits_for_both_scorers(self):
        from vllm.v1.worker.gpu.sample import logprob

        def cpu_scorer(logits, token_ids):
            return logits.float().log_softmax(dim=-1).gather(1, token_ids)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(logprob, "compute_token_logprobs", cpu_scorer),
        ):
            path = Path(directory) / "row.json"
            production_ppl.set_prompt_row_capture(None, str(path), 1)
            try:
                logits = torch.tensor([[2.0, 0.0, -1.0]])
                actual = logprob.compute_token_logprobs(logits, torch.tensor([[1]]))
            finally:
                production_ppl.set_prompt_row_capture(None, None, None)
            evidence = json.loads(path.read_text())
            self.assertEqual(evidence["finite_count"], 3)
            self.assertEqual(evidence["classification"], "finite_row_scores")
            self.assertEqual(evidence["absolute_score_difference"], 0.0)
            self.assertEqual(evidence["vllm_logprob"], actual.item())
            self.assertIs(logprob.compute_token_logprobs, cpu_scorer)

    def test_full_row_capture_finds_nonfinite_logits_outside_target(self):
        from vllm.v1.worker.gpu.sample import logprob

        def cpu_scorer(logits, token_ids):
            return logits.float().log_softmax(dim=-1).gather(1, token_ids)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(logprob, "compute_token_logprobs", cpu_scorer),
        ):
            path = Path(directory) / "row.json"
            production_ppl.set_prompt_row_capture(None, str(path), 1)
            try:
                logprob.compute_token_logprobs(
                    torch.tensor([[2.0, 0.0, float("nan")]]),
                    torch.tensor([[1]]),
                )
            finally:
                production_ppl.set_prompt_row_capture(None, None, None)
            evidence = json.loads(path.read_text())
            self.assertEqual(evidence["target_logit"], 0.0)
            self.assertEqual(evidence["nan_count"], 1)
            self.assertEqual(evidence["first_nonfinite_ids"], [2])
            self.assertEqual(evidence["classification"], "nonfinite_logits")

    def test_full_row_capture_identifies_nonfinite_kernel_score(self):
        from vllm.v1.worker.gpu.sample import logprob

        def bad_scorer(logits, token_ids):
            return torch.full(token_ids.shape, float("nan"))

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(logprob, "compute_token_logprobs", bad_scorer),
        ):
            path = Path(directory) / "row.json"
            production_ppl.set_prompt_row_capture(None, str(path), 1)
            try:
                logprob.compute_token_logprobs(
                    torch.tensor([[2.0, 0.0, -1.0]]), torch.tensor([[1]])
                )
            finally:
                production_ppl.set_prompt_row_capture(None, None, None)
            evidence = json.loads(path.read_text())
            self.assertEqual(evidence["finite_count"], 3)
            self.assertEqual(evidence["classification"], "nonfinite_kernel_score")
            self.assertEqual(evidence["vllm_logprob"], "nan")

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

    def test_nonfinite_score_has_specific_failure_classification(self):
        self.assertEqual(
            production_runtime._classify(
                {
                    "timed_out": False,
                    "log_tail": ["RuntimeError: non-finite prompt logprob: nan"],
                }
            ),
            "nonfinite_prompt_logprob",
        )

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
