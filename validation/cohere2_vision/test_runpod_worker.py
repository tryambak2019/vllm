# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the one-Pod PPL sequence without a GPU."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

runtime = ModuleType("production_runtime")
runtime.validate = Mock()
with patch.dict(sys.modules, {"production_runtime": runtime}):
    import runpod_worker as worker


class RunpodWorkerTests(unittest.TestCase):
    def test_full_ppl_runs_smoke_first_and_records_both(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(worker, "ROOT", Path(folder)),
            patch.object(worker, "preflight", return_value={"gpu": "B300"}),
            patch.object(
                worker, "validate", side_effect=[{"samples": 1}, {"samples": 60}]
            ) as validate,
            patch.dict(
                "os.environ",
                {
                    "VLLM_IMAGE": "image@sha256:example",
                    "VLLM_RUNPOD_GPU_APPROVED": "1",
                    "VLLM_PPL_REVIEWER_REQUESTED": "1",
                },
            ),
        ):
            self.assertEqual(worker.main("ppl-full"), 0)
            self.assertEqual(
                [call.args[0] for call in validate.call_args_list],
                ["ppl-smoke", "ppl-full"],
            )
            attempt = next((Path(folder) / "attempts").glob("*/attempt.json"))
            record = json.loads(attempt.read_text())
            self.assertEqual(record["smoke"]["samples"], 1)
            self.assertEqual(record["result"]["samples"], 60)

    def test_failed_smoke_never_runs_full(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(worker, "ROOT", Path(folder)),
            patch.object(worker, "preflight", return_value={"gpu": "B300"}),
            patch.object(
                worker, "validate", side_effect=RuntimeError("smoke failed")
            ) as validate,
            patch.dict(
                "os.environ",
                {
                    "VLLM_IMAGE": "image@sha256:example",
                    "VLLM_RUNPOD_GPU_APPROVED": "1",
                    "VLLM_PPL_REVIEWER_REQUESTED": "1",
                },
            ),
        ):
            self.assertEqual(worker.main("ppl-full"), 1)
            validate.assert_called_once()
            self.assertEqual(validate.call_args.args[0], "ppl-smoke")
            attempt = next((Path(folder) / "attempts").glob("*/attempt.json"))
            self.assertEqual(json.loads(attempt.read_text())["returncode"], 1)


if __name__ == "__main__":
    unittest.main()
