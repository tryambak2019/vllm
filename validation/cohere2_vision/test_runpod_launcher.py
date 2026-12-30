# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise Runpod launcher lifecycle without allocating cloud resources."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import runpod_launcher as launcher


class RunpodLauncherTests(unittest.TestCase):
    def test_no_approval_prevents_all_cli_calls(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch.object(launcher, "cli") as cli,
        ):
            with self.assertRaisesRegex(RuntimeError, "requires.*APPROVED"):
                launcher.launch("inference-smoke")
            cli.assert_not_called()

    def test_success_and_failure_always_remove_created_pod(self):
        for outcome in (0, RuntimeError("validation failed")):
            with (
                self.subTest(outcome=outcome),
                tempfile.TemporaryDirectory() as folder,
                patch.dict("os.environ", {"RUNPOD_LOG_DIR": folder}),
                patch.object(
                    launcher,
                    "check_inputs",
                    return_value=(
                        "ghcr.io/example/image@sha256:" + "a" * 64,
                        "EU-NL-1",
                        "volume-id",
                        900,
                    ),
                ),
                patch.object(launcher, "check_capacity"),
                patch.object(
                    launcher, "cli", return_value=json.dumps({"id": "pod-id"})
                ) as cli,
                patch.object(launcher, "remove_pod") as remove,
                patch.object(
                    launcher,
                    "watch_pod",
                    side_effect=(None if outcome == 0 else outcome),
                    return_value=0,
                ),
            ):
                if outcome == 0:
                    self.assertEqual(launcher.launch("inference-smoke"), 0)
                else:
                    with self.assertRaisesRegex(RuntimeError, "validation failed"):
                        launcher.launch("inference-smoke")
                remove.assert_called_once_with("pod-id")
                args = cli.call_args.args
                self.assertIn("--min-cuda-version", args)
                self.assertIn("13.2", args)
                self.assertIn("--ssh=false", args)
                self.assertEqual(args[args.index("--gpu-count") + 1], "1")
                self.assertEqual(len(list(Path(folder).glob("*.jsonl"))), 0)

    def test_pod_stops_without_result(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(
                launcher,
                "cli",
                side_effect=["", json.dumps({"runtimeStatus": "stopped"})],
            ),
            self.assertRaisesRegex(RuntimeError, "without a validation exit"),
        ):
            launcher.watch_pod("pod-id", float("inf"), Path(folder) / "log.jsonl")

    def test_exit_record_is_persisted_before_success(self):
        line = {"source": "container", "line": "COHERE_RUNPOD_EXIT=0", "ts": "now"}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(launcher, "cli", return_value=json.dumps(line)),
        ):
            log = Path(folder) / "log.jsonl"
            self.assertEqual(launcher.watch_pod("pod-id", float("inf"), log), 0)
            self.assertEqual(json.loads(log.read_text()), line)

    def test_deadline_prevents_waiting(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(launcher, "cli") as cli,
        ):
            with self.assertRaises(TimeoutError):
                launcher.watch_pod("pod-id", 0, Path(folder) / "log.jsonl")
            cli.assert_not_called()


if __name__ == "__main__":
    unittest.main()
