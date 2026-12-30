# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import ast
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

import gcp_guest
import ppl_worker
from PIL import Image

HARNESS_DIR = Path(__file__).resolve().parent
MODAL_APP = HARNESS_DIR / "modal_app.py"
RUN_MODAL = HARNESS_DIR / "run-modal.sh"
RUN_GCP = HARNESS_DIR / "run-gcp.sh"


def _load_controls():
    tree = ast.parse(MODAL_APP.read_text(), filename=str(MODAL_APP))
    functions = {"_classify", "_next_checks", "_public_execution"}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == "_PUBLIC_EXECUTION_FIELDS"
                for target in node.targets
            ):
                nodes.append(node)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and (
            node.name in functions
        ):
            nodes.append(node)
    namespace = {"Any": Any}
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(MODAL_APP), "exec"), namespace)
    return namespace


CONTROLS = _load_controls()
classify = CONTROLS["_classify"]
public_execution = CONTROLS["_public_execution"]


class HarnessControlsTest(unittest.TestCase):
    def test_gcp_quota_gate_requires_one_regional_and_global_gpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            fake_gcloud = Path(temporary) / "gcloud"
            fake_gcloud.write_text(
                "#!/bin/sh\n"
                'case "$1 $2 $3" in\n'
                '  "compute project-info describe")\n'
                '    printf \'{"quotas":[{"metric":"GPUS_ALL_REGIONS",'
                '"limit":%s,"usage":%s}]}\\n\' '
                '"$FAKE_GLOBAL" "$FAKE_USAGE" ;;\n'
                '  "quotas info describe")\n'
                '    printf \'{"dimensionsInfos":[{"dimensions":'
                '{"region":"us-central1"},"details":{"value":"%s"}}]}\\n\' '
                '"$FAKE_REGIONAL" ;;\n'
                "  *) exit 99 ;;\n"
                "esac\n"
            )
            fake_gcloud.chmod(0o755)
            for global_limit, global_usage, regional_limit, expected in (
                (0, 0, 1, False),
                (1, 0, 0, False),
                (1, 1, 1, False),
                (1, 0, 1, True),
            ):
                env = {
                    **os.environ,
                    "PATH": f"{temporary}:{os.environ['PATH']}",
                    "FAKE_GLOBAL": str(global_limit),
                    "FAKE_USAGE": str(global_usage),
                    "FAKE_REGIONAL": str(regional_limit),
                }
                result = subprocess.run(
                    ["bash", str(RUN_GCP), "quota", "--project", "example-project"],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode == 0, expected, result.stderr)
                self.assertIn("required_gpus=1", result.stdout)
                self.assertIn(f"regional_limit={regional_limit}", result.stdout)
                self.assertIn(f"global_limit={global_limit}", result.stdout)
                self.assertIn(f"global_usage={global_usage}", result.stdout)

    def test_captured_case_preserves_content_and_pads_canvas(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset_dir = Path(temporary)
            Image.new("RGB", (40, 20), (20, 80, 140)).save(dataset_dir / "source.png")
            case, fingerprint = ppl_worker._captured_case(
                {"prompt": "question", "image": "source.png"}, dataset_dir
            )
            self.assertEqual(case["prompt"], "question")
            self.assertEqual(case["content_hw"], [17, 65])
            self.assertEqual(case["image"].size, (128, 32))
            self.assertEqual(case["image"].getpixel((64, 16)), (20, 80, 140))
            self.assertEqual(case["image"].getpixel((65, 16)), (255, 255, 255))
            self.assertEqual(case["image"].getpixel((64, 17)), (255, 255, 255))
            self.assertEqual(len(fingerprint), 64)

    def test_gcp_ppl_comparison_requires_matching_scored_tokens(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            for name, ppl in (
                ("reference", 501.1178),
                ("off", 500.9069),
                ("on", 500.9069),
            ):
                result = {
                    "status": "pass",
                    "ppl": ppl,
                    "cases_sha256": "same-cases",
                    "n_samples": 60,
                    "n_tokens": 9444,
                    "details": {"generated_token_ids": [[42]]},
                }
                (run_dir / f"{name}.json").write_text(json.dumps(result))
            names = ["reference", "off", "on"]
            self.assertEqual(gcp_guest.compare(run_dir, names)["status"], "pass")

            changed = json.loads((run_dir / "on.json").read_text())
            changed["n_tokens"] = 9443
            (run_dir / "on.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "different cases or tokens"):
                gcp_guest.compare(run_dir, names)

    def test_gcp_captured_comparison_rejects_different_canvas(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            for name, canvas_hash in (("off", "a" * 64), ("on", "b" * 64)):
                result = {
                    "status": "pass",
                    "ppl": 500.0,
                    "cases_sha256": "same-cases",
                    "n_samples": 1,
                    "n_tokens": 100,
                    "details": {
                        "generated_token_ids": [[42]],
                        "captured_content_hw": [17, 65],
                        "captured_canvas_sha256": canvas_hash,
                    },
                }
                (run_dir / f"{name}.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "captured canvas"):
                gcp_guest.compare(run_dir, ["off", "on"], captured=True)
            result["details"]["captured_canvas_sha256"] = "a" * 64
            (run_dir / "on.json").write_text(json.dumps(result))
            self.assertEqual(
                gcp_guest.compare(run_dir, ["off", "on"], captured=True)["status"],
                "pass",
            )

    def test_gcp_rca_classifies_error_without_exposing_log_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            (run_dir / "off.log").write_text("CUDA out of memory TOKEN=private")
            self.assertEqual(
                gcp_guest.classify(RuntimeError("worker failed"), run_dir, "off"),
                "gpu_oom",
            )

    def test_gcp_phase_log_keeps_bounded_failure_tail_and_redacts_tokens(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            script = (
                "import os, sys\n"
                "for _ in range(321): os.write(1, b'x' * 131072)\n"
                "os.write(1, b'\\nTOKEN=synthetic CUDA out of memory\\n')\n"
                "sys.exit(1)\n"
            )
            with self.assertRaisesRegex(RuntimeError, "exit 1"):
                gcp_guest.run_worker("off", [sys.executable, "-c", script], run_dir)
            log = (run_dir / "off.log").read_bytes()
            self.assertLessEqual(len(log), gcp_guest.MAX_LOG_BYTES)
            self.assertIn(b"CUDA out of memory", log)
            self.assertNotIn(b"synthetic", log)
            self.assertEqual(
                gcp_guest.classify(RuntimeError("worker failed"), run_dir, "off"),
                "gpu_oom",
            )

    def test_gcp_missing_inputs_leave_private_rca_before_gpu_use(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            args = argparse.Namespace(
                image="example@sha256:" + "a" * 64,
                source_commit="b" * 40,
                harness_sha256="c" * 64,
                suite="ppl",
            )
            with (
                patch.object(gcp_guest, "RESULTS", output),
                patch.object(gcp_guest, "MODEL", Path(temporary) / "missing"),
                redirect_stdout(io.StringIO()),
                self.assertRaises(FileNotFoundError),
            ):
                gcp_guest.run(args)
            attempt = next(output.iterdir())
            summary = json.loads((attempt / "summary.json").read_text())
            self.assertEqual(summary["phase"], "verify_inputs")
            self.assertEqual(summary["classification"], "offline_artifact_missing")
            self.assertTrue((attempt / "rca.json").exists())
            self.assertTrue((attempt / "manifest.json").exists())

    def test_gcp_model_manifest_detects_changes_and_escaped_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = Path(temporary) / "model"
            model.mkdir()
            code = model / "modeling_parse.py"
            code.write_text("original")
            with patch.object(gcp_guest, "MODEL", model):
                original = gcp_guest.model_file_digests()
                code.write_text("changed")
                self.assertNotEqual(original, gcp_guest.model_file_digests())
                escaped = Path(temporary) / "outside.py"
                escaped.write_text("outside")
                (model / "escaped.py").symlink_to(escaped)
                with self.assertRaisesRegex(ValueError, "path is invalid"):
                    gcp_guest.model_file_digests()

    def test_run_seed_does_not_claim_an_outcome(self):
        tree = ast.parse(MODAL_APP.read_text(), filename=str(MODAL_APP))
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_new_run"
        )
        keys = {
            key.value
            for node in ast.walk(function)
            if isinstance(node, ast.Dict)
            for key in node.keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
        self.assertNotIn("status", keys)

    def test_results_download_does_not_dirty_the_worktree(self):
        source = RUN_MODAL.read_text()
        self.assertIn("$worktree/../vllm-parse35-results", source)
        self.assertNotIn("$PWD/modal-parse35-results", source)

    def test_modal_image_packages_every_worker(self):
        tree = ast.parse(MODAL_APP.read_text(), filename=str(MODAL_APP))
        assignment = next(
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "HARNESS_FILES"
                for target in node.targets
            )
        )
        packaged = set(ast.literal_eval(assignment.value))
        self.assertEqual(
            packaged,
            {
                "download_inputs.py",
                "hf_ppl_worker.py",
                "ppl_worker.py",
                "stage_inputs.py",
            },
        )
        self.assertTrue(all((HARNESS_DIR / name).is_file() for name in packaged))

    def test_modal_entrypoint_has_no_local_module_imports(self):
        local_modules = {path.stem for path in HARNESS_DIR.glob("*.py")}
        tree = ast.parse(MODAL_APP.read_text(), filename=str(MODAL_APP))
        imported = {
            alias.name.split(".", 1)[0]
            for node in tree.body
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        imported.update(
            node.module.split(".", 1)[0]
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module
        )
        self.assertFalse(imported & local_modules)

    def test_modal_orchestrator_does_not_import_container_only_pillow(self):
        tree = ast.parse(MODAL_APP.read_text(), filename=str(MODAL_APP))
        imported = {
            node.module.split(".", 1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        }
        self.assertNotIn("PIL", imported)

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

    def test_transformers_loader_contract_has_specific_rca(self):
        self.assertEqual(
            classify(
                {
                    "_diagnostic_tail": [
                        "Unrecognized configuration class NemotronParseConfig"
                    ]
                }
            ),
            "checkpoint_loader_contract",
        )

    def test_reference_worker_uses_checkpoint_auto_map_class(self):
        source = (HARNESS_DIR / "hf_ppl_worker.py").read_text()
        worker = ast.parse(source)
        transformer_imports = {
            alias.name
            for node in worker.body
            if isinstance(node, ast.ImportFrom) and node.module == "transformers"
            for alias in node.names
        }
        self.assertIn("AutoModel", transformer_imports)
        self.assertNotIn("AutoModelForImageTextToText", transformer_imports)
        self.assertIn("torch.nn.functional.cross_entropy", source)
        self.assertNotIn("outputs.loss", source)
        self.assertIn('text=[case["prompt"]]', source)
        self.assertNotIn('text=["<pad>" + case["prompt"]]', source)
        self.assertIn("add_special_tokens=False", source)

    def test_vllm_reference_can_select_common_scoring_subset(self):
        source = (HARNESS_DIR / "ppl_worker.py").read_text()
        self.assertIn('"--skip-first-text-token"', source)
        self.assertIn("logprobs = logprobs[1:]", source)

    def test_missing_checkpoint_loss_has_specific_rca(self):
        self.assertEqual(
            classify(
                {
                    "_diagnostic_tail": [
                        "AttributeError: 'NoneType' object has no attribute 'to'",
                        "nll_sum += outputs.loss.to(torch.float32)",
                    ]
                }
            ),
            "checkpoint_loss_contract",
        )


if __name__ == "__main__":
    unittest.main()
