# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import unittest
from pathlib import Path
from typing import Any

HARNESS_DIR = Path(__file__).resolve().parent
MODAL_APP = HARNESS_DIR / "modal_app.py"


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
