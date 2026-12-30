# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

RUN_GCP = Path(__file__).resolve().parent / "run-gcp.sh"
IMAGE = "ghcr.io/example/vllm@sha256:" + "0" * 64


class GCPLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        gcloud = self.root / "gcloud"
        gcloud.write_text(
            """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_GCLOUD_LOG"
case " $* " in
  *' compute project-info describe '*)
    printf '{"quotas":[{"metric":"GPUS_ALL_REGIONS","limit":1,"usage":0}]}\n' ;;
  *' quotas info describe '*)
    cat <<'JSON'
{"dimensionsInfos":[{"dimensions":{"region":"us-central1"},
"details":{"value":"1"}}]}
JSON
    ;;
  *' compute machine-types describe '*) printf 'g4-standard-48\n' ;;
  *' compute images describe-from-family '*) printf 'synthetic-image\n' ;;
  *' compute networks subnets describe '*)
    printf 'projects/example-project/global/networks/default\n' ;;
  *' compute firewall-rules create '*)
    [[ ${FAKE_FAIL_ALLOW:-0} != 1 || $4 != *-ssh ]] ;;
  *' compute firewall-rules delete '*) ;;
  *' compute instances list '*)
    [[ ! -f $FAKE_VM_FILE ]] || cat "$FAKE_VM_FILE" ;;
  *' compute instances create '*)
    printf '%s\n' "$4" > "$FAKE_VM_FILE"
    [[ ${FAKE_FAIL_CREATE:-0} != 1 ]] ;;
  *' compute instances describe '*) printf '203.0.113.10\n' ;;
  *' compute instances delete '*)
    [[ ${FAKE_FAIL_DELETE:-0} != 1 ]] || exit 1
    rm -f "$FAKE_VM_FILE" ;;
  *' compute ssh '*)
    if [[ ${FAKE_PREEMPT:-0} == 1 && $* == *'gcp_vm.sh run'* ]]; then
      rm -f "$FAKE_VM_FILE"
      exit 1
    fi
    [[ ${FAKE_FAIL_RUN:-0} != 1 || $* != *'gcp_vm.sh run'* ]] ;;
  *' compute scp '*)
    [[ ${FAKE_FAIL_FETCH:-0} != 1 || $* != *':~/parse35-results/.'* ]] ;;
  *) echo 'unexpected gcloud command' >&2; exit 1 ;;
esac
"""
        )
        gcloud.chmod(0o755)
        git = self.root / "git"
        git.write_text(
            "#!/usr/bin/env bash\n"
            '[[ $* != *"rev-parse --show-toplevel"* ]] || '
            'printf "%s\\n" "$FAKE_WORKTREE"\n'
        )
        git.chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{self.root}:{os.environ['PATH']}",
            "FAKE_GCLOUD_LOG": str(self.root / "gcloud.log"),
            "FAKE_VM_FILE": str(self.root / "vm"),
            "FAKE_WORKTREE": str(self.root),
            "GCP_RESULTS_DIR": str(self.root / "results"),
            "GCP_SSH_CIDR": "203.0.113.5/32",
            "VLLM_GCP_GPU_APPROVED": "1",
            "VLLM_GCP_IMAGE": IMAGE,
            "VLLM_GCP_RUNTIME_SOURCE_COMMIT": "0" * 40,
            "VLLM_GCP_CUDA_ARCHITECTURE": "12.0",
        }

    def launch(self, mode="execute", **changes):
        return subprocess.run(
            ["bash", str(RUN_GCP), mode, "--project", "example-project"],
            env={**self.env, **changes},
            capture_output=True,
            text=True,
            check=False,
        )

    def commands(self):
        return (self.root / "gcloud.log").read_text().splitlines()

    def test_success_deletes_vm_before_firewalls(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = self.commands()

        def position(fragment):
            return next(i for i, line in enumerate(commands) if fragment in line)

        deny = position("--action=DENY")
        allow = position("--action=ALLOW")
        create = position("instances create")
        stage = position("gcp_vm.sh stage")
        run = position("gcp_vm.sh run")
        fetch = position(":~/parse35-results/.")
        delete = position("instances delete")
        allow_delete = position("firewall-rules delete " + commands[allow].split()[3])
        deny_delete = position("firewall-rules delete " + commands[deny].split()[3])
        self.assertLess(deny, allow)
        self.assertLess(allow, create)
        self.assertLess(create, stage)
        self.assertLess(stage, run)
        self.assertLess(run, fetch)
        self.assertLess(fetch, delete)
        self.assertLess(delete, allow_delete)
        self.assertLess(allow_delete, deny_delete)
        self.assertIn("--source-ranges=203.0.113.5/32", commands[allow])
        self.assertIn("--max-run-duration=240m", commands[create])
        self.assertIn("--instance-termination-action=DELETE", commands[create])
        self.assertIn("--no-boot-disk-auto-delete", commands[create])
        self.assertIn("--delete-disks=boot", commands[delete])
        self.assertIn("--no-service-account", commands[create])
        self.assertIn("--stack-type=IPV4_ONLY", commands[create])
        self.assertNotIn("--no-address", "\n".join(commands))
        self.assertNotIn("--tunnel-through-iap", "\n".join(commands))
        self.assertFalse((self.root / "vm").exists())

    def test_allow_failure_removes_deny_without_creating_vm(self):
        result = self.launch(FAKE_FAIL_ALLOW="1")
        self.assertNotEqual(result.returncode, 0)
        commands = self.commands()
        self.assertFalse(any("instances create" in line for line in commands))
        self.assertTrue(any("firewall-rules delete" in line for line in commands))
        self.assertFalse((self.root / "vm").exists())

    def test_partial_vm_creation_is_cleaned_up(self):
        result = self.launch(FAKE_FAIL_CREATE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "vm").exists())
        self.assertEqual(
            sum("firewall-rules delete" in line for line in self.commands()), 2
        )

    def test_run_failure_still_deletes_vm_and_firewalls(self):
        result = self.launch(FAKE_FAIL_RUN="1")
        self.assertNotEqual(result.returncode, 0)
        commands = self.commands()
        self.assertTrue(any("instances delete" in line for line in commands))
        self.assertEqual(sum("firewall-rules delete" in line for line in commands), 2)
        self.assertFalse((self.root / "vm").exists())

    def test_preemption_before_fetch_fails_and_removes_firewalls(self):
        result = self.launch(FAKE_PREEMPT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("disappeared before results fetch", result.stderr)
        commands = self.commands()
        self.assertFalse(any("instances delete" in line for line in commands))
        self.assertEqual(sum("firewall-rules delete" in line for line in commands), 2)
        self.assertFalse((self.root / "vm").exists())

    def test_fetch_failure_keeps_boot_disk_but_deletes_vm(self):
        result = self.launch(FAKE_FAIL_FETCH="1")
        self.assertNotEqual(result.returncode, 0)
        commands = self.commands()
        deletion = next(line for line in commands if "instances delete" in line)
        self.assertIn("--keep-disks=boot", deletion)
        self.assertFalse((self.root / "vm").exists())
        self.assertEqual(sum("firewall-rules delete" in line for line in commands), 2)

    def test_vm_delete_failure_keeps_firewall_rules(self):
        result = self.launch(FAKE_FAIL_DELETE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((self.root / "vm").exists())
        self.assertFalse(
            any("firewall-rules delete" in line for line in self.commands())
        )

    def test_preflight_makes_no_cloud_changes(self):
        result = self.launch("preflight", VLLM_GCP_GPU_APPROVED="")
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = "\n".join(self.commands())
        self.assertNotIn("firewall-rules", commands)
        self.assertNotIn("instances create", commands)

    def test_approval_gate_precedes_cloud_mutation(self):
        result = self.launch(VLLM_GCP_GPU_APPROVED="")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "gcloud.log").exists())


if __name__ == "__main__":
    unittest.main()
