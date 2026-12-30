# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

RUN_GCP = Path(__file__).resolve().parent / "run-gcp.sh"


class GCPQuotaTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
