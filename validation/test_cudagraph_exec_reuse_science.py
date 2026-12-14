# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from cudagraph_exec_reuse_science import (
    SCIENCE_ARMS,
    SCIENCE_REPETITIONS,
    interpret_science,
)


def _cases(*failed_arms: str):
    return [
        {
            "arm": spec["id"],
            "repetition": repetition,
            "returncode": 0,
            "evidence": {
                "arm": spec["id"],
                "status": "completed",
                "spec": spec,
                "rejected_probe": {} if spec["rejected_probe"] else None,
                "ownership": [
                    {"stage": "captured"},
                    {
                        "stage": "prepared",
                        "secondary_exec_handle": 1 if spec["second_exec"] else None,
                        "pool_groups": 2 if spec["pool"] else 0,
                    },
                    {"stage": "completed"},
                ],
                "snapshots": {
                    "correct": spec["id"] not in failed_arms,
                    "launches": 200,
                    "order": [0] * 200,
                },
            },
        }
        for repetition in range(SCIENCE_REPETITIONS)
        for spec in SCIENCE_ARMS
    ]


def test_arms_add_one_isolatable_condition() -> None:
    by_id = {spec["id"]: spec for spec in SCIENCE_ARMS}
    assert tuple(by_id) == tuple("ABCDEFGH")
    assert by_id["A"]["compatible_templates"] == 1
    assert by_id["B"]["compatible_templates"] == 3
    assert by_id["C"]["fourth_template"] == "compatible"
    assert by_id["D"]["fourth_template"] == "incompatible"
    assert by_id["E"]["rejected_probe"] and not by_id["E"]["second_exec"]
    assert by_id["F"]["second_exec"] and not by_id["F"]["rejected_probe"]
    assert by_id["G"]["second_exec"] and by_id["G"]["rejected_probe"]
    assert by_id["H"]["pool"]


def test_interpretation_identifies_rejected_probe_effect() -> None:
    result = interpret_science(_cases("E", "G", "H"))
    assert result["status"] == "resolved"
    assert "rejected" in result["cause"]


def test_interpretation_identifies_template_count_effect() -> None:
    result = interpret_science(_cases(*tuple("CDEFGH")))
    assert result["status"] == "resolved"
    assert "fourth graph template" in result["cause"]


def test_interpretation_fails_closed_on_missing_evidence() -> None:
    result = interpret_science(_cases()[:-1])
    assert result["status"] == "inconclusive"
    assert result["states"]["H"] == "error"


def test_interpretation_rejects_failed_control() -> None:
    result = interpret_science(_cases(*tuple("ABCDEFGH")))
    assert result["status"] == "inconclusive"
    assert result["reason"] == "same-template control failed"


def test_interpretation_rejects_non_monotonic_outcomes() -> None:
    result = interpret_science(_cases("E", "H"))
    assert result["status"] == "inconclusive"


def test_interpretation_reports_non_reproduction() -> None:
    result = interpret_science(_cases())
    assert result["status"] == "not-reproduced"
