# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure experiment design and interpretation for executable-reuse science."""

from __future__ import annotations

from typing import Any

SCIENCE_REPETITIONS = 2
SCIENCE_LAUNCHES = 200
SCIENCE_ARMS: tuple[dict[str, Any], ...] = (
    {
        "id": "A",
        "name": "same-template-control",
        "compatible_templates": 1,
        "fourth_template": None,
        "rejected_probe": False,
        "second_exec": False,
        "pool": False,
    },
    {
        "id": "B",
        "name": "compatible-update-restore",
        "compatible_templates": 3,
        "fourth_template": None,
        "rejected_probe": False,
        "second_exec": False,
        "pool": False,
    },
    {
        "id": "C",
        "name": "retained-compatible-template",
        "compatible_templates": 4,
        "fourth_template": "compatible",
        "rejected_probe": False,
        "second_exec": False,
        "pool": False,
    },
    {
        "id": "D",
        "name": "retained-incompatible-template",
        "compatible_templates": 3,
        "fourth_template": "incompatible",
        "rejected_probe": False,
        "second_exec": False,
        "pool": False,
    },
    {
        "id": "E",
        "name": "rejected-update-probe",
        "compatible_templates": 3,
        "fourth_template": "incompatible",
        "rejected_probe": True,
        "second_exec": False,
        "pool": False,
    },
    {
        "id": "F",
        "name": "second-exec-instantiated",
        "compatible_templates": 3,
        "fourth_template": "incompatible",
        "rejected_probe": False,
        "second_exec": True,
        "pool": False,
    },
    {
        "id": "G",
        "name": "probe-and-second-exec",
        "compatible_templates": 3,
        "fourth_template": "incompatible",
        "rejected_probe": True,
        "second_exec": True,
        "pool": False,
    },
    {
        "id": "H",
        "name": "historical-pool-path",
        "compatible_templates": 3,
        "fourth_template": "incompatible",
        "rejected_probe": True,
        "second_exec": True,
        "pool": True,
    },
)


def arm_spec(arm_id: str) -> dict[str, Any]:
    for spec in SCIENCE_ARMS:
        if spec["id"] == arm_id:
            return spec
    raise ValueError(f"unknown science arm: {arm_id}")


def interpret_science(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Fail closed and identify a supported causal contrast."""
    by_arm: dict[str, list[dict[str, Any]]] = {spec["id"]: [] for spec in SCIENCE_ARMS}
    errors = []
    for case in cases:
        arm_id = case.get("arm")
        if arm_id not in by_arm:
            errors.append(f"unknown arm {arm_id!r}")
            continue
        by_arm[arm_id].append(case)

    states = {}
    for arm_id, arm_cases in by_arm.items():
        spec = arm_spec(arm_id)
        repetitions = {case.get("repetition") for case in arm_cases}
        if len(arm_cases) != SCIENCE_REPETITIONS or repetitions != set(
            range(SCIENCE_REPETITIONS)
        ):
            errors.append(f"arm {arm_id} has incomplete repetitions")
            states[arm_id] = "error"
            continue
        valid = True
        for case in arm_cases:
            evidence = case.get("evidence", {})
            snapshots = evidence.get("snapshots", {})
            ownership = evidence.get("ownership", [])
            prepared = next(
                (item for item in ownership if item.get("stage") == "prepared"), {}
            )
            valid &= (
                case.get("returncode") == 0
                and evidence.get("status") == "completed"
                and evidence.get("arm") == arm_id
                and evidence.get("spec") == spec
                and snapshots.get("launches") == SCIENCE_LAUNCHES
                and len(snapshots.get("order", ())) == SCIENCE_LAUNCHES
                and {item.get("stage") for item in ownership}
                == {"captured", "prepared", "completed"}
                and (
                    not spec["rejected_probe"]
                    or spec["pool"]
                    or isinstance(evidence.get("rejected_probe"), dict)
                )
                and (
                    not spec["second_exec"]
                    or spec["pool"]
                    or prepared.get("secondary_exec_handle") is not None
                )
                and (not spec["pool"] or prepared.get("pool_groups") == 2)
            )
        if not valid:
            errors.append(f"arm {arm_id} has incomplete or failed evidence")
            states[arm_id] = "error"
            continue
        states[arm_id] = (
            "pass"
            if all(case["evidence"]["snapshots"].get("correct") for case in arm_cases)
            else "fail"
        )

    if errors:
        return {
            "status": "inconclusive",
            "reason": "fail-closed evidence validation failed",
            "errors": errors,
            "states": states,
        }
    if states["A"] != "pass":
        return {
            "status": "inconclusive",
            "reason": "same-template control failed",
            "states": states,
        }

    if states["H"] == "pass":
        if any(states[arm_id] == "fail" for arm_id in "BCDEFG"):
            return {
                "status": "inconclusive",
                "reason": "historical path passed while a narrower control failed",
                "states": states,
            }
        return {
            "status": "not-reproduced",
            "reason": "all eight arms passed exact per-launch comparison",
            "states": states,
        }

    def resolved(cause: str, contrast: str) -> dict[str, Any]:
        return {
            "status": "resolved",
            "cause": cause,
            "contrast": contrast,
            "states": states,
        }

    if states["B"] == "fail":
        if all(states[arm_id] == "fail" for arm_id in "CDEFGH"):
            return resolved(
                "compatible cudaGraphExecUpdate/launch/restore sequence",
                "A passed; B and every arm containing the update path failed",
            )
        reason = "compatible update-path failure was not stable in later arms"
    elif states["C"] == "fail":
        if all(states[arm_id] == "fail" for arm_id in "DEFGH"):
            return resolved(
                "retaining a fourth graph template",
                "B passed; C and every four-template arm failed",
            )
        reason = "fourth-template failure was not stable across four-template arms"
    elif states["D"] == "fail":
        if all(states[arm_id] == "fail" for arm_id in "EFGH"):
            return resolved(
                "retaining an incompatible template",
                "C passed; D and every descendant incompatible-template arm failed",
            )
        reason = "incompatible-template failure was not stable in descendant arms"
    elif states["E"] == "fail" and states["F"] == "pass":
        if states["G"] == "fail":
            return resolved(
                "a rejected incompatible cudaGraphExecUpdate probe",
                "D and F passed; E, G, and H failed",
            )
        reason = "rejected-probe failure disappeared when a second exec was added"
    elif states["E"] == "pass" and states["F"] == "fail":
        if states["G"] == "fail":
            return resolved(
                "instantiating the incompatible template as a second executable",
                "D and E passed; F, G, and H failed",
            )
        reason = "second-exec failure disappeared when the rejected probe was added"
    elif states["E"] == "fail" and states["F"] == "fail":
        if states["G"] == "fail":
            return resolved(
                "both rejected probing and second-exec instantiation independently",
                "D passed; E, F, G, and H failed",
            )
        reason = "independent E/F failures disappeared in their combined arm"
    elif states["G"] == "fail":
        return resolved(
            "interaction between the rejected probe and second executable",
            "D, E, and F passed; G and H failed",
        )
    else:
        return resolved(
            "pool registration or replay across the incompatible group",
            "A through G passed; only historical pool arm H failed",
        )
    return {
        "status": "inconclusive",
        "reason": reason,
        "states": states,
    }
