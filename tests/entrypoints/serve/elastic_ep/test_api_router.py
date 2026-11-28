# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.serve.elastic_ep.api_router import router


class RecordingEngineClient:
    def __init__(self) -> None:
        self.replacements: list[tuple[list[int], str, int]] = []

    async def replace_elastic_ep(
        self, ranks: list[int], operation_id: str, drain_timeout: int
    ) -> None:
        self.replacements.append((ranks, operation_id, drain_timeout))


@pytest.fixture
def engine_client() -> RecordingEngineClient:
    return RecordingEngineClient()


@pytest.fixture
def client(engine_client: RecordingEngineClient) -> TestClient:
    app = FastAPI()
    app.state.engine_client = engine_client
    app.include_router(router)
    return TestClient(app)


def test_replace_elastic_ep_forwards_fixed_slot_operation(
    client: TestClient, engine_client: RecordingEngineClient
) -> None:
    response = client.post(
        "/replace_elastic_ep",
        json={
            "replacement_data_parallel_ranks": [1],
            "operation_id": "replace-rank-1-001",
            "drain_timeout": 45,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "message": "Fixed-slot replacement completed",
        "operation_id": "replace-rank-1-001",
        "replacement_data_parallel_ranks": [1],
    }
    assert engine_client.replacements == [([1], "replace-rank-1-001", 45)]


@pytest.mark.parametrize(
    "body",
    [
        {"replacement_data_parallel_ranks": [], "operation_id": "replace-1"},
        {"replacement_data_parallel_ranks": [True], "operation_id": "replace-1"},
        {"replacement_data_parallel_ranks": [1, 1], "operation_id": "replace-1"},
        {"replacement_data_parallel_ranks": [1], "operation_id": "bad/id"},
        {
            "replacement_data_parallel_ranks": [1],
            "operation_id": "replace-1",
            "drain_timeout": 0,
        },
    ],
)
def test_replace_elastic_ep_rejects_invalid_request(
    client: TestClient,
    engine_client: RecordingEngineClient,
    body: dict,
) -> None:
    response = client.post("/replace_elastic_ep", json=body)

    assert response.status_code == 400
    assert engine_client.replacements == []
