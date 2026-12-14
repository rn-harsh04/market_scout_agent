"""Tests for FastAPI backend endpoints and HITL pause/resume API flow."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from market_scout.api import create_app
from market_scout.graph.workflow import build_scout_graph
from market_scout.schemas import (
    BatchExtraction,
    ClarificationAssessment,
    JobPosting,
    MarketBrief,
    PostingExtraction,
    SearchPlan,
)


class _StubStructuredLLM:
    def __init__(self, schema, is_clear: bool):
        self.schema = schema
        self.is_clear = is_clear

    def invoke(self, prompt: str):
        if self.schema is ClarificationAssessment:
            if self.is_clear:
                return ClarificationAssessment(
                    is_clear=True,
                    reasoning="Specific role and location.",
                    questions=[],
                )
            return ClarificationAssessment(
                is_clear=False,
                reasoning="Ambiguous role and state.",
                questions=["Which engineering discipline?"],
                suggested_assumptions=["Assumed Software Engineer."],
            )
        if self.schema is SearchPlan:
            return SearchPlan(
                canonical_role="Data Analyst",
                title_variants=["Data Analyst"],
                location_query="Bangalore",
                country_code="in",
                max_days_old=30,
                target_postings=50,
                rationale="API test plan.",
            )
        if self.schema is BatchExtraction:
            import json

            items = json.loads(prompt.split("Postings:\n", 1)[1])
            return BatchExtraction(
                batch_index=0,
                extractions=[
                    PostingExtraction(
                        posting_id=item["posting_id"],
                        is_relevant=True,
                        relevance_reason="Matches role.",
                        canonical_skills=["SQL", "Python"],
                        pay_period_hint="annual",
                    )
                    for item in items
                ],
            )
        if self.schema is MarketBrief:
            from market_scout.graph.nodes import _fallback_brief
            from market_scout.schemas import ComputedMetrics

            metrics_json = prompt.split(
                "Computed Metrics (GROUND TRUTH — DO NOT INVENT OR ALTER ANY NUMBER):\n", 1
            )[1].split("\n\nEvidence Sample Postings:", 1)[0]
            metrics = ComputedMetrics.model_validate_json(metrics_json)
            return _fallback_brief("Data Analyst", "Bangalore", metrics, [], [], 0, [], [])
        raise AssertionError(f"Unexpected schema {self.schema}")


class _StubToolModel:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_jobs",
                    "args": {
                        "query": "Data Analyst",
                        "country_code": "in",
                        "location": "Bangalore",
                    },
                    "id": "tc1",
                    "type": "tool_call",
                }
            ],
        )


def _sample_postings(count: int = 20) -> list[JobPosting]:
    return [
        JobPosting(
            posting_id=f"p_{i}",
            title=f"Data Analyst #{i}",
            company=f"Company {i % 4}",
            location="Bangalore",
            country_code="in",
            created="2026-12-10T00:00:00Z",
            salary_min=700000 + i * 10000,
            salary_max=1000000 + i * 10000,
            salary_is_predicted=False,
            currency="INR",
            redirect_url=f"https://example.com/jobs/{i}",
            description_snippet="Need SQL and Python.",
        )
        for i in range(count)
    ]


def test_health_endpoint():
    client = TestClient(create_app())
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "thresholds" in body


def test_serves_built_react_spa():
    client = TestClient(create_app())
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Talent Market Scout Agent" in resp.text


def test_api_hitl_pause_and_resume_flow():
    graph = build_scout_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    postings = _sample_postings(20)

    with (
        patch("market_scout.api.get_graph", return_value=graph),
        patch(
            "market_scout.graph.nodes.build_structured_llm",
            side_effect=lambda s, temperature=0.0: _StubStructuredLLM(s, is_clear=False),
        ),
        patch("market_scout.graph.nodes.build_chat_model", return_value=_StubToolModel()),
        patch(
            "market_scout.tools.adzuna.fetch_adzuna_postings",
            return_value=(postings, 20, None),
        ),
    ):
        client = TestClient(create_app())
        start_resp = client.post(
            "/api/runs",
            json={"role": "Engineer", "location": "Texas"},
        )
        assert start_resp.status_code == 200
        start_data = start_resp.json()
        assert start_data["status"] == "paused"
        assert start_data["interrupt"]["type"] == "clarification"
        thread_id = start_data["thread_id"]

        resume_resp = client.post(
            f"/api/runs/{thread_id}/resume",
            json={"payload": {"answers": ["Software Engineer in Austin"]}},
        )
        assert resume_resp.status_code == 200
        resumed = resume_resp.json()
        assert resumed["status"] == "completed"
        assert resumed["brief"]["run_notes"]["questions_asked"] == [
            "Which engineering discipline?"
        ]
        assert resumed["computed_metrics"]["relevant_count"] == 20
