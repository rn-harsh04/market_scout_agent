"""Integration tests for LangGraph routing, HITL interrupt/resume, Send batching, Store, and API resilience."""

from __future__ import annotations

import uuid
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from market_scout.graph.workflow import build_scout_graph
from market_scout.schemas import (
    BatchExtraction,
    ClarificationAssessment,
    JobPosting,
    MarketBrief,
    PostingExtraction,
    SearchPlan,
)
from market_scout.tools.adzuna import fetch_adzuna_postings


class _FakeStructuredLLM:
    """Stub for build_structured_llm returning deterministic schema outputs."""

    def __init__(self, schema, handler):
        self.schema = schema
        self.handler = handler

    def invoke(self, prompt: str):
        return self.handler(self.schema, prompt)


class _FakeToolBoundModel:
    """Stub for build_chat_model().bind_tools(...) emitting search_jobs tool calls."""

    def __init__(self, tool_call_factory):
        self.tool_call_factory = tool_call_factory

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return AIMessage(content="", tool_calls=self.tool_call_factory(messages))


def _make_posting(idx: int, title: str = "Data Analyst", company: str = "Acme") -> dict:
    return JobPosting(
        posting_id=f"job_{idx}",
        title=f"{title} #{idx}",
        company=f"{company} {idx % 5}",
        location="Bangalore",
        country_code="in",
        created="2026-12-10T00:00:00Z",
        salary_min=600000 + (idx * 10000),
        salary_max=900000 + (idx * 10000),
        salary_is_predicted=False,
        currency="INR",
        redirect_url=f"https://example.com/jobs/{idx}",
        description_snippet="Looking for SQL, Python, and Power BI expertise.",
    ).model_dump()


def _default_handler_factory(is_clear: bool = True, batch_counter: list[int] | None = None):
    def handler(schema, prompt):
        if schema is ClarificationAssessment:
            if is_clear:
                return ClarificationAssessment(
                    is_clear=True,
                    reasoning="Specific role and city.",
                    questions=[],
                )
            return ClarificationAssessment(
                is_clear=False,
                reasoning="Broad role and state-level location.",
                questions=[
                    "Which engineering discipline (e.g., Software, Civil, Mechanical)?",
                    "Target a specific Texas metro (e.g., Austin) or statewide?",
                ],
                suggested_assumptions=["Assumed Software Engineer across major Texas metros."],
            )
        if schema is SearchPlan:
            return SearchPlan(
                canonical_role="Data Analyst",
                title_variants=["Data Analyst", "BI Analyst"],
                location_query="Bangalore",
                country_code="in",
                max_days_old=30,
                target_postings=50,
                rationale="Test search plan.",
            )
        if schema is BatchExtraction:
            if batch_counter is not None:
                batch_counter[0] += 1
            import json
            raw_json = prompt.split("Postings:\n", 1)[1]
            items = json.loads(raw_json)
            return BatchExtraction(
                batch_index=0,
                extractions=[
                    PostingExtraction(
                        posting_id=it["posting_id"],
                        is_relevant=True,
                        relevance_reason="Matches target role.",
                        canonical_skills=["SQL", "Python", "Power BI"],
                        pay_period_hint="annual",
                    )
                    for it in items
                ],
            )
        if schema is MarketBrief:
            # Force fallback brief or construct valid brief
            raise RuntimeError("trigger deterministic fallback brief in test")
        raise AssertionError(f"Unexpected schema: {schema}")

    return handler


def test_clear_request_goes_straight_through():
    postings_20 = [_make_posting(i) for i in range(20)]

    with (
        patch("market_scout.graph.nodes.build_structured_llm", side_effect=lambda s, temperature=0.0: _FakeStructuredLLM(s, _default_handler_factory(is_clear=True))),
        patch("market_scout.graph.nodes.build_chat_model", return_value=_FakeToolBoundModel(lambda _: [{"name": "search_jobs", "args": {"query": "Data Analyst", "country_code": "in", "location": "Bangalore"}, "id": "tc1", "type": "tool_call"}])),
        patch("market_scout.tools.adzuna.fetch_adzuna_postings", return_value=([JobPosting.model_validate(p) for p in postings_20], 20, None)),
    ):
        graph = build_scout_graph()
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = graph.invoke(
            {"role": "Data Analyst", "location": "Bangalore", "user_id": "u1"},
            config=config,
        )

    assert result["is_clear"] is True
    assert result["clarifying_questions"] == []
    assert result["retry_count"] == 0
    assert result["computed_metrics"]["relevant_count"] == 20
    assert "Data Analyst" in result["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes_and_handles_vague_reply():
    postings_20 = [_make_posting(i, title="Software Engineer") for i in range(20)]

    with (
        patch("market_scout.graph.nodes.build_structured_llm", side_effect=lambda s, temperature=0.0: _FakeStructuredLLM(s, _default_handler_factory(is_clear=False))),
        patch("market_scout.graph.nodes.build_chat_model", return_value=_FakeToolBoundModel(lambda _: [{"name": "search_jobs", "args": {"query": "Software Engineer", "country_code": "us", "location": "Texas"}, "id": "tc1", "type": "tool_call"}])),
        patch("market_scout.tools.adzuna.fetch_adzuna_postings", return_value=([JobPosting.model_validate(p) for p in postings_20], 20, None)),
    ):
        graph = build_scout_graph()
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        paused = graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
        assert "__interrupt__" in paused
        assert len(paused["__interrupt__"][0].value["questions"]) == 2

        # Resume with a vague answer ("not sure") -> should NOT crash or re-loop
        resumed = graph.invoke(Command(resume={"answers": ["not sure", "anything"]}), config=config)

    assert "__interrupt__" not in resumed
    assert resumed["brief"]["run_notes"]["questions_asked"]
    assert any("Assumed" in a or "vague" in a.lower() for a in resumed["brief"]["run_notes"]["assumptions"])


def test_broaden_retry_caps_at_two_and_handles_zero_postings():
    with (
        patch("market_scout.graph.nodes.build_structured_llm", side_effect=lambda s, temperature=0.0: _FakeStructuredLLM(s, _default_handler_factory(is_clear=True))),
        patch("market_scout.graph.nodes.build_chat_model", return_value=_FakeToolBoundModel(lambda _: [{"name": "search_jobs", "args": {"query": "Rare Quantum Botanist", "country_code": "us", "location": "Nowhere"}, "id": "tc1", "type": "tool_call"}])),
        patch("market_scout.tools.adzuna.fetch_adzuna_postings", return_value=([], 0, "No postings found")),
    ):
        graph = build_scout_graph()
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = graph.invoke({"role": "Rare Quantum Botanist", "location": "Nowhere"}, config=config)

    assert result["retry_count"] == 2
    assert result["computed_metrics"]["relevant_count"] == 0
    assert result["computed_metrics"]["overall_confidence"] == "Low"
    assert result["brief"]["run_notes"]["broadening_retries_used"] == 2


def test_large_postings_over_200_uses_send_batches():
    postings_220 = [_make_posting(i) for i in range(220)]
    batch_counter = [0]

    with (
        patch("market_scout.graph.nodes.build_structured_llm", side_effect=lambda s, temperature=0.0: _FakeStructuredLLM(s, _default_handler_factory(is_clear=True, batch_counter=batch_counter))),
        patch("market_scout.graph.nodes.build_chat_model", return_value=_FakeToolBoundModel(lambda _: [{"name": "search_jobs", "args": {"query": "Data Analyst", "country_code": "in", "location": "Bangalore"}, "id": "tc1", "type": "tool_call"}])),
        patch("market_scout.tools.adzuna.fetch_adzuna_postings", return_value=([JobPosting.model_validate(p) for p in postings_220], 220, None)),
    ):
        graph = build_scout_graph()
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, config=config)

    # 220 postings / BATCH_SIZE (35) = 7 parallel Send batches
    assert batch_counter[0] == 7
    assert result["computed_metrics"]["relevant_count"] == 220


def test_langgraph_store_persists_currency_preference_across_threads():
    postings_20 = [_make_posting(i) for i in range(20)]
    store = InMemoryStore()
    cp = MemorySaver()

    with (
        patch("market_scout.graph.nodes.build_structured_llm", side_effect=lambda s, temperature=0.0: _FakeStructuredLLM(s, _default_handler_factory(is_clear=True))),
        patch("market_scout.graph.nodes.build_chat_model", return_value=_FakeToolBoundModel(lambda _: [{"name": "search_jobs", "args": {"query": "Data Analyst", "country_code": "in", "location": "Bangalore"}, "id": "tc1", "type": "tool_call"}])),
        patch("market_scout.tools.adzuna.fetch_adzuna_postings", return_value=([JobPosting.model_validate(p) for p in postings_20], 20, None)),
    ):
        graph = build_scout_graph(checkpointer=cp, store=store)
        # Run 1 specifies EUR currency
        graph.invoke(
            {"role": "Data Analyst", "location": "Bangalore", "user_id": "harsh", "currency": "EUR"},
            config={"configurable": {"thread_id": "thread-1"}},
        )
        # Run 2 omits currency -> should hydrate EUR from Store
        run2 = graph.invoke(
            {"role": "Data Analyst", "location": "Bangalore", "user_id": "harsh"},
            config={"configurable": {"thread_id": "thread-2"}},
        )

    assert run2["currency"] == "EUR"
    assert any("Store" in a for a in run2["assumptions"])


def test_adzuna_timeout_handled_gracefully():
    with (
        patch("market_scout.tools.adzuna.get_settings") as mock_cfg,
        patch("market_scout.tools.adzuna._request_adzuna_page", side_effect=httpx.ReadTimeout("timeout")),
    ):
        mock_cfg.return_value.adzuna_app_id = "id"
        mock_cfg.return_value.adzuna_app_key = "key"
        postings, total, warning = fetch_adzuna_postings("Data Analyst", "in", "Bangalore")

    assert postings == []
    assert total == 0
    assert warning is not None and "failed" in warning.lower()


def test_low_relevant_count_triggers_broadening_even_with_many_deduped_postings():
    from market_scout.graph.edges import route_after_merge
    state = {
        "computed_metrics": {"relevant_count": 5},
        "retry_count": 0,
    }
    assert route_after_merge(state) == "broaden_search"


def test_missing_llm_structured_fallbacks_keep_clear_request_running():
    postings_20 = [_make_posting(i) for i in range(20)]
    with (
        patch("market_scout.graph.nodes.build_structured_llm", side_effect=RuntimeError("missing LLM")),
        patch("market_scout.graph.nodes.build_chat_model", return_value=_FakeToolBoundModel(lambda _: [{"name": "search_jobs", "args": {"query": "Data Analyst", "country_code": "in", "location": "Bangalore"}, "id": "tc1", "type": "tool_call"}])),
        patch("market_scout.tools.adzuna.fetch_adzuna_postings", return_value=([JobPosting.model_validate(p) for p in postings_20], 20, None)),
    ):
        graph = build_scout_graph()
        result = graph.invoke(
            {"role": "Data Analyst", "location": "Bangalore"},
            config={"configurable": {"thread_id": str(uuid.uuid4())}},
        )

    assert result["is_clear"] is True
    assert result["brief"] is not None
