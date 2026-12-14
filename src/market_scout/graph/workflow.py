"""Compiled LangGraph StateGraph for the Talent Market Scout Agent."""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from market_scout.graph.edges import (
    route_after_assess,
    route_after_fetch,
    route_after_merge,
    route_after_plan,
)
from market_scout.graph.nodes import (
    analyse_batch,
    assess_clarity,
    broaden_search,
    clarify_with_user,
    fetch_postings,
    intake_request,
    merge_and_compute,
    plan_search,
    review_plan,
    write_brief,
)
from market_scout.schemas import ScoutState


def build_scout_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake_request", intake_request)
    builder.add_node("assess_clarity", assess_clarity)
    builder.add_node("clarify_with_user", clarify_with_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("review_plan", review_plan)
    builder.add_node("fetch_postings", fetch_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyse_batch", analyse_batch)
    builder.add_node("merge_and_compute", merge_and_compute)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "intake_request")
    builder.add_edge("intake_request", "assess_clarity")

    builder.add_conditional_edges(
        "assess_clarity",
        route_after_assess,
        {
            "clarify_with_user": "clarify_with_user",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify_with_user", "plan_search")

    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {
            "review_plan": "review_plan",
            "fetch_postings": "fetch_postings",
        },
    )
    builder.add_edge("review_plan", "fetch_postings")

    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        ["broaden_search", "analyse_batch", "merge_and_compute"],
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse_batch", "merge_and_compute")
    builder.add_conditional_edges(
        "merge_and_compute",
        route_after_merge,
        {
            "broaden_search": "broaden_search",
            "write_brief": "write_brief",
        },
    )
    builder.add_edge("write_brief", END)

    cp = checkpointer if checkpointer is not None else MemorySaver()
    st = store if store is not None else InMemoryStore()
    return builder.compile(checkpointer=cp, store=st)
