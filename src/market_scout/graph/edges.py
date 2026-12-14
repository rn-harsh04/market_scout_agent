"""Conditional routing functions and LangGraph Send fan-out for batch analysis."""

from __future__ import annotations

from langgraph.types import Send

from market_scout.config import BATCH_SIZE, MAX_BROADEN_RETRIES, MIN_POSTINGS_TARGET
from market_scout.schemas import ScoutState


def route_after_assess(state: ScoutState) -> str:
    """Route to HITL clarification if ambiguous, else directly to search planning."""
    if not state.get("is_clear", False):
        return "clarify_with_user"
    return "plan_search"


def route_after_plan(state: ScoutState) -> str:
    """Optionally pause for search plan review before calling the jobs API."""
    if state.get("approve_plan_pause", False):
        return "review_plan"
    return "fetch_postings"


def route_after_fetch(state: ScoutState) -> str | list[Send]:
    """Retry broadening up to twice if too few postings; otherwise fan out analysis batches."""
    deduped = state.get("deduped_postings") or []
    retry_count = int(state.get("retry_count") or 0)

    if len(deduped) < MIN_POSTINGS_TARGET and retry_count < MAX_BROADEN_RETRIES:
        return "broaden_search"

    if not deduped:
        # Zero postings even after retries: skip batch Send and compute empty-state metrics cleanly
        return "merge_and_compute"

    capped = deduped
    questions = state.get("clarifying_questions") or []
    answers = state.get("clarification_answers") or []
    clar_ctx = "; ".join(
        f"{q} -> {answers[i] if i < len(answers) else 'N/A'}"
        for i, q in enumerate(questions)
    ) or "None"

    role = (state.get("search_plan") or {}).get("canonical_role") or state.get("role", "")
    location = state.get("location", "")
    seniority = state.get("seniority")

    sends: list[Send] = []
    for batch_idx, start in enumerate(range(0, len(capped), BATCH_SIZE)):
        chunk = capped[start : start + BATCH_SIZE]
        sends.append(
            Send(
                "analyse_batch",
                {
                    "batch_index": batch_idx,
                    "postings": chunk,
                    "role": role,
                    "location": location,
                    "seniority": seniority,
                    "clarification_context": clar_ctx,
                },
            )
        )
    return sends


def route_after_merge(state: ScoutState) -> str:
    """Retry broadening if the analysed sample contains too few relevant postings."""
    metrics = state.get("computed_metrics") or {}
    relevant_count = int(metrics.get("relevant_count") or 0)
    retry_count = int(state.get("retry_count") or 0)
    if relevant_count < MIN_POSTINGS_TARGET and retry_count < MAX_BROADEN_RETRIES:
        return "broaden_search"
    return "write_brief"
