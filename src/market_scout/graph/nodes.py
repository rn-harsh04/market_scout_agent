"""LangGraph node implementations for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from market_scout.analysis.dedupe import dedupe_postings
from market_scout.analysis.metrics import (
    SKILL_SYNONYMS,
    compute_market_metrics,
    format_number_for_currency,
)
from market_scout.analysis.renderer import render_brief_markdown
from market_scout.config import (
    build_chat_model,
    build_structured_llm,
)
from market_scout.schemas import (
    BatchExtraction,
    ClarificationAssessment,
    ComputedMetrics,
    HiringOutlook,
    JobPosting,
    MarketBrief,
    MarketInsight,
    MarketRecommendations,
    PostingExtraction,
    RunNotes,
    ScoutState,
    SearchPlan,
)
from market_scout.tools.adzuna import (
    ADZUNA_SUPPORTED_COUNTRIES,
    infer_country_code,
    infer_currency,
    search_jobs_tool,
)

VAGUE_REPLY_TOKENS = {
    "",
    "any",
    "anything",
    "not sure",
    "unsure",
    "idk",
    "i don't know",
    "i dont know",
    "up to you",
    "whatever",
    "either",
    "no preference",
    "na",
    "n/a",
    "skip",
}


VAGUE_PHRASES = (
    "not sure",
    "no idea",
    "don't know",
    "dont know",
    "no preference",
    "up to you",
    "whatever",
    "anything",
)


def _is_vague_answer(text: str) -> bool:
    cleaned = re.sub(r"[^a-z0-9\s']", "", (text or "").lower()).strip()
    if cleaned in VAGUE_REPLY_TOKENS or len(cleaned) < 2:
        return True
    words = cleaned.split()
    return len(words) <= 6 and any(phrase in cleaned for phrase in VAGUE_PHRASES)


def _parse_resume_answers(payload: Any, num_questions: int) -> list[str]:
    if payload is None:
        return []
    if isinstance(payload, dict):
        if "answers" in payload and isinstance(payload["answers"], list):
            return [str(x).strip() for x in payload["answers"]]
        if "text" in payload:
            return [str(payload["text"]).strip()]
        return [f"{k}: {v}".strip() for k, v in payload.items()]
    if isinstance(payload, list):
        return [str(x).strip() for x in payload]
    raw = str(payload).strip()
    if num_questions > 1 and "\n" in raw:
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if lines:
            return lines
    return [raw] if raw else []


def intake_request(state: ScoutState, store: Optional[BaseStore] = None) -> dict:
    """Initialize state and hydrate user preferences from LangGraph Store."""
    user_id = (state.get("user_id") or "default_user").strip()
    assumptions: list[str] = list(state.get("assumptions") or [])
    currency = state.get("currency")
    work_mode = state.get("work_mode")

    if store is not None:
        saved = store.get(("users", user_id), "preferences")
        if saved and isinstance(saved.value, dict):
            prefs = saved.value
            if not currency and prefs.get("currency"):
                currency = prefs["currency"]
                assumptions.append(
                    f"Applied saved currency preference '{currency}' from LangGraph Store."
                )
            if not work_mode and prefs.get("work_mode"):
                work_mode = prefs["work_mode"]
                assumptions.append(
                    f"Applied saved work mode preference '{work_mode}' from LangGraph Store."
                )

    return {
        "user_id": user_id,
        "currency": currency,
        "work_mode": work_mode,
        "assumptions": assumptions,
        "retry_count": 0,
        "raw_postings": [],
        "deduped_postings": [],
        "api_warnings": [],
        "clarifying_questions": [],
        "clarification_answers": [],
    }


def assess_clarity(state: ScoutState) -> dict:
    """Determine whether the hiring request is specific enough or needs clarification."""
    role = (state.get("role") or "").strip()
    location = (state.get("location") or "").strip()
    seniority = state.get("seniority") or "not specified"
    work_mode = state.get("work_mode") or "not specified"

    if not role or not location:
        qs = []
        if not role:
            qs.append("What exact job title or specialty are you hiring for?")
        if not location:
            qs.append("Which city, state, or country should this search target?")
        return {
            "is_clear": False,
            "clarifying_questions": qs[:3],
            "assumptions": list(state.get("assumptions") or [])
            + ["Request was missing role or location details."],
        }

    prompt = (
        "You are an expert recruiting strategist assessing whether a hiring request is clear "
        "enough to search a live jobs API directly.\n"
        f"- Role: {role}\n"
        f"- Location: {location}\n"
        f"- Seniority: {seniority}\n"
        f"- Work mode: {work_mode}\n\n"
        "Rules:\n"
        "1. Mark is_clear=True if the role names a concrete specialty (e.g., 'Data Analyst', "
        "'Backend Python Engineer', 'Registered Nurse') AND the location identifies a clear "
        "city/metro or explicit country/remote scope (e.g., 'Bangalore', 'Austin, TX', 'London').\n"
        "2. Mark is_clear=False ONLY if the role is too broad/ambiguous (e.g., 'Engineer', "
        "'Developer', 'Analyst', 'Manager', 'Consultant') OR the location is ambiguous across "
        "metro vs whole state/region (e.g., 'Texas', 'California', 'Remote' without country).\n"
        "3. When is_clear=False, provide 1 to 3 concise, high-impact clarifying questions and "
        "suggested_assumptions in case the user replies vaguely.\n"
        "4. When is_clear=True, questions MUST be empty."
    )

    try:
        llm = build_structured_llm(ClarificationAssessment, temperature=0.0)
        assessment: ClarificationAssessment = llm.invoke(prompt)
    except Exception:
        broad_roles = {"engineer", "developer", "analyst", "manager", "consultant"}
        broad_locations = {"texas", "california", "remote", "united states", "usa"}
        normalized_role = role.strip().lower()
        normalized_location = location.strip().lower()
        is_role_broad = (
            normalized_role in broad_roles
            or len(normalized_role.split()) == 1 and normalized_role in broad_roles
        )
        is_location_broad = (
            normalized_location in broad_locations
            or normalized_location.startswith("remote ")
        )
        assessment = ClarificationAssessment(
            is_clear=not (is_role_broad or is_location_broad),
            reasoning="Deterministic fallback used because structured LLM assessment was unavailable.",
            questions=(
                [
                    f"Could you specify the exact specialty/domain for '{role}'?",
                    f"Should we focus on a specific metro area in '{location}' or the entire region?",
                ]
                if (is_role_broad or is_location_broad)
                else []
            ),
            suggested_assumptions=[
                f"Assumed the most common interpretation of '{role}' and '{location}'."
            ],
        )
    questions = assessment.questions[:3] if not assessment.is_clear else []
    if not assessment.is_clear and not questions:
        questions = [
            f"Could you specify the exact specialty/domain for '{role}'?",
            f"Should we focus on a specific metro area in '{location}' or the entire region?",
        ]

    assumptions = list(state.get("assumptions") or [])
    suggested = assessment.suggested_assumptions if not assessment.is_clear else []

    return {
        "is_clear": assessment.is_clear,
        "clarifying_questions": questions,
        "suggested_assumptions": suggested,
        "assumptions": assumptions,
    }


def clarify_with_user(state: ScoutState) -> dict:
    """Pause the graph using LangGraph interrupt() and resume with user's answers."""
    questions = state.get("clarifying_questions") or []
    resume_payload = interrupt(
        {
            "type": "clarification",
            "role": state.get("role", ""),
            "location": state.get("location", ""),
            "questions": questions,
        }
    )

    answers = _parse_resume_answers(resume_payload, len(questions))
    assumptions = list(state.get("assumptions") or [])

    if not answers or all(_is_vague_answer(a) for a in answers):
        answers = answers or ["(no specific details provided)"]
        suggested = state.get("suggested_assumptions") or []
        if suggested:
            assumptions.extend(suggested)
        else:
            assumptions.append(
                f"User gave a broad/vague clarification reply; proceeded with best-effort "
                f"interpretation of '{state.get('role')}' in '{state.get('location')}'."
            )
    else:
        specific_answers = [answer for answer in answers if not _is_vague_answer(answer)]
        vague_answers = [answer for answer in answers if _is_vague_answer(answer)]
        if specific_answers:
            assumptions.append(
                f"Clarified scope via user input: {'; '.join(specific_answers)}"
            )
        if vague_answers:
            suggested = state.get("suggested_assumptions") or []
            if suggested:
                assumptions.extend(suggested)
            else:
                assumptions.append(
                    "Some clarification replies were vague; proceeded with the closest reasonable assumption."
                )

    return {
        "clarification_answers": answers,
        "assumptions": assumptions,
        "is_clear": True,
    }


def plan_search(state: ScoutState) -> dict:
    """Draft a structured SearchPlan for the jobs API."""
    role = state.get("role", "")
    location = state.get("location", "")
    seniority = state.get("seniority") or "Any"
    work_mode = state.get("work_mode") or "Any"
    questions = state.get("clarifying_questions") or []
    answers = state.get("clarification_answers") or []
    assumptions = state.get("assumptions") or []

    qa_text = "\n".join(
        f"Q: {q} | A: {answers[i] if i < len(answers) else 'N/A'}"
        for i, q in enumerate(questions)
    ) or "None"

    prompt = (
        "Create an optimal Adzuna Jobs API search plan for this hiring request.\n"
        f"- Role: {role}\n"
        f"- Location: {location}\n"
        f"- Seniority: {seniority}\n"
        f"- Work mode: {work_mode}\n"
        f"- Clarifications:\n{qa_text}\n"
        f"- Assumptions: {assumptions}\n\n"
        "Guidelines:\n"
        "- canonical_role: incorporate clarified specialty & seniority if provided.\n"
        "- title_variants: 2 to 4 clean job titles actually used on job boards.\n"
        "- country_code: 2-letter Adzuna country code (e.g. 'us', 'in', 'gb', 'ca', 'au', 'de', 'sg').\n"
        "- location_query: city or state name (e.g., 'Bangalore', 'Austin, Texas', or '' for nationwide).\n"
        "- max_days_old: 30 by default.\n"
        "- target_postings: 50 by default."
    )

    try:
        llm = build_structured_llm(SearchPlan, temperature=0.0)
        plan: SearchPlan = llm.invoke(prompt)
    except Exception:
        cc = infer_country_code(location)
        plan = SearchPlan(
            canonical_role=role,
            title_variants=[role],
            location_query=location,
            country_code=cc,
            max_days_old=30,
            target_postings=50,
            rationale="Deterministic fallback plan because structured search planning was unavailable.",
        )

    cc = plan.country_code.lower().strip()
    if cc not in ADZUNA_SUPPORTED_COUNTRIES:
        cc = infer_country_code(location)
    plan.country_code = cc
    if not plan.title_variants:
        plan.title_variants = [plan.canonical_role or role]

    currency = state.get("currency") or infer_currency(cc)
    return {
        "search_plan": plan.model_dump(),
        "currency": currency,
    }


def review_plan(state: ScoutState) -> dict:
    """Optional second HITL pause letting the user approve or edit the search plan."""
    plan_dict = dict(state.get("search_plan") or {})
    resume_payload = interrupt(
        {
            "type": "plan_review",
            "search_plan": plan_dict,
        }
    )

    assumptions = list(state.get("assumptions") or [])
    if isinstance(resume_payload, dict):
        edits = resume_payload.get("edits") if isinstance(resume_payload.get("edits"), dict) else resume_payload
        changed = False
        for key in (
            "canonical_role",
            "title_variants",
            "location_query",
            "country_code",
            "max_days_old",
            "target_postings",
        ):
            if key in edits and edits[key] not in (None, "", []):
                plan_dict[key] = edits[key]
                changed = True
        if isinstance(plan_dict.get("country_code"), str):
            cc = plan_dict["country_code"].lower().strip()
            if cc in ADZUNA_SUPPORTED_COUNTRIES:
                plan_dict["country_code"] = cc
            else:
                plan_dict["country_code"] = infer_country_code(
                    plan_dict.get("location_query") or state.get("location", "")
                )
        try:
            plan_dict["max_days_old"] = max(1, min(int(plan_dict.get("max_days_old") or 30), 90))
            plan_dict["target_postings"] = max(10, min(int(plan_dict.get("target_postings") or 50), 250))
            plan_dict = SearchPlan.model_validate(plan_dict).model_dump()
        except Exception:
            assumptions.append("Invalid search-plan edits were ignored; retained the validated proposed plan.")
            plan_dict = dict(state.get("search_plan") or {})
        assumptions.append(
            "User reviewed and customized the search plan before fetching."
            if changed
            else "User approved the search plan before fetching."
        )
    else:
        assumptions.append("User approved the search plan before fetching.")

    return {
        "search_plan": plan_dict,
        "assumptions": assumptions,
    }


def fetch_postings(state: ScoutState) -> dict:
    """Use an LLM bound to @tool search_jobs to fetch postings, then deduplicate."""
    plan = SearchPlan.model_validate(state["search_plan"])
    retry_count = int(state.get("retry_count") or 0)
    existing_raw = [JobPosting.model_validate(p) for p in (state.get("raw_postings") or [])]
    warnings = list(state.get("api_warnings") or [])

    try:
        llm_with_tools = build_chat_model(temperature=0.0).bind_tools([search_jobs_tool])
        system_msg = SystemMessage(
            content=(
                "You are a jobs-search tool caller. Call search_jobs for the supplied plan "
                "using the plan's title variants, country, location, and date window."
            )
        )
        user_msg = HumanMessage(
            content=json.dumps(
                {
                    "canonical_role": plan.canonical_role,
                    "title_variants": plan.title_variants,
                    "country_code": plan.country_code,
                    "location": plan.location_query,
                    "max_days_old": plan.max_days_old,
                    "target_postings": plan.target_postings,
                }
            )
        )
        ai_msg = llm_with_tools.invoke([system_msg, user_msg])
        tool_calls = list(getattr(ai_msg, "tool_calls", None) or [])
    except Exception as exc:
        warnings.append(f"Tool-calling model failed ({exc}); executed deterministic fallback search.")
        tool_calls = []

    # Safety fallback if model fails or returns no tool calls
    if not tool_calls:
        if not any("deterministic fallback search" in w for w in warnings):
            warnings.append("Model returned no tool calls; executed deterministic fallback search.")
        tool_calls = [
            {
                "name": "search_jobs",
                "args": {
                    "query": variant,
                    "country_code": plan.country_code,
                    "location": plan.location_query,
                    "max_days_old": plan.max_days_old,
                    "page": 1,
                    "results_per_page": 50,
                },
                "id": f"fallback_call_{idx + 1}",
                "type": "tool_call",
            }
            for idx, variant in enumerate(plan.title_variants[:2] or [plan.canonical_role])
        ]

    newly_fetched: list[JobPosting] = []
    for tc in tool_calls[:5]:
        try:
            result = search_jobs_tool.invoke(tc)
            if isinstance(result, ToolMessage):
                artifact = result.artifact or []
                try:
                    summary = json.loads(result.content) if isinstance(result.content, str) else {}
                    if summary.get("warning"):
                        warnings.append(str(summary["warning"]))
                except Exception:
                    pass
            elif isinstance(result, tuple) and len(result) == 2:
                artifact = result[1] or []
            else:
                artifact = []

            for item in artifact:
                newly_fetched.append(JobPosting.model_validate(item))
        except Exception as exc:
            warnings.append(f"Tool execution failed for {tc.get('args')}: {exc}")

    combined_raw = existing_raw + newly_fetched
    deduped = dedupe_postings(combined_raw)

    # Deduplicate warning strings while preserving order
    unique_warnings = list(dict.fromkeys(warnings))

    return {
        "raw_postings": [p.model_dump() for p in combined_raw],
        "deduped_postings": [p.model_dump() for p in deduped],
        "api_warnings": unique_warnings,
    }


def broaden_search(state: ScoutState) -> dict:
    """Widen search parameters when too few postings were found (at most twice)."""
    plan = SearchPlan.model_validate(state["search_plan"])
    next_retry = int(state.get("retry_count") or 0) + 1
    assumptions = list(state.get("assumptions") or [])

    if next_retry == 1:
        prompt = (
            "The initial job search returned too few postings. Broaden the search plan:\n"
            f"- Current plan: {plan.model_dump_json()}\n"
            "Instructions:\n"
            "- Add broader adjacent title_variants (simpler 2-word keywords).\n"
            "- Increase max_days_old to 60.\n"
            "- If location_query is a narrow neighborhood/suburb, widen to the metro/state.\n"
            "- Keep country_code accurate."
        )
    else:
        prompt = (
            "Second broadening retry: still too few postings. Broaden maximally:\n"
            f"- Current plan: {plan.model_dump_json()}\n"
            "Instructions:\n"
            "- Use broad core title keywords in title_variants.\n"
            "- Set location_query to '' (country-wide) so we capture national/remote supply.\n"
            "- Set max_days_old to 90."
        )

    try:
        llm = build_structured_llm(SearchPlan, temperature=0.0)
        widened: SearchPlan = llm.invoke(prompt)
    except Exception:
        variants = [plan.canonical_role] + [
            variant for variant in plan.title_variants if variant != plan.canonical_role
        ]
        widened = SearchPlan(
            canonical_role=plan.canonical_role,
            title_variants=variants[:4],
            location_query=plan.location_query if next_retry == 1 else "",
            country_code=plan.country_code,
            max_days_old=60 if next_retry == 1 else 90,
            target_postings=plan.target_postings,
            rationale="Deterministic fallback broadening used when structured planning was unavailable.",
        )

    cc = widened.country_code.lower().strip()
    if cc not in ADZUNA_SUPPORTED_COUNTRIES:
        cc = plan.country_code
    widened.country_code = cc

    if next_retry == 1:
        widened.max_days_old = max(widened.max_days_old, 60)
        assumptions.append(
            f"Retry 1: Broadened title variants ({', '.join(widened.title_variants[:3])}) "
            f"and extended window to {widened.max_days_old} days."
        )
    else:
        widened.location_query = ""
        widened.max_days_old = 90
        assumptions.append(
            f"Retry 2: Expanded search nationwide ({cc.upper()}) over 90 days due to low local volume."
        )

    return {
        "search_plan": widened.model_dump(),
        "retry_count": next_retry,
        "assumptions": assumptions,
    }


def _heuristic_batch_fallback(
    batch_index: int,
    postings: list[dict],
    role: str = "",
    location: str = "",
) -> BatchExtraction:
    """Deterministic fallback if LLM structured extraction fails on a batch."""
    known_skills = sorted(set(SKILL_SYNONYMS.values()))
    extractions: list[PostingExtraction] = []
    for raw in postings:
        p = JobPosting.model_validate(raw)
        hay = f"{p.title} {p.description_snippet}".lower()
        found = [sk for sk in known_skills if re.search(rf"\b{re.escape(sk.lower())}\b", hay)]
        role_tokens = {
            token
            for token in re.findall(r"[a-z0-9+#]+", role.lower())
            if token not in {"the", "and", "or", "with", "for", "senior", "junior", "mid"}
        }
        job_text = f"{p.title} {p.description_snippet}".lower()
        is_relevant = True
        if role_tokens:
            matched = [token for token in role_tokens if token in job_text]
            is_relevant = len(matched) >= min(2, len(role_tokens))
        extractions.append(
            PostingExtraction(
                posting_id=p.posting_id,
                is_relevant=is_relevant,
                relevance_reason=(
                    "Heuristic fallback kept likely role match."
                    if is_relevant
                    else "Heuristic fallback marked posting off-target."
                ),
                canonical_skills=found[:10],
                pay_period_hint="unknown",
            )
        )
    return BatchExtraction(batch_index=batch_index, extractions=extractions)


def analyse_batch(payload: dict) -> dict:
    """Parallel Send worker: filter relevance and extract canonical skills per posting."""
    batch_index = int(payload["batch_index"])
    postings_raw: list[dict] = payload["postings"]
    role = payload.get("role", "")
    location = payload.get("location", "")
    seniority = payload.get("seniority") or "Any"
    clarification_context = payload.get("clarification_context") or "None"

    compact_items = []
    for raw in postings_raw:
        p = JobPosting.model_validate(raw)
        compact_items.append(
            {
                "posting_id": p.posting_id,
                "title": p.title,
                "company": p.company,
                "location": p.location,
                "salary_min": p.salary_min,
                "salary_max": p.salary_max,
                "snippet": p.description_snippet[:400],
            }
        )

    prompt = (
        f"You are evaluating batch #{batch_index} of job postings for:\n"
        f"- Requested role: {role} (Seniority: {seniority})\n"
        f"- Location: {location}\n"
        f"- Clarifications: {clarification_context}\n\n"
        "For EVERY posting in the JSON array below, return a PostingExtraction with:\n"
        "1. posting_id (exact match)\n"
        "2. is_relevant: True if the job genuinely matches the target role, False if clearly off-target.\n"
        "3. canonical_skills: deduplicated normalized skills required/preferred in that posting "
        "(e.g., merge 'Postgres'/'PostgreSQL' -> 'PostgreSQL', 'PowerBI'/'Power BI' -> 'Power BI').\n"
        "4. pay_period_hint: 'hourly', 'daily', 'monthly', 'annual', or 'unknown' based on text cues.\n\n"
        f"Postings:\n{json.dumps(compact_items)}"
    )

    try:
        llm = build_structured_llm(BatchExtraction, temperature=0.0)
        result: BatchExtraction = llm.invoke(prompt)
        result.batch_index = batch_index
        # Fill in any postings omitted by the LLM with deterministic extraction
        seen_ids = {ext.posting_id for ext in result.extractions}
        missing = [raw for raw in postings_raw if raw.get("posting_id") not in seen_ids]
        if missing:
            fallback = _heuristic_batch_fallback(
                batch_index,
                missing,
                role=role,
                location=location,
            )
            result.extractions.extend(fallback.extractions)
    except Exception:
        result = _heuristic_batch_fallback(
            batch_index,
            postings_raw,
            role=role,
            location=location,
        )

    return {"batch_results": [result.model_dump()]}


def merge_and_compute(state: ScoutState) -> dict:
    """Merge parallel batch extractions and compute exact grounded metrics in Python."""
    raw_count = len(state.get("raw_postings") or [])
    deduped = [
        JobPosting.model_validate(p)
        for p in (state.get("deduped_postings") or [])
    ]
    batches = [BatchExtraction.model_validate(b) for b in (state.get("batch_results") or [])]

    metrics = compute_market_metrics(
        raw_count=raw_count,
        deduped_postings=deduped,
        batch_results=batches,
        target_currency=state.get("currency"),
    )
    return {"computed_metrics": metrics.model_dump()}


def _salary_evidence_text(metrics: ComputedMetrics) -> tuple[str, str]:
    """Render compensation evidence and recommendation from computed salary metrics."""
    disclosed = metrics.salary_disclosed_count
    rate = metrics.salary_disclosure_rate
    currency = metrics.salary_currency
    if (
        metrics.salary_median is None
        or metrics.salary_p25 is None
        or metrics.salary_p75 is None
        or metrics.salary_min is None
        or metrics.salary_max is None
    ):
        finding = (
            f"{disclosed} of {metrics.relevant_count} relevant postings "
            f"({rate:.1%}) disclose pay, but there is not enough valid salary data "
            "to calculate a median or middle-50% range."
        )
        recommendation = (
            f"Insufficient reliable disclosed pay data ({currency}); benchmark locally "
            "before publishing a salary band."
        )
        return finding, recommendation

    median = format_number_for_currency(metrics.salary_median, currency)
    p25 = format_number_for_currency(metrics.salary_p25, currency)
    p75 = format_number_for_currency(metrics.salary_p75, currency)
    salary_min = format_number_for_currency(metrics.salary_min, currency)
    salary_max = format_number_for_currency(metrics.salary_max, currency)
    caveat = (
        " Treat as directional because fewer than 10 postings disclose pay."
        if disclosed < 10
        else ""
    )
    finding = (
        f"{disclosed} of {metrics.relevant_count} relevant postings ({rate:.1%}) disclose "
        f"pay. Annual median: {currency} {median}; middle 50%: {currency} {p25}–{currency} "
        f"{p75}; observed range: {currency} {salary_min}–{currency} {salary_max}."
        f"{caveat}"
    )
    recommendation = (
        f"{currency} {p25}–{p75}/year (median {currency} {median}; based on "
        f"{disclosed} disclosed postings)."
        f"{caveat}"
    )
    return finding, recommendation


def write_brief(state: ScoutState, store: Optional[BaseStore] = None) -> dict:
    """Synthesize the final structured MarketBrief grounded in ComputedMetrics."""
    metrics = ComputedMetrics.model_validate(state["computed_metrics"])
    plan = SearchPlan.model_validate(state["search_plan"])
    brief_location = plan.location_query or state.get("location", "")
    deduped = [JobPosting.model_validate(p) for p in (state.get("deduped_postings") or [])]
    sample_map = {p.posting_id: p for p in deduped}
    evidence_samples = [
        {
            "posting_id": pid,
            "title": sample_map[pid].title,
            "company": sample_map[pid].company,
            "location": sample_map[pid].location,
            "salary_min": sample_map[pid].salary_min,
            "salary_max": sample_map[pid].salary_max,
            "predicted": sample_map[pid].salary_is_predicted,
        }
        for pid in metrics.evidence_sample_ids
        if pid in sample_map
    ]

    questions = state.get("clarifying_questions") or []
    answers = state.get("clarification_answers") or []
    assumptions = list(state.get("assumptions") or [])
    warnings = list(state.get("api_warnings") or [])
    retry_count = int(state.get("retry_count") or 0)

    if retry_count >= 2 and metrics.relevant_count < 15:
        assumptions.append(
            f"Proceeded after exhausting {retry_count} search-broadening retries with "
            f"{metrics.relevant_count} relevant posting(s)."
        )

    prompt = (
        "You are a senior Customer Success Intelligence analyst at Joveo writing a concise, "
        "evidence-backed Talent Market Brief for a client.\n\n"
        f"Role: {plan.canonical_role}\n"
        f"Location: {brief_location}\n"
        f"Computed Metrics (GROUND TRUTH — DO NOT INVENT OR ALTER ANY NUMBER):\n"
        f"{metrics.model_dump_json(indent=2)}\n\n"
        f"Evidence Sample Postings:\n{json.dumps(evidence_samples, indent=2)}\n\n"
        f"Run Context:\n"
        f"- Clarifying questions asked: {questions}\n"
        f"- User answers: {answers}\n"
        f"- Broadening retries used: {retry_count}\n"
        f"- Assumptions: {assumptions}\n"
        f"- API warnings: {warnings}\n\n"
        "Strict Rules:\n"
        "1. Every numeric claim (posting counts, median/IQR salaries, disclosure %, skill counts) "
        "MUST match ComputedMetrics exactly.\n"
        "2. Insights (3 to 6 items) MUST cover Demand & Volume, Compensation, and Skills, and each "
        "insight MUST carry the matching confidence tag ('High'/'Medium'/'Low') and exact posting_count.\n"
        "3. If salary_disclosed_count == 0 or pay_confidence == 'Low', clearly state the caveat in "
        "Compensation insight and recommendations.salary_band.\n"
        "4. Hiring outlook rating MUST be one of 'Favourable', 'Competitive', or 'Hard to fill' with a one-line reason.\n"
        "5. Populate run_notes accurately with questions_asked, user_answers, postings_fetched_deduped, "
        "postings_analysed_relevant, broadening_retries_used, assumptions, and data_limitations.\n"
        + (
            "6. Format all INR salary numbers using Indian numbering (lakhs/crores grouping, "
            "e.g., 14,50,000 instead of 1,450,000)."
            if (metrics.salary_currency or "").upper() == "INR"
            else "6. Format salary numbers using standard international thousands grouping (e.g., 150,000)."
        )
    )

    try:
        llm = build_structured_llm(MarketBrief, temperature=0.1)
        brief: MarketBrief = llm.invoke(prompt)
        strongest_skill_count = max(
            (skill.posting_count for skill in metrics.top_skills),
            default=0,
        )
        category_grounding = {
            "Demand & Volume": (
                metrics.overall_confidence,
                metrics.relevant_count,
                f"Based on {metrics.relevant_count} relevant postings.",
            ),
            "Compensation": (
                metrics.pay_confidence,
                metrics.salary_disclosed_count,
                f"Based on {metrics.salary_disclosed_count} employer-disclosed salaries.",
            ),
            "Skills": (
                metrics.skills_confidence,
                strongest_skill_count,
                f"Based on the most-requested skill appearing in {strongest_skill_count} distinct postings.",
            ),
            "Market Dynamics": (
                metrics.overall_confidence,
                metrics.relevant_count,
                f"Based on {metrics.relevant_count} relevant postings.",
            ),
        }
        for insight in brief.insights:
            if insight.category in category_grounding:
                confidence, posting_count, rationale = category_grounding[insight.category]
                insight.confidence = confidence
                insight.posting_count = posting_count
                insight.confidence_rationale = rationale
        compensation_finding, salary_band = _salary_evidence_text(metrics)
        compensation_insight = next(
            insight for insight in brief.insights if insight.category == "Compensation"
        )
        compensation_insight.finding = compensation_finding
        brief.recommendations.salary_band = salary_band
        covered = {insight.category for insight in brief.insights}
        if not {"Demand & Volume", "Compensation", "Skills"} <= covered:
            raise RuntimeError("Structured brief omitted a required market dimension")
        # Enforce deterministic run_notes counts so they can never drift
        brief.run_notes.questions_asked = questions
        brief.run_notes.user_answers = answers
        brief.run_notes.postings_fetched_deduped = metrics.total_deduped
        brief.run_notes.postings_analysed_relevant = metrics.relevant_count
        brief.run_notes.broadening_retries_used = retry_count
    except Exception as exc:
        # Deterministic fallback brief if LLM generation fails
        brief = _fallback_brief(
            role=plan.canonical_role,
            location=brief_location,
            metrics=metrics,
            questions=questions,
            answers=answers,
            retry_count=retry_count,
            assumptions=assumptions,
            warnings=warnings + [f"Fallback brief used due to LLM error: {exc}"],
        )

    markdown = render_brief_markdown(brief)

    # Persist user preferences in LangGraph Store across runs
    if store is not None:
        user_id = state.get("user_id") or "default_user"
        prefs: dict[str, Any] = {}
        if state.get("currency"):
            prefs["currency"] = state["currency"]
        if state.get("work_mode"):
            prefs["work_mode"] = state["work_mode"]
        if prefs:
            store.put(("users", user_id), "preferences", prefs)

    return {
        "brief": brief.model_dump(),
        "brief_markdown": markdown,
    }


def _fallback_brief(
    role: str,
    location: str,
    metrics: ComputedMetrics,
    questions: list[str],
    answers: list[str],
    retry_count: int,
    assumptions: list[str],
    warnings: list[str],
) -> MarketBrief:
    top_skills = [s.skill for s in metrics.top_skills[:5]] or [role]
    if metrics.salary_median is not None and metrics.salary_p25 is not None and metrics.salary_p75 is not None:
        curr = metrics.salary_currency
        p25_str = format_number_for_currency(metrics.salary_p25, curr)
        p75_str = format_number_for_currency(metrics.salary_p75, curr)
        med_str = format_number_for_currency(metrics.salary_median, curr)
        band = f"{curr} {p25_str} – {p75_str}/year (median {med_str})"
    else:
        band = f"Insufficient disclosed pay data ({metrics.salary_currency}); benchmark locally before publishing."

    return MarketBrief(
        role_title=role,
        location=location,
        summary=(
            f"Analysed {metrics.relevant_count} relevant {role} postings in {location} "
            f"out of {metrics.total_deduped} deduplicated listings. "
            f"Evidence confidence is {metrics.overall_confidence}."
        ),
        insights=[
            MarketInsight(
                category="Demand & Volume",
                finding=f"{metrics.relevant_count} relevant postings identified ({metrics.recent_30d_count} within 30 days).",
                confidence=metrics.overall_confidence,
                posting_count=metrics.relevant_count,
                confidence_rationale=f"Based on {metrics.relevant_count} relevant postings.",
            ),
            MarketInsight(
                category="Compensation",
                finding=(
                    f"{metrics.salary_disclosed_count} postings ({metrics.salary_disclosure_rate:.0%}) "
                    f"disclose employer pay; {band}."
                ),
                confidence=metrics.pay_confidence,
                posting_count=metrics.salary_disclosed_count,
                confidence_rationale=f"Based on {metrics.salary_disclosed_count} pay-disclosing postings.",
            ),
            MarketInsight(
                category="Skills",
                finding=f"Most requested skills: {', '.join(top_skills)}.",
                confidence=metrics.skills_confidence,
                posting_count=metrics.relevant_count,
                confidence_rationale="Counted at most once per relevant posting.",
            ),
        ],
        recommendations=MarketRecommendations(
            suggested_job_title=role,
            salary_band=band,
            top_skills_to_lead=top_skills,
            ad_copy_tip="Lead with concrete day-one tools and transparent compensation to boost apply rate.",
        ),
        hiring_outlook=HiringOutlook(
            rating=(
                "Favourable"
                if metrics.relevant_count >= 30 and metrics.pay_confidence == "High"
                else "Hard to fill"
                if metrics.relevant_count < 10
                else "Competitive"
            ),
            reason=(
                f"{metrics.relevant_count} active relevant listings with "
                f"{metrics.salary_disclosed_count} pay-disclosing postings across employers in {location}."
            ),
        ),
        run_notes=RunNotes(
            questions_asked=questions,
            user_answers=answers,
            postings_fetched_deduped=metrics.total_deduped,
            postings_analysed_relevant=metrics.relevant_count,
            broadening_retries_used=retry_count,
            assumptions=assumptions,
            data_limitations=warnings + metrics.salary_notes,
        ),
    )
