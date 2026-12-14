"""Typed graph state and Pydantic output schemas for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    """Normalized representation of a job posting returned by the jobs API."""

    posting_id: str
    title: str
    company: str = "Unknown Employer"
    location: str = ""
    country_code: str = "us"
    created: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    currency: str = "USD"
    contract_type: str | None = None
    contract_time: str | None = None
    redirect_url: str = ""
    description_snippet: str = ""
    source_query: str = ""


class ClarificationAssessment(BaseModel):
    """Structured decision on whether the hiring request needs user clarification."""

    is_clear: bool = Field(
        description="True if role specialty and geographic scope are specific enough to search directly."
    )
    reasoning: str = Field(
        description="Brief explanation of why the request is clear or ambiguous."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 concise, targeted clarifying questions if is_clear is False; empty otherwise.",
    )
    suggested_assumptions: list[str] = Field(
        default_factory=list,
        description="Default assumptions if user provides a vague answer.",
    )


class SearchPlan(BaseModel):
    """Structured search plan used to guide tool calling against the jobs API."""

    canonical_role: str = Field(description="Normalized role title being researched.")
    title_variants: list[str] = Field(
        description="2 to 4 realistic job title search variants."
    )
    location_query: str = Field(
        description="City, state, or region string to pass to the jobs API (empty string for country-wide)."
    )
    country_code: str = Field(
        description="Lowercase ISO-like 2-letter Adzuna country code, e.g., us, in, gb, ca, au, de."
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        le=90,
        description="Maximum age of postings in days.",
    )
    target_postings: int = Field(
        default=50,
        ge=10,
        le=250,
        description="Target number of deduplicated postings to gather.",
    )
    remote_only: bool = Field(default=False)
    rationale: str = Field(description="Why this plan fits the hiring request.")


class PostingExtraction(BaseModel):
    """LLM extraction for a single posting inside a batch."""

    posting_id: str
    is_relevant: bool = Field(
        description="True if the posting genuinely matches the requested role and seniority scope."
    )
    relevance_reason: str = Field(
        description="Very short reason (under 15 words) for relevance decision."
    )
    canonical_skills: list[str] = Field(
        default_factory=list,
        description=(
            "Deduplicated list of canonical skills mentioned in this posting "
            "(merge spelling variants like 'Postgres'/'PostgreSQL' -> 'PostgreSQL', "
            "'PowerBI'/'Power BI' -> 'Power BI', 'JS' -> 'JavaScript')."
        ),
    )
    pay_period_hint: Literal["annual", "monthly", "hourly", "daily", "unknown"] = Field(
        default="unknown",
        description="Detected pay period from title/description if salary appears non-annual.",
    )


class BatchExtraction(BaseModel):
    """Structured output for one parallel Send batch of job postings."""

    batch_index: int
    extractions: list[PostingExtraction] = Field(default_factory=list)


class EmployerCount(BaseModel):
    company: str
    count: int


class SkillCount(BaseModel):
    skill: str
    posting_count: int
    share_pct: float


class ComputedMetrics(BaseModel):
    """Deterministic metrics computed in Python from relevant postings."""

    total_fetched_raw: int
    total_deduped: int
    relevant_count: int
    irrelevant_filtered_count: int
    recent_7d_count: int
    recent_30d_count: int
    top_employers: list[EmployerCount] = Field(default_factory=list)
    salary_disclosed_count: int
    salary_disclosure_rate: float
    salary_currency: str
    salary_min: float | None = None
    salary_p25: float | None = None
    salary_median: float | None = None
    salary_p75: float | None = None
    salary_max: float | None = None
    salary_notes: list[str] = Field(default_factory=list)
    top_skills: list[SkillCount] = Field(default_factory=list)
    overall_confidence: Literal["High", "Medium", "Low"]
    pay_confidence: Literal["High", "Medium", "Low"]
    skills_confidence: Literal["High", "Medium", "Low"]
    evidence_sample_ids: list[str] = Field(default_factory=list)


class MarketInsight(BaseModel):
    """A single evidence-backed market finding."""

    category: Literal["Demand & Volume", "Compensation", "Skills", "Market Dynamics"]
    finding: str = Field(description="Specific, evidence-backed insight for the client.")
    confidence: Literal["High", "Medium", "Low"]
    posting_count: int = Field(
        ge=0,
        description="Exact number of relevant postings supporting this insight.",
    )
    confidence_rationale: str = Field(
        description="Short note explaining why this confidence tag applies."
    )


class MarketRecommendations(BaseModel):
    suggested_job_title: str
    salary_band: str
    top_skills_to_lead: list[str] = Field(min_length=1, max_length=8)
    ad_copy_tip: str


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="One-line justification grounded in the metrics.")


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    user_answers: list[str] = Field(default_factory=list)
    postings_fetched_deduped: int
    postings_analysed_relevant: int
    broadening_retries_used: int
    assumptions: list[str] = Field(default_factory=list)
    data_limitations: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured Talent Market Brief produced for a CSM/client."""

    role_title: str
    location: str
    summary: str = Field(description="2 to 3 crisp sentences summarizing the market.")
    insights: list[MarketInsight] = Field(min_length=3, max_length=6)
    recommendations: MarketRecommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


class ScoutState(TypedDict, total=False):
    """Typed LangGraph state schema for the Talent Market Scout Agent."""

    # 1. Input request & user identity
    user_id: str
    role: str
    location: str
    seniority: str | None
    work_mode: str | None
    currency: str | None
    approve_plan_pause: bool

    # 2. Step 2 HITL clarification state
    is_clear: bool
    clarifying_questions: list[str]
    clarification_answers: list[str]
    suggested_assumptions: list[str]
    assumptions: list[str]

    # 3. Step 3 Search planning & tool-calling fetch loop
    search_plan: dict
    raw_postings: list[dict]
    deduped_postings: list[dict]
    retry_count: int
    api_warnings: list[str]

    # 4. Step 4 Parallel batch analysis (Send) + deterministic merge
    batch_results: Annotated[list[dict], operator.add]
    computed_metrics: dict

    # 5. Step 5 Final structured output
    brief: dict
    brief_markdown: str
