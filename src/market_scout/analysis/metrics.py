"""Deterministic market metric computations with strict traceability."""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timedelta, timezone

from market_scout.config import compute_pay_confidence, compute_volume_confidence
from market_scout.schemas import (
    BatchExtraction,
    ComputedMetrics,
    EmployerCount,
    JobPosting,
    PostingExtraction,
    SkillCount,
)

# Deterministic synonym safeguard on top of LLM batch skill normalization
SKILL_SYNONYMS: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "google sheets": "Google Sheets",
    "sql server": "SQL Server",
    "mssql": "SQL Server",
    "t-sql": "SQL",
    "tsql": "SQL",
    "mysql": "MySQL",
    "amazon web services": "AWS",
    "aws": "AWS",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "gcp": "GCP",
    "microsoft azure": "Azure",
    "azure": "Azure",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "python 3": "Python",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "scikit learn": "Scikit-learn",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "tf": "TensorFlow",
    "tensorflow": "TensorFlow",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "react.js": "React",
    "reactjs": "React",
    "react": "React",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
}

CURRENCY_MULTIPLIER_TO_ANNUAL = {
    "hourly": 2080.0,
    "daily": 260.0,
    "monthly": 12.0,
    "annual": 1.0,
}

HOURLY_PATTERN = re.compile(r"(\bper\s+hour\b|/hr\b|/hour\b|\bhourly\b)", re.IGNORECASE)
DAILY_PATTERN = re.compile(r"(\bper\s+day\b|/day\b|\bdaily\b)", re.IGNORECASE)
MONTHLY_PATTERN = re.compile(r"(\bper\s+month\b|/mo\b|/month\b|\bmonthly\b|\bp\.m\.\b)", re.IGNORECASE)


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize common skill spelling variants."""
    cleaned = re.sub(r"\s+", " ", (raw_skill or "").strip())
    if not cleaned:
        return ""
    return SKILL_SYNONYMS.get(cleaned.lower(), cleaned)


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Compute linear-interpolated percentile (0 <= p <= 100) on sorted values."""
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty list.")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def _detect_pay_period(posting: JobPosting, llm_hint: str) -> str:
    text = f"{posting.title} {posting.description_snippet}"
    if HOURLY_PATTERN.search(text):
        return "hourly"
    if DAILY_PATTERN.search(text):
        return "daily"
    if MONTHLY_PATTERN.search(text):
        return "monthly"
    if llm_hint in {"hourly", "daily", "monthly", "annual"}:
        return llm_hint

    # Magnitude heuristics when API omits period metadata
    mid = _raw_midpoint(posting)
    if mid is None:
        return "unknown"
    curr = (posting.currency or "USD").upper()
    if curr == "INR":
        if mid < 1_500:
            return "hourly"
        if mid < 120_000:
            return "monthly"
        return "annual"
    else:
        if mid < 200:
            return "hourly"
        if mid < 1_500:
            return "daily"
        if mid < 15_000:
            return "monthly"
        return "annual"


def _raw_midpoint(posting: JobPosting) -> float | None:
    if posting.salary_min is not None and posting.salary_max is not None:
        if posting.salary_min <= 0 and posting.salary_max <= 0:
            return None
        low = posting.salary_min if posting.salary_min > 0 else posting.salary_max
        high = posting.salary_max if posting.salary_max > 0 else posting.salary_min
        return (low + high) / 2.0
    if posting.salary_min is not None and posting.salary_min > 0:
        return posting.salary_min
    if posting.salary_max is not None and posting.salary_max > 0:
        return posting.salary_max
    return None


def normalize_annual_salary(
    posting: JobPosting,
    llm_hint: str = "unknown",
) -> tuple[float | None, str | None]:
    """Normalize a posting's salary midpoint into an annualized value.

    Returns (annual_value, conversion_note_or_none).
    """
    raw_mid = _raw_midpoint(posting)
    if raw_mid is None:
        return None, None

    period = _detect_pay_period(posting, llm_hint)
    mult = CURRENCY_MULTIPLIER_TO_ANNUAL.get(period, 1.0)
    annual = raw_mid * mult

    # Guard against corrupt extreme values (e.g. $5/yr or $50M/yr)
    curr = (posting.currency or "USD").upper()
    min_plausible = 60_000.0 if curr == "INR" else 12_000.0
    max_plausible = 50_000_000.0 if curr == "INR" else 2_000_000.0
    if annual < min_plausible or annual > max_plausible:
        return None, "outlier_filtered"

    note = f"converted_{period}_to_annual" if period in {"hourly", "daily", "monthly"} else None
    return round(annual, 2), note


def _parse_created_dt(created: str | None) -> datetime | None:
    if not created:
        return None
    if not isinstance(created, str):
        return None
    try:
        parsed = datetime.fromisoformat(created.strip().replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except (TypeError, ValueError):
        return None


def compute_market_metrics(
    raw_count: int,
    deduped_postings: list[JobPosting],
    batch_results: list[BatchExtraction],
    target_currency: str | None = None,
    now: datetime | None = None,
) -> ComputedMetrics:
    """Aggregate parallel LLM batch extractions with exact Python math."""
    extraction_by_id: dict[str, PostingExtraction] = {}
    for batch in batch_results:
        for ext in batch.extractions:
            extraction_by_id[ext.posting_id] = ext

    relevant_postings: list[JobPosting] = []
    irrelevant_count = 0
    for p in deduped_postings:
        ext = extraction_by_id.get(p.posting_id)
        # If no batch extraction exists for a posting (e.g. fallback), keep it as relevant
        if ext is None or ext.is_relevant:
            relevant_postings.append(p)
        else:
            irrelevant_count += 1

    ref_now = now or datetime.now(timezone.utc)
    cutoff_7d = ref_now - timedelta(days=7)
    cutoff_30d = ref_now - timedelta(days=30)

    recent_7d = 0
    recent_30d = 0
    employer_counter: Counter[str] = Counter()
    skill_counter: Counter[str] = Counter()

    annual_salaries: list[float] = []
    salary_candidates: list[tuple[JobPosting, str]] = []
    predicted_skipped = 0
    conversion_counts: Counter[str] = Counter()
    salary_currency_counts: Counter[str] = Counter()

    for p in relevant_postings:
        dt = _parse_created_dt(p.created)
        if dt is not None:
            if dt >= cutoff_7d:
                recent_7d += 1
            if dt >= cutoff_30d:
                recent_30d += 1

        comp = (p.company or "Unknown Employer").strip()
        if comp and comp.lower() not in {"unknown", "unknown employer", "confidential"}:
            employer_counter[comp] += 1

        ext = extraction_by_id.get(p.posting_id)
        if ext is not None:
            # Strict once-per-posting skill deduplication
            unique_skills = {
                canonicalize_skill(s) for s in ext.canonical_skills if canonicalize_skill(s)
            }
            for s in unique_skills:
                skill_counter[s] += 1
            hint = ext.pay_period_hint
        else:
            hint = "unknown"

        if p.salary_is_predicted:
            if p.salary_min is not None or p.salary_max is not None:
                predicted_skipped += 1
            continue

        if _raw_midpoint(p) is not None:
            currency = (p.currency or "USD").upper()
            salary_currency_counts[currency] += 1
            salary_candidates.append((p, hint))

    relevant_count = len(relevant_postings)
    if target_currency:
        requested_currency = target_currency.strip().upper()
    else:
        requested_currency = ""
    if requested_currency and requested_currency in salary_currency_counts:
        dominant_currency = requested_currency
    else:
        dominant_currency = (
            salary_currency_counts.most_common(1)[0][0]
            if salary_currency_counts
            else (target_currency.strip().upper() if target_currency else "USD")
        )

    disclosed_count = 0
    mixed_currency_count = 0
    for p, hint in salary_candidates:
        posting_currency = (p.currency or "USD").upper()
        if posting_currency != dominant_currency:
            mixed_currency_count += 1
            continue
        disclosed_count += 1
        annual_val, note = normalize_annual_salary(p, llm_hint=hint)
        if annual_val is not None:
            annual_salaries.append(annual_val)
        if note:
            conversion_counts[note] += 1

    disclosure_rate = round(disclosed_count / relevant_count, 4) if relevant_count else 0.0

    salary_min = salary_p25 = salary_median = salary_p75 = salary_max = None
    if annual_salaries:
        sorted_sal = sorted(annual_salaries)
        salary_min = round(sorted_sal[0], 2)
        salary_p25 = round(_percentile(sorted_sal, 25.0), 2)
        salary_median = round(_percentile(sorted_sal, 50.0), 2)
        salary_p75 = round(_percentile(sorted_sal, 75.0), 2)
        salary_max = round(sorted_sal[-1], 2)

    salary_notes: list[str] = [f"All figures normalized to annual {dominant_currency}."]
    if mixed_currency_count:
        observed = ", ".join(sorted(salary_currency_counts.keys()))
        salary_notes.append(
            f"Excluded {mixed_currency_count} salary posting(s) from mixed currencies "
            f"({observed}); no live FX conversion applied."
        )
    if predicted_skipped:
        salary_notes.append(
            f"Excluded {predicted_skipped} API-predicted salaries from disclosure rate and pay percentiles."
        )
    for key, cnt in conversion_counts.items():
        if key == "outlier_filtered":
            salary_notes.append(f"Filtered {cnt} implausible outlier salary value(s).")
        else:
            salary_notes.append(f"{cnt} posting(s): {key.replace('_', ' ')}.")
    if disclosed_count == 0:
        salary_notes.append("No employer-disclosed salaries found in the relevant postings.")

    top_employers = [
        EmployerCount(company=comp, count=cnt)
        for comp, cnt in employer_counter.most_common(8)
    ]
    top_skills = [
        SkillCount(
            skill=skill,
            posting_count=cnt,
            share_pct=round((cnt / relevant_count) * 100.0, 1) if relevant_count else 0.0,
        )
        for skill, cnt in skill_counter.most_common(12)
    ]

    overall_conf = compute_volume_confidence(relevant_count)
    pay_conf = compute_pay_confidence(disclosed_count)
    skills_conf = (
        compute_volume_confidence(max(skill.posting_count for skill in top_skills))
        if top_skills
        else "Low"
    )

    return ComputedMetrics(
        total_fetched_raw=raw_count,
        total_deduped=len(deduped_postings),
        relevant_count=relevant_count,
        irrelevant_filtered_count=irrelevant_count,
        recent_7d_count=recent_7d,
        recent_30d_count=recent_30d,
        top_employers=top_employers,
        salary_disclosed_count=disclosed_count,
        salary_disclosure_rate=disclosure_rate,
        salary_currency=dominant_currency,
        salary_min=salary_min,
        salary_p25=salary_p25,
        salary_median=salary_median,
        salary_p75=salary_p75,
        salary_max=salary_max,
        salary_notes=salary_notes,
        top_skills=top_skills,
        overall_confidence=overall_conf,
        pay_confidence=pay_conf,
        skills_confidence=skills_conf,
        evidence_sample_ids=[p.posting_id for p in relevant_postings[:10]],
    )


def format_indian_number(value: float | int) -> str:
    """Format a number using Indian 3-2-2 digit grouping (e.g., 14,50,000)."""
    n = round(value)
    sign = "-" if n < 0 else ""
    digits = str(abs(n))
    if len(digits) <= 3:
        return f"{sign}{digits}"
    last3 = digits[-3:]
    rest = digits[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    groups.reverse()
    return f"{sign}{','.join(groups)},{last3}"


def format_number_for_currency(value: float | int, currency: str | None) -> str:
    """Format amounts using Indian grouping for INR and international grouping otherwise."""
    if (currency or "").strip().upper() == "INR":
        return format_indian_number(value)
    return f"{round(value):,}"
