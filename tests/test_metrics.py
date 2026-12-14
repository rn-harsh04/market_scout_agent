"""Unit tests for deduplication, salary normalization, and deterministic metrics."""

from datetime import datetime, timezone

from market_scout.analysis.dedupe import dedupe_postings
from market_scout.analysis.metrics import compute_market_metrics, format_number_for_currency
from market_scout.graph.nodes import _salary_evidence_text
from market_scout.schemas import BatchExtraction, JobPosting, PostingExtraction


def test_dedupe_prefers_richer_salary_posting():
    p1 = JobPosting(
        posting_id="1",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        redirect_url="https://example.com/job/1?utm_source=a",
        salary_min=None,
    )
    p2 = JobPosting(
        posting_id="2",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        redirect_url="https://example.com/job/1?utm_source=b",
        salary_min=800000,
        salary_max=1200000,
        salary_is_predicted=False,
        currency="INR",
    )
    result = dedupe_postings([p1, p2])
    assert len(result) == 1
    assert result[0].salary_min == 800000


def test_metrics_salary_normalization_and_once_per_posting_skills():
    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    postings = [
        # $30/hr -> $62,400/yr
        JobPosting(
            posting_id="p1",
            title="Data Analyst ($30/hr)",
            company="Alpha",
            location="Austin, TX",
            created="2026-12-10T10:00:00Z",
            salary_min=30.0,
            salary_max=30.0,
            salary_is_predicted=False,
            currency="USD",
            description_snippet="Need Postgres and PowerBI at $30 per hour.",
        ),
        # $100,000/yr
        JobPosting(
            posting_id="p2",
            title="Senior Data Analyst",
            company="Beta",
            location="Dallas, TX",
            created="2026-12-01T10:00:00Z",
            salary_min=90000.0,
            salary_max=110000.0,
            salary_is_predicted=False,
            currency="USD",
            description_snippet="PostgreSQL and SQL required.",
        ),
        # Predicted salary -> excluded from employer-disclosed rate & percentiles
        JobPosting(
            posting_id="p3",
            title="Product Analyst",
            company="Alpha",
            location="Austin, TX",
            created="2026-11-20T10:00:00Z",
            salary_min=85000.0,
            salary_max=95000.0,
            salary_is_predicted=True,
            currency="USD",
        ),
        # Irrelevant posting -> filtered out
        JobPosting(
            posting_id="p4",
            title="Delivery Driver",
            company="Gamma",
            location="Austin, TX",
            salary_min=40000.0,
            salary_max=45000.0,
            salary_is_predicted=False,
            currency="USD",
        ),
    ]

    batch = BatchExtraction(
        batch_index=0,
        extractions=[
            PostingExtraction(
                posting_id="p1",
                is_relevant=True,
                relevance_reason="Matches analyst",
                # Duplicate variants in same posting must count once
                canonical_skills=["Postgres", "PostgreSQL", "PowerBI", "Power BI"],
                pay_period_hint="hourly",
            ),
            PostingExtraction(
                posting_id="p2",
                is_relevant=True,
                relevance_reason="Matches analyst",
                canonical_skills=["PostgreSQL", "SQL"],
                pay_period_hint="annual",
            ),
            PostingExtraction(
                posting_id="p3",
                is_relevant=True,
                relevance_reason="Matches analyst",
                canonical_skills=["SQL"],
                pay_period_hint="annual",
            ),
            PostingExtraction(
                posting_id="p4",
                is_relevant=False,
                relevance_reason="Not an analyst role",
                canonical_skills=["Driving"],
                pay_period_hint="annual",
            ),
        ],
    )

    metrics = compute_market_metrics(
        raw_count=4,
        deduped_postings=postings,
        batch_results=[batch],
        target_currency="USD",
        now=now,
    )

    assert metrics.relevant_count == 3
    assert metrics.irrelevant_filtered_count == 1
    assert metrics.recent_7d_count == 1
    assert metrics.recent_30d_count == 3
    assert metrics.salary_disclosed_count == 2
    assert metrics.salary_min == 62400.0
    assert metrics.salary_max == 100000.0
    assert metrics.salary_median == 81200.0
    assert metrics.top_employers[0].company == "Alpha"
    assert metrics.top_employers[0].count == 2

    skills_map = {s.skill: s.posting_count for s in metrics.top_skills}
    # p1 had Postgres+PostgreSQL -> counted once; p2 had PostgreSQL -> total 2
    assert skills_map["PostgreSQL"] == 2
    assert skills_map["Power BI"] == 1
    assert skills_map["SQL"] == 2
    assert "Driving" not in skills_map


def test_metrics_handles_missing_salaries_gracefully():
    postings = [
        JobPosting(posting_id="1", title="Analyst", company="X", location="Remote"),
        JobPosting(posting_id="2", title="Analyst", company="Y", location="Remote"),
    ]
    metrics = compute_market_metrics(
        raw_count=2,
        deduped_postings=postings,
        batch_results=[],
        target_currency="USD",
    )
    assert metrics.salary_disclosed_count == 0
    assert metrics.salary_median is None
    assert metrics.pay_confidence == "Low"
    assert metrics.overall_confidence == "Low"


def test_dynamic_indian_vs_international_currency_formatting():
    assert format_number_for_currency(1450000, "INR") == "14,50,000"
    assert format_number_for_currency(14500000, "INR") == "1,45,00,000"
    assert format_number_for_currency(1450000, "USD") == "1,450,000"
    assert format_number_for_currency(85000, "GBP") == "85,000"


def test_outlier_salary_still_counts_as_disclosed_but_is_excluded_from_percentiles():
    posting = JobPosting(
        posting_id="outlier",
        title="Analyst",
        company="X",
        location="Remote",
        salary_min=5,
        salary_max=5,
        salary_is_predicted=False,
        currency="USD",
    )
    metrics = compute_market_metrics(
        raw_count=1,
        deduped_postings=[posting],
        batch_results=[],
        target_currency="USD",
    )
    assert metrics.salary_disclosed_count == 1
    assert metrics.salary_median is None
    assert any("outlier" in note for note in metrics.salary_notes)


def test_mixed_currency_prefers_requested_currency_only_when_present():
    postings = [
        JobPosting(
            posting_id="usd",
            title="Analyst",
            company="X",
            location="Remote",
            salary_min=80000,
            salary_max=100000,
            salary_is_predicted=False,
            currency="USD",
        ),
        JobPosting(
            posting_id="eur",
            title="Analyst",
            company="Y",
            location="Remote",
            salary_min=70000,
            salary_max=90000,
            salary_is_predicted=False,
            currency="EUR",
        ),
    ]
    metrics = compute_market_metrics(
        raw_count=2,
        deduped_postings=postings,
        batch_results=[],
        target_currency="EUR",
    )
    assert metrics.salary_currency == "EUR"
    assert metrics.salary_disclosed_count == 1
    assert metrics.salary_median == 80000
    assert any("mixed currencies" in note for note in metrics.salary_notes)


def test_naive_created_timestamp_does_not_crash_recent_counts():
    posting = JobPosting(
        posting_id="naive",
        title="Analyst",
        company="X",
        location="Remote",
        created="2026-12-10T10:00:00",
    )
    metrics = compute_market_metrics(
        raw_count=1,
        deduped_postings=[posting],
        batch_results=[],
        now=datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc),
    )
    assert metrics.relevant_count == 1
    assert metrics.recent_7d_count == 1


def test_skill_confidence_uses_skill_evidence_not_total_sample_size():
    postings = [
        JobPosting(posting_id=f"job-{idx}", title="Data Analyst", location="Bangalore")
        for idx in range(48)
    ]
    batch = BatchExtraction(
        batch_index=0,
        extractions=[
            PostingExtraction(
                posting_id=f"job-{idx}",
                is_relevant=True,
                relevance_reason="Matches target role.",
                canonical_skills=["SQL"] if idx < 4 else [],
            )
            for idx in range(48)
        ],
    )

    metrics = compute_market_metrics(
        raw_count=48,
        deduped_postings=postings,
        batch_results=[batch],
        target_currency="INR",
    )

    assert metrics.overall_confidence == "High"
    assert metrics.skills_confidence == "Low"
    assert metrics.top_skills[0].posting_count == 4


def test_salary_evidence_always_includes_median_iqr_and_sparse_sample_caveat():
    postings = [
        JobPosting(
            posting_id="salary-1",
            title="Data Analyst",
            location="Bangalore",
            salary_min=14_500_000,
            salary_max=14_500_000,
            salary_is_predicted=False,
            currency="INR",
        ),
        JobPosting(
            posting_id="salary-2",
            title="Data Analyst",
            location="Bangalore",
            salary_min=19_200_000,
            salary_max=19_200_000,
            salary_is_predicted=False,
            currency="INR",
        ),
    ]
    metrics = compute_market_metrics(
        raw_count=2,
        deduped_postings=postings,
        batch_results=[],
        target_currency="INR",
    )

    finding, salary_band = _salary_evidence_text(metrics)

    assert "Annual median: INR 1,68,50,000" in finding
    assert "middle 50%: INR 1,56,75,000–INR 1,80,25,000" in finding
    assert "fewer than 10 postings disclose pay" in finding
    assert "INR 1,56,75,000–1,80,25,000/year" in salary_band
