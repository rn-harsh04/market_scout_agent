"""Deterministic Markdown renderer for MarketBrief Pydantic objects."""

from __future__ import annotations

from market_scout.schemas import MarketBrief


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render a MarketBrief into clean, client-ready Markdown."""
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role_title} ({brief.location})",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        f"## Hiring Outlook: **{brief.hiring_outlook.rating}**",
        f"> {brief.hiring_outlook.reason}",
        "",
        "## Key Market Insights",
    ]

    for ins in brief.insights:
        lines.append(
            f"- **[{ins.confidence} Confidence · {ins.posting_count} postings] {ins.category}:** "
            f"{ins.finding} *(Basis: {ins.confidence_rationale})*"
        )

    lines.extend(
        [
            "",
            "## Recommendations for Job Ad & Offer",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Target Salary Band:** {brief.recommendations.salary_band}",
            f"- **Top Skills to Lead With:** {', '.join(brief.recommendations.top_skills_to_lead)}",
            f"- **Ad Copy Tip:** {brief.recommendations.ad_copy_tip}",
            "",
            "## Run Notes & Evidence Trail",
            f"- **Deduplicated Postings Fetched:** {brief.run_notes.postings_fetched_deduped}",
            f"- **Relevant Postings Analysed:** {brief.run_notes.postings_analysed_relevant}",
            f"- **Search Broadening Retries Used:** {brief.run_notes.broadening_retries_used}",
        ]
    )

    if brief.run_notes.questions_asked:
        lines.append("- **Clarifying Questions Asked:**")
        for idx, q in enumerate(brief.run_notes.questions_asked):
            ans = (
                brief.run_notes.user_answers[idx]
                if idx < len(brief.run_notes.user_answers)
                else "(no response)"
            )
            lines.append(f"  - Q{idx + 1}: {q} → **Answer:** {ans}")
    else:
        lines.append("- **Clarifying Questions Asked:** None (request was sufficiently specific).")

    if brief.run_notes.assumptions:
        lines.append("- **Assumptions Applied:**")
        for a in brief.run_notes.assumptions:
            lines.append(f"  - {a}")

    if brief.run_notes.data_limitations:
        lines.append("- **Data & API Limitations:**")
        for lim in brief.run_notes.data_limitations:
            lines.append(f"  - {lim}")

    lines.append("")
    return "\n".join(lines)
