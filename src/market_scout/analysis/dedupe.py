"""Deterministic deduplication of job postings."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from market_scout.schemas import JobPosting


def _norm_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (value or "").lower())).strip()


def _norm_url(url: str) -> str:
    if not url:
        return ""
    parsed = urlparse(url.strip())
    return f"{parsed.netloc.lower()}{parsed.path.rstrip('/').lower()}"


def _posting_richness_score(p: JobPosting) -> tuple[int, int, int]:
    """Prefer postings with disclosed non-predicted salary and richer descriptions."""
    has_real_salary = int(
        (p.salary_min is not None or p.salary_max is not None) and not p.salary_is_predicted
    )
    has_any_salary = int(p.salary_min is not None or p.salary_max is not None)
    desc_len = len(p.description_snippet or "")
    return (has_real_salary, has_any_salary, desc_len)


def dedupe_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Remove duplicate job postings by URL, posting_id, or (title, company, location).

    When duplicates exist, keeps the posting with the richest compensation/description data.
    """
    by_key: dict[str, JobPosting] = {}
    url_to_key: dict[str, str] = {}
    id_to_key: dict[str, str] = {}

    for idx, posting in enumerate(postings):
        title_norm = _norm_text(posting.title)
        norm_u = _norm_url(posting.redirect_url)
        pid = posting.posting_id.strip()
        if title_norm:
            sig = "|".join(
                [
                    title_norm,
                    _norm_text(posting.company),
                    _norm_text(posting.location),
                ]
            )
        else:
            sig = f"__notitle_{pid or norm_u or idx}"

        existing_key = None
        if pid and pid in id_to_key:
            existing_key = id_to_key[pid]
        elif norm_u and norm_u in url_to_key:
            existing_key = url_to_key[norm_u]
        elif sig in by_key:
            existing_key = sig

        if existing_key is None:
            by_key[sig] = posting
            if norm_u:
                url_to_key[norm_u] = sig
            if pid:
                id_to_key[pid] = sig
        else:
            if _posting_richness_score(posting) > _posting_richness_score(by_key[existing_key]):
                by_key[existing_key] = posting

    return list(by_key.values())
