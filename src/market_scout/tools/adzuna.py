"""Adzuna Jobs API client exposed as a LangChain @tool."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from market_scout.config import get_settings
from market_scout.schemas import JobPosting

COUNTRY_TO_CURRENCY: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "za": "ZAR",
    "br": "BRL",
    "pl": "PLN",
}

LOCATION_COUNTRY_HINTS: dict[str, str] = {
    "india": "in",
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "gurgaon": "in",
    "noida": "in",
    "uk": "gb",
    "united kingdom": "gb",
    "london": "gb",
    "manchester": "gb",
    "edinburgh": "gb",
    "canada": "ca",
    "toronto": "ca",
    "vancouver": "ca",
    "montreal": "ca",
    "australia": "au",
    "sydney": "au",
    "melbourne": "au",
    "germany": "de",
    "berlin": "de",
    "munich": "de",
    "singapore": "sg",
    "texas": "us",
    "california": "us",
    "new york": "us",
    "seattle": "us",
    "austin": "us",
    "dallas": "us",
    "houston": "us",
    "chicago": "us",
    "boston": "us",
    "san francisco": "us",
    "usa": "us",
    "united states": "us",
}

ADZUNA_SUPPORTED_COUNTRIES = set(COUNTRY_TO_CURRENCY.keys()) | {"at", "be", "ch", "es", "it", "mx"}


class AdzunaTransientError(Exception):
    """Retryable Adzuna API error (429 rate limit or 5xx)."""


def infer_country_code(location: str, default: str = "us") -> str:
    """Infer Adzuna 2-letter country code from a location string."""
    loc = (location or "").lower()
    for token, code in LOCATION_COUNTRY_HINTS.items():
        if re.search(rf"\b{re.escape(token)}\b", loc):
            return code
    return default


def infer_currency(country_code: str) -> str:
    return COUNTRY_TO_CURRENCY.get(country_code.lower(), "USD")


def _clean_html_snippet(text: str, max_len: int = 550) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_len]


@retry(
    retry=retry_if_exception_type((AdzunaTransientError, httpx.TimeoutException, httpx.TransportError)),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _request_adzuna_page(
    country_code: str,
    page: int,
    params: dict[str, Any],
) -> dict[str, Any]:
    url = f"https://api.adzuna.com/v1/api/jobs/{country_code}/search/{page}"
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(url, params=params)
        if resp.status_code == 429 or resp.status_code >= 500:
            raise AdzunaTransientError(f"Adzuna HTTP {resp.status_code}")
        resp.raise_for_status()
        return resp.json()


def fetch_adzuna_postings(
    query: str,
    country_code: str = "us",
    location: str = "",
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> tuple[list[JobPosting], int, str | None]:
    """Fetch postings from Adzuna API with graceful error handling.

    Returns (postings, total_available_count, warning_or_none).
    """
    cfg = get_settings()
    if not cfg.adzuna_app_id or not cfg.adzuna_app_key:
        return (
            [],
            0,
            "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in .env; cannot query Adzuna.",
        )

    cc = country_code.lower().strip()
    if cc not in ADZUNA_SUPPORTED_COUNTRIES:
        cc = "us"

    params: dict[str, Any] = {
        "app_id": cfg.adzuna_app_id,
        "app_key": cfg.adzuna_app_key,
        "what": query.strip(),
        "results_per_page": max(1, min(results_per_page, 50)),
        "max_days_old": max(1, min(max_days_old, 90)),
        "content-type": "application/json",
    }
    if location and location.strip():
        params["where"] = location.strip()

    try:
        data = _request_adzuna_page(cc, max(1, page), params)
    except AdzunaTransientError as exc:
        return [], 0, f"Adzuna rate-limit/server error after retries: {exc}"
    except httpx.HTTPStatusError as exc:
        return [], 0, f"Adzuna HTTP {exc.response.status_code}: {exc.response.text[:160]}"
    except Exception as exc:
        return [], 0, f"Adzuna request failed: {exc}"

    total_count = int(data.get("count") or 0)
    currency = infer_currency(cc)
    postings: list[JobPosting] = []
    for item in data.get("results", []):
        company_name = (item.get("company") or {}).get("display_name") or "Unknown Employer"
        loc_name = (item.get("location") or {}).get("display_name") or location or cc.upper()
        sal_min = item.get("salary_min")
        sal_max = item.get("salary_max")
        is_pred = str(item.get("salary_is_predicted") or "0") == "1"
        postings.append(
            JobPosting(
                posting_id=str(item.get("id") or ""),
                title=str(item.get("title") or "").strip(),
                company=str(company_name).strip(),
                location=str(loc_name).strip(),
                country_code=cc,
                created=item.get("created"),
                salary_min=float(sal_min) if sal_min is not None else None,
                salary_max=float(sal_max) if sal_max is not None else None,
                salary_is_predicted=is_pred,
                currency=currency,
                contract_type=item.get("contract_type"),
                contract_time=item.get("contract_time"),
                redirect_url=str(item.get("redirect_url") or ""),
                description_snippet=_clean_html_snippet(item.get("description") or ""),
                source_query=query,
            )
        )

    return postings, total_count, None


@tool("search_jobs", response_format="content_and_artifact")
def search_jobs_tool(
    query: str,
    country_code: str = "us",
    location: str = "",
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> tuple[str, list[dict]]:
    """Search real job postings via the Adzuna Jobs API.

    Args:
        query: Role title keywords, e.g. 'Data Analyst' or 'Software Engineer'.
        country_code: 2-letter Adzuna country code ('us', 'in', 'gb', 'ca', 'au', 'de', 'sg').
        location: City, state, or region (e.g. 'Bangalore', 'Austin, Texas', or '' for nationwide).
        max_days_old: Maximum posting age in days (1-90).
        page: 1-based result page number.
        results_per_page: Number of results per page (1-50).
    """
    postings, total_count, warning = fetch_adzuna_postings(
        query=query,
        country_code=country_code,
        location=location,
        max_days_old=max_days_old,
        page=page,
        results_per_page=results_per_page,
    )
    summary = {
        "query": query,
        "country_code": country_code,
        "location": location,
        "page": page,
        "returned": len(postings),
        "total_available": total_count,
        "sample_titles": [p.title for p in postings[:5]],
        "warning": warning,
    }
    return json.dumps(summary), [p.model_dump() for p in postings]
