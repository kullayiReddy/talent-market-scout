"""The jobs API, exposed as a LangChain tool. Handles pagination, retries/backoff, rate limits and
timeouts internally, and NEVER raises: failures come back as an error string the model can read."""
import os
import re
import time
from datetime import datetime, timezone

import requests
from langchain_core.tools import tool

from .config import COUNTRY_CURRENCY, MAX_PAGES_PER_CALL, RESULTS_PER_PAGE

BASE = "https://api.adzuna.com/v1/api/jobs"


class JobsAPIError(Exception):
    def __init__(self, msg: str, fatal: bool = False):
        super().__init__(msg)
        self.fatal = fatal


def _get(url: str, params: dict, tries: int = 4) -> dict:
    delay, last = 1.0, "unknown error"
    for _ in range(tries):
        wait = delay
        try:
            r = requests.get(url, params=params, timeout=15)
        except (requests.Timeout, requests.ConnectionError) as e:
            last = f"network error: {type(e).__name__}"
        else:
            if r.status_code == 200:
                return r.json()
            if r.status_code in (401, 403):
                raise JobsAPIError("Adzuna rejected the credentials (check ADZUNA_APP_ID / ADZUNA_APP_KEY).", fatal=True)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code} (rate limit / server error)"
                try:
                    wait = max(delay, float(r.headers.get("Retry-After", 0)))
                except ValueError:
                    pass
            else:
                raise JobsAPIError(f"HTTP {r.status_code}: {r.text[:150]}")
        time.sleep(wait)
        delay *= 2
    raise JobsAPIError(f"Gave up after {tries} attempts: {last}")


def _normalise(r: dict, query: str) -> dict:
    created, age = r.get("created"), None
    try:
        age = max(0, (datetime.now(timezone.utc) - datetime.fromisoformat(created.replace("Z", "+00:00"))).days)
    except Exception:
        pass
    return {
        "id": str(r.get("id")),
        "title": (r.get("title") or "").strip(),
        "company": ((r.get("company") or {}).get("display_name") or "Unknown").strip(),
        "location": (r.get("location") or {}).get("display_name", ""),
        "created": created,
        "age_days": age,
        "description": re.sub(r"<[^>]+>", " ", r.get("description") or "").strip(),
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        # Adzuna fills missing salaries with its own ML estimate; those are NOT employer-disclosed.
        "salary_predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "contract_time": r.get("contract_time"),
        "category": (r.get("category") or {}).get("label"),
        "url": r.get("redirect_url"),
        "source_query": query,
    }


@tool(response_format="content_and_artifact")
def search_jobs(what: str, where: str, country: str, max_days_old: int = 30, pages: int = 1,
                distance_km: int | None = None) -> tuple[str, dict]:
    """Search live job postings (Adzuna). Call once per job-title variant.

    Args:
        what: job title / keywords, e.g. "data analyst"
        where: city or region, e.g. "Bangalore"
        country: lowercase ISO-2 country code, e.g. "in", "us", "gb"
        max_days_old: only postings newer than this many days
        pages: number of 50-result pages to fetch (1-5)
        distance_km: optional search radius around `where`
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    empty = {"postings": [], "total": 0, "error": None, "fatal": False}
    if not app_id or not app_key:
        msg = "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set."
        return f"ERROR: {msg}", {**empty, "error": msg, "fatal": True}
    country = (country or "").lower()
    if country not in COUNTRY_CURRENCY:
        msg = f"Unsupported country '{country}'."
        return f"ERROR: {msg}", {**empty, "error": msg}

    pages = max(1, min(int(pages), MAX_PAGES_PER_CALL))
    out, total, err, fatal = [], 0, None, False
    for page in range(1, pages + 1):
        params = {"app_id": app_id, "app_key": app_key, "what": what, "where": where,
                  "max_days_old": max_days_old, "results_per_page": RESULTS_PER_PAGE, "sort_by": "date"}
        if distance_km:
            params["distance"] = distance_km
        try:
            data = _get(f"{BASE}/{country}/search/{page}", params)
        except JobsAPIError as e:
            err, fatal = str(e), e.fatal
            break
        total = data.get("count", total)
        results = data.get("results", [])
        out += [_normalise(r, what) for r in results]
        if len(results) < RESULTS_PER_PAGE:
            break
    note = f" (partial; stopped on error: {err})" if err and out else ""
    if err and not out:
        return f"ERROR: {err}", {"postings": [], "total": 0, "error": err, "fatal": fatal}
    titles = ", ".join(sorted({p['title'] for p in out})[:6])
    return (f"Fetched {len(out)} postings for '{what}' in '{where}' ({country}); the API reports ~{total} total matches{note}. "
            f"Sample titles: {titles}"), {"postings": out, "total": total, "error": err, "fatal": fatal}
