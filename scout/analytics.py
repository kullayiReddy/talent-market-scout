"""Deterministic numbers. The LLM extracts and writes; code counts. Every figure in the brief comes from here,
so every number traces back to concrete postings."""
import re
from collections import Counter
from statistics import median

from .config import *  # noqa: F401,F403

SENIORITY = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "associate", "entry", "level", "i", "ii", "iii"}


# ---------------- relevance (cheap heuristic used only for the "enough postings?" gate) ----------------
def _tok(s: str) -> set[str]:
    return {t.rstrip("s") for t in re.findall(r"[a-z0-9+#]+", s.lower()) if t not in SENIORITY}


def heuristic_relevant(posting: dict, variants: list[str]) -> bool:
    title = _tok(posting["title"])
    for v in variants:
        vt = _tok(v)
        if vt and len(vt & title) / len(vt) >= 0.6:
            return True
    return False


# ---------------- dedupe ----------------
def _key(p: dict) -> str:
    return re.sub(r"\W+", "", f"{p['title']}|{p['company']}|{p['location']}".lower())


def dedupe(postings: list[dict]) -> tuple[list[dict], int]:
    seen_id, seen_key, out = set(), set(), []
    for p in postings:
        if p["id"] in seen_id or _key(p) in seen_key:
            continue
        seen_id.add(p["id"]); seen_key.add(_key(p)); out.append(p)
    return out, len(postings) - len(out)


# ---------------- skills ----------------
ALIASES = {
    "PostgreSQL": ["postgres", "postgresql", "psql"], "JavaScript": ["javascript", "js", "ecmascript"],
    "TypeScript": ["typescript", "ts"], "Kubernetes": ["kubernetes", "k8s"], "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi", "microsoft power bi"], "SQL": ["sql", "t-sql", "tsql"], "MySQL": ["mysql"],
    "Python": ["python", "python3"], "R": ["r programming"], "Tableau": ["tableau"], "Machine Learning": ["machine learning", "ml"],
    "AWS": ["aws", "amazon web services"], "Azure": ["azure", "microsoft azure"], "GCP": ["gcp", "google cloud", "google cloud platform"],
    "C++": ["c++", "cpp"], "C#": ["c#", "csharp"], ".NET": [".net", "dotnet", "asp.net"], "Node.js": ["node.js", "nodejs", "node"],
    "React": ["react", "react.js", "reactjs"], "Angular": ["angular", "angularjs"], "Vue": ["vue", "vue.js", "vuejs"],
    "Docker": ["docker"], "CI/CD": ["ci/cd", "cicd", "ci cd"], "Git": ["git", "github", "gitlab"],
    "Data Visualization": ["data visualization", "data visualisation", "dashboards", "dashboarding"],
    "Statistics": ["statistics", "statistical analysis", "statistical"], "ETL": ["etl", "elt"], "Spark": ["spark", "pyspark", "apache spark"],
    "Java": ["java"], "Go": ["golang"], "REST APIs": ["rest api", "rest apis", "restful", "rest"], "Communication": ["communication skills", "communication"],
    "AutoCAD": ["autocad"], "SAP": ["sap"], "Salesforce": ["salesforce", "sfdc"],
}
_ALIAS_TO_CANON = {a: c for c, al in ALIASES.items() for a in al + [c.lower()]}


def canon_skill(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip().lower())
    return _ALIAS_TO_CANON.get(s, raw.strip())


def _forms(canon: str) -> list[str]:
    return ALIASES.get(canon, []) + [canon.lower()]


GENERIC_SKILLS = {"data", "analysis", "analytics", "data analysis", "data analytics", "reporting", "insights", "analyst",
                  "business", "team", "teams", "experience", "skills", "tools", "technology", "technologies", "management"}
TITLE_WORDS = {"analyst", "engineer", "developer", "manager", "scientist", "associate", "specialist", "consultant",
               "lead", "intern", "executive", "architect", "administrator", "officer", "director", "head", "trainee"}


def is_junk_skill(canon: str, role: str = "") -> bool:
    """Job titles, the role itself and generic filler words are not skills."""
    c = canon.lower().strip()
    if c in GENERIC_SKILLS or len(c) < 2:
        return True
    if role and (role.lower() in c or c in role.lower()) and c not in _ALIAS_TO_CANON:
        return True
    return any(w in TITLE_WORDS for w in re.findall(r"[a-z]+", c)) and c not in _ALIAS_TO_CANON


def grounded(canon: str, text: str) -> bool:
    """Reject skills the LLM inferred rather than read: the skill (or an alias) must appear in the posting text."""
    t = text.lower()
    for f in _forms(canon):
        if re.search(rf"(?<![a-z0-9]){re.escape(f)}(?![a-z0-9])", t):
            return True
    return False


# ---------------- salary ----------------
def percentile(vals: list[float], q: float) -> float:
    v = sorted(vals)
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def posting_salary(p: dict, currency: str) -> tuple[float | None, bool]:
    """-> (annual midpoint or None, was_annualised_from_hourly). Predicted salaries are ignored."""
    if p.get("salary_predicted"):
        return None, False
    lo, hi = p.get("salary_min"), p.get("salary_max")
    vals = [v for v in (lo, hi) if v and v > 0]
    if not vals:
        return None, False
    mid = sum(vals) / len(vals)
    if mid < HOURLY_CUTOFF.get(currency, 400):
        return mid * HOURS_PER_YEAR, True
    return mid, False


def fmt_money(v: float, cur: str) -> str:
    return f"{cur} {v:,.0f}"


# ---------------- the whole stats pass ----------------
def compute_stats(postings: list[dict], extractions: list[dict], currency: str, total_matches: int, unanalysed: int = 0, role: str = "") -> dict:
    by_id = {p["id"]: p for p in postings}
    ext = {e["posting_id"]: e for e in extractions if e["posting_id"] in by_id}
    relevant = [by_id[i] for i, e in ext.items() if e["relevant"]]
    n_rel = len(relevant)

    # demand & recency
    ages = [p["age_days"] for p in relevant if p["age_days"] is not None]
    emp = Counter(p["company"] for p in relevant if p["company"] != "Unknown")
    top5_share = round(sum(c for _, c in emp.most_common(5)) / n_rel, 3) if n_rel else 0
    demand = {
        "api_reported_total_matches": total_matches, "postings_fetched": len(postings), "postings_analysed": len(ext),
        "postings_relevant": n_rel, "median_age_days": median(ages) if ages else None,
        "share_posted_last_7d": round(sum(a <= 7 for a in ages) / len(ages), 3) if ages else None,
        "share_posted_last_30d": round(sum(a <= 30 for a in ages) / len(ages), 3) if ages else None,
        "top_employers": [{"employer": e, "postings": c} for e, c in emp.most_common(10)],
        "top5_employer_share": top5_share, "distinct_employers": len(emp),
    }

    # compensation
    mids, annualised = [], 0
    for p in relevant:
        m, was_hourly = posting_salary(p, currency)
        if m:
            mids.append(m); annualised += was_hourly
    excluded = 0
    if len(mids) >= 5:
        med = median(mids)
        kept = [m for m in mids if OUTLIER_LOW * med <= m <= OUTLIER_HIGH * med]
        excluded, mids = len(mids) - len(kept), kept
    pay = {"currency": currency, "period": "annual", "postings_with_disclosed_pay": len(mids),
           "disclosure_share": round(len(mids) / n_rel, 3) if n_rel else 0,
           "hourly_annualised": annualised, "outliers_excluded": excluded,
           "predicted_salaries_ignored": sum(1 for p in relevant if p.get("salary_predicted")),
           "median": None, "p25": None, "p75": None, "dispersion": None}
    if mids:
        pay["median"] = round(median(mids))
        if len(mids) >= 4:
            pay["p25"], pay["p75"] = round(percentile(mids, .25)), round(percentile(mids, .75))
            pay["dispersion"] = round((pay["p75"] - pay["p25"]) / pay["median"], 3)

    # skills: counted ONCE per posting, aliases merged, ungrounded skills dropped
    counts, display, dropped = Counter(), {}, 0
    for p in relevant:
        seen = set()
        for raw in ext[p["id"]]["skills"]:
            c = canon_skill(raw)
            if is_junk_skill(c, role):
                dropped += 1; continue
            if not grounded(c, f"{p['title']} {p['description']}"):
                dropped += 1; continue
            seen.add(c); display.setdefault(c, c)
        counts.update(seen)
    skills = {"top": [{"skill": s, "postings": c, "share": round(c / n_rel, 3)} for s, c in counts.most_common(15)],
              "ungrounded_skills_dropped": dropped}

    return {"demand": demand, "pay": pay, "skills": skills, "unanalysed_postings": unanalysed}


# ---------------- confidence (thresholds in config.CONF) ----------------
def evidence(topic: str, stats: dict) -> tuple[int, str]:
    d, p = stats["demand"], stats["pay"]
    def band(n, t): return "High" if n >= t["high"] else "Medium" if n >= t["medium"] else "Low"
    if topic in ("demand", "recency", "employers", "data_quality"):
        n = d["postings_relevant"]; return n, band(n, CONF["volume"])
    if topic == "skills":
        n = d["postings_relevant"]; return n, band(n, CONF["skills"])
    n = p["postings_with_disclosed_pay"]; c = band(n, CONF["pay"])
    if c == "High" and ((p["dispersion"] or 0) > PAY_MAX_DISPERSION_FOR_HIGH or p["disclosure_share"] < PAY_MIN_DISCLOSURE_FOR_HIGH):
        c = "Medium"
    return n, c


# ---------------- number verification (guard against hallucinated figures) ----------------
def allowed_numbers(obj) -> set[float]:
    out = set()
    if isinstance(obj, bool): return out
    if isinstance(obj, (int, float)):
        out.add(float(obj))
        if 0 < obj <= 1: out.add(round(obj * 100, 1))
    elif isinstance(obj, dict):
        for v in obj.values(): out |= allowed_numbers(v)
    elif isinstance(obj, list):
        for v in obj: out |= allowed_numbers(v)
    return out


def unverified_numbers(text: str, allowed: set[float]) -> list[str]:
    bad = []
    for m in re.findall(r"\d[\d,]*\.?\d*", text):
        try: v = float(m.replace(",", "").rstrip("."))
        except ValueError: continue
        if v <= 10 or 1900 <= v <= 2100: continue
        if not any(abs(v - a) <= max(0.01, 0.0001 * abs(a)) for a in allowed): bad.append(m)
    return bad
