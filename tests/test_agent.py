"""Offline tests: LLM and jobs API are faked, so these verify the GRAPH (pause/resume, routing, retry loop,
fan-out, numbers) without keys or network."""
import json, re, uuid
from pathlib import Path
import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout import analytics, llm, tools
from scout.graph import build_graph
from scout.schemas import *
from scout.store import PersistentMemoryStore


def make_posting(i, title="Data Analyst", sal=(600000, 800000), pred=False, desc="Python SQL Power BI postgres required"):
    return {"id": f"p{i}", "title": title, "company": f"Co{i % 7}", "location": "Bangalore", "created": None, "age_days": i % 20,
            "description": desc, "salary_min": sal[0] if sal else None, "salary_max": sal[1] if sal else None,
            "salary_predicted": pred, "contract_time": None, "category": None, "url": "", "source_query": "x"}


class FakeToolModel:
    def __init__(self): self.n = 0
    def invoke(self, msgs):
        self.n += 1
        if self.n == 1:
            return AIMessage("", tool_calls=[{"name": "search_jobs", "id": "c1", "type": "tool_call",
                                              "args": {"what": "data analyst", "where": "Bangalore", "country": "zz", "pages": 2}}])
        return AIMessage("done")


@pytest.fixture
def fakes(monkeypatch):
    calls = {"structured": [], "api_pages": 0}

    def structured(schema, messages, attempts=2):
        text = " ".join(m.content for m in messages)
        calls["structured"].append(schema.__name__)
        if schema is ParsedRequest:
            human = messages[-1].content
            ambiguous = "Engineer" in human and "software" not in human.lower()
            return ParsedRequest(role="Software Engineer" if not ambiguous else "Engineer", location="Texas", country_code="us",
                                 needs_clarification=ambiguous, clarifying_questions=["Which kind of engineer?"] if ambiguous else [])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["data analyst"], where="Bangalore", country_code="in")
        if schema is VariantList:
            return VariantList(variants=["business analyst"])
        if schema is BatchExtraction:
            ids = re.findall(r'"id": "(\w+)"', text)
            return BatchExtraction(items=[PostingExtraction(posting_id=i, relevant=True, skills=["Postgres", "Python", "Kubernetes"]) for i in ids])
        if schema is LLMBrief:
            return LLMBrief(summary="A busy market.", insights=[LLMInsight(topic="skills", statement="Python is common"),
                            LLMInsight(topic="compensation", statement="Pay is decent")], suggested_title="Data Analyst",
                            lead_skills=["PostgreSQL", "Python", "Unicorn"], outlook="Competitive", outlook_reason="Many employers.")
    monkeypatch.setattr(llm, "structured_call", structured)
    monkeypatch.setattr(llm, "get_tool_model", lambda t: FakeToolModel())
    monkeypatch.setenv("ADZUNA_APP_ID", "x"); monkeypatch.setenv("ADZUNA_APP_KEY", "y")
    return calls


def fake_api(monkeypatch, n_total, calls=None):
    def _get(url, params, tries=4):
        page = int(url.rsplit("/", 1)[1])
        if calls is not None: calls["api_pages"] += 1
        lo = (page - 1) * 50
        results = [{"id": i, "title": "Data Analyst", "company": {"display_name": f"Co{i % 7}"}, "location": {"display_name": f"Area{i}"},
                    "description": "We need Python, SQL and Postgres", "salary_min": 600000 + i, "salary_max": 800000, "salary_is_predicted": "0",
                    "created": "2026-12-01T00:00:00Z"} for i in range(lo, min(lo + 50, n_total))]
        return {"count": n_total, "results": results}
    monkeypatch.setattr(tools, "_get", _get)


def run(graph, inp, cfg):
    return graph.invoke(inp, cfg)


def test_clear_request_skips_pause_and_numbers_trace(fakes, monkeypatch, tmp_path):
    fake_api(monkeypatch, 120)
    g, cfg = build_graph(), {"configurable": {"thread_id": "t1"}}
    res = run(g, {"raw_request": "Software Engineer, Texas", "options": {"out_dir": str(tmp_path)}}, cfg)
    assert "__interrupt__" not in res and "ParsedRequest" in fakes["structured"]
    b = res["brief"]
    assert b["stats"]["demand"]["postings_relevant"] == 100          # 2 pages x 50, deduped
    sk = {s["skill"]: s["postings"] for s in b["stats"]["skills"]["top"]}
    assert sk["PostgreSQL"] == 100 and "Kubernetes" not in sk        # alias merged; ungrounded skill dropped
    assert b["recommendations"]["lead_skills"] == ["PostgreSQL", "Python"]   # 'Unicorn' filtered
    assert all(i["confidence"] == "High" for i in b["insights"] if i["topic"] == "skills")
    assert (tmp_path / "brief.json").exists()


def test_ambiguous_request_pauses_and_resumes_same_thread(fakes, monkeypatch, tmp_path):
    fake_api(monkeypatch, 60)
    g, cfg = build_graph(), {"configurable": {"thread_id": "t2"}}
    res = run(g, {"raw_request": "Engineer, Texas", "options": {"out_dir": str(tmp_path)}}, cfg)
    assert res["__interrupt__"][0].value["questions"] == ["Which kind of engineer?"]
    res = run(g, Command(resume=["software engineer"]), cfg)
    assert "__interrupt__" not in res
    assert res["brief"]["run_notes"]["questions_and_answers"][0]["answer"] == "software engineer"


def test_vague_answer_is_bounded(fakes, monkeypatch, tmp_path):
    fake_api(monkeypatch, 60)
    g, cfg = build_graph(), {"configurable": {"thread_id": "t3"}}
    res = run(g, {"raw_request": "Engineer, Texas", "options": {"out_dir": str(tmp_path)}}, cfg)
    for _ in range(2):
        if res.get("__interrupt__"): res = run(g, Command(resume=["dunno"]), cfg)
    assert "__interrupt__" not in res and "brief" in res           # forced to proceed after MAX_CLARIFY_ROUNDS


def test_retry_loop_is_bounded_at_two(fakes, monkeypatch, tmp_path):
    calls = fakes; fake_api(monkeypatch, 5, calls)
    g, cfg = build_graph(), {"configurable": {"thread_id": "t4"}}
    res = run(g, {"raw_request": "Software Engineer, Texas", "options": {"out_dir": str(tmp_path)}}, cfg)
    assert res["retries"] == 2 and res["brief"]["run_notes"]["retries_used"] == 2
    assert any("Broaden #2" in n for n in res["notes"])


def test_api_failure_does_not_crash(fakes, monkeypatch, tmp_path):
    def boom(*a, **k): raise tools.JobsAPIError("down")
    monkeypatch.setattr(tools, "_get", boom)
    g, cfg = build_graph(), {"configurable": {"thread_id": "t5"}}
    res = run(g, {"raw_request": "Software Engineer, Texas", "options": {"out_dir": str(tmp_path)}}, cfg)
    assert res["brief"]["stats"]["demand"]["postings_relevant"] == 0
    assert "No usable postings" in res["brief"]["summary"] and res["brief"]["run_notes"]["warnings"]


def test_plan_approval_pause(fakes, monkeypatch, tmp_path):
    fake_api(monkeypatch, 60)
    g, cfg = build_graph(), {"configurable": {"thread_id": "t6"}}
    res = run(g, {"raw_request": "Software Engineer, Texas", "options": {"require_plan_approval": True, "out_dir": str(tmp_path)}}, cfg)
    assert res["__interrupt__"][0].value["type"] == "approve_plan"
    res = run(g, Command(resume={"max_days_old": 14}), cfg)
    assert res["plan"]["max_days_old"] == 14 and "brief" in res


# ---------- pure-function tests ----------
def test_salary_normalisation():
    assert analytics.posting_salary({"salary_min": 30, "salary_max": 50, "salary_predicted": False}, "USD") == (40 * 2080, True)
    assert analytics.posting_salary({"salary_min": 100000, "salary_max": 120000, "salary_predicted": True}, "USD") == (None, False)
    assert analytics.posting_salary({"salary_min": None, "salary_max": None, "salary_predicted": False}, "USD") == (None, False)


def test_stats_outlier_and_disclosure():
    ps = [make_posting(i, sal=(100000, 120000)) for i in range(9)] + [make_posting(9, sal=(9000000, 9000000)), make_posting(10, sal=None)]
    ext = [{"posting_id": p["id"], "relevant": True, "skills": []} for p in ps]
    s = analytics.compute_stats(ps, ext, "INR", 11)
    assert s["pay"]["outliers_excluded"] == 1 and s["pay"]["postings_with_disclosed_pay"] == 9 and s["pay"]["median"] == 110000


def test_number_guard():
    allowed = analytics.allowed_numbers({"a": 0.45, "b": 850000})
    assert analytics.unverified_numbers("45% and INR 850,000", allowed) == []
    assert analytics.unverified_numbers("INR 990,000", allowed) == ["990,000"]
    share_allowed = analytics.allowed_numbers({"share": 0.182})
    assert analytics.unverified_numbers("18.2%", share_allowed) == []
    assert analytics.unverified_numbers("17.9%", share_allowed) == ["17.9"]
    assert analytics.unverified_numbers("45%", analytics.allowed_numbers({"share": 0.455})) == ["45"]


def test_clear_sample_numbers_match_stats():
    sample = Path(__file__).resolve().parents[1] / "samples" / "01_clear_data_analyst_bangalore" / "brief.json"
    brief = json.loads(sample.read_text(encoding="utf-8"))
    allowed = analytics.allowed_numbers(brief["stats"])
    prose = [brief["summary"], brief["hiring_outlook"]["reason"]]
    prose.extend(insight["statement"] for insight in brief["insights"])
    assert all(not analytics.unverified_numbers(text, allowed) for text in prose)


def test_models_use_openrouter_credentials(monkeypatch):
    calls = []

    def fake_init(model, **kwargs):
        calls.append((model, kwargs))
        return object()

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("SCOUT_MODEL", "openai:openai/gpt-4o-mini")
    monkeypatch.setenv("SCOUT_FALLBACK_MODEL", "openai:google/gemini-2.0-flash-001")
    monkeypatch.setattr(llm, "init_chat_model", fake_init)
    llm.primary.cache_clear()
    llm.fallback.cache_clear()
    try:
        llm.primary()
        llm.fallback()
    finally:
        llm.primary.cache_clear()
        llm.fallback.cache_clear()

    assert [model for model, _ in calls] == [
        "openai:openai/gpt-4o-mini",
        "openai:google/gemini-2.0-flash-001",
    ]
    assert all(kwargs["api_key"] == "test-key" for _, kwargs in calls)
    assert all(kwargs["base_url"] == "https://openrouter.ai/api/v1" for _, kwargs in calls)


def test_junk_skills_filtered():
    ps = [make_posting(i, desc="Senior Data Analyst: data analytics, SQL, Power BI") for i in range(3)]
    ext = [{"posting_id": p["id"], "relevant": True, "skills": ["data", "Data Analyst", "Senior Data Analyst", "data analytics", "SQL", "powerbi"]} for p in ps]
    s = analytics.compute_stats(ps, ext, "INR", 3, role="Data Analyst")
    assert {x["skill"] for x in s["skills"]["top"]} == {"SQL", "Power BI"}


def test_store_remembers_currency_across_runs(fakes, monkeypatch, tmp_path):
    fake_api(monkeypatch, 60)
    store_path = tmp_path / "store.json"
    orig = llm.structured_call

    def dispatch(schema, messages, attempts=2):
        if schema is ParsedRequest:
            human = messages[-1].content
            cur = "EUR" if "EUR" in human else None
            return ParsedRequest(role="Software Engineer", location="Berlin", country_code="de",
                                 currency=cur, needs_clarification=False)
        return orig(schema, messages, attempts)

    monkeypatch.setattr(llm, "structured_call", dispatch)
    g1 = build_graph(store=PersistentMemoryStore(store_path))
    r1 = run(g1, {"raw_request": "Software Engineer, Berlin, budget in EUR",
                  "options": {"out_dir": str(tmp_path / "r1"), "user_id": "alice"}},
             {"configurable": {"thread_id": "store-1"}})
    assert r1["brief"]["request"]["currency"] == "EUR"
    assert store_path.exists()

    # Second run on a fresh graph/store instance (different thread_id, no currency in request)
    g2 = build_graph(store=PersistentMemoryStore(store_path))
    r2 = run(g2, {"raw_request": "Software Engineer, Berlin",
                  "options": {"out_dir": str(tmp_path / "r2"), "user_id": "alice"}},
             {"configurable": {"thread_id": "store-2"}})
    assert r2["brief"]["request"]["currency"] == "EUR"
    assert any("currency=EUR" in a for a in r2["brief"]["run_notes"]["assumptions"])


def test_broaden_cleans_descriptive_location():
    from scout import nodes
    assert nodes._clean_where("Dallas-Fort Worth area") == "Dallas-Fort Worth"
    assert nodes._clean_where("San Francisco Bay Area") == "San Francisco"
    out = nodes.broaden({"plan": {"title_variants": ["Software Engineer"], "where": "Dallas-Fort Worth",
                                  "country_code": "us", "max_days_old": 30, "target_postings": 100,
                                  "distance_km": None, "rationale": ""},
                         "request": {"role": "Software Engineer"}, "postings": [], "retries": 0})
    assert out["plan"]["where"] == "Dallas"


def test_init_model_respects_direct_google_genai(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "init_chat_model", lambda model, **kw: calls.append((model, kw)) or object())
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    llm._init_model("google_genai:gemini-2.5-flash")
    assert calls[0][0] == "google_genai:gemini-2.5-flash"
    assert "base_url" not in calls[0][1]
