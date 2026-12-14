import json
import re
from datetime import datetime
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import llm, prompts
from .analytics import (allowed_numbers, compute_stats, dedupe, evidence, heuristic_relevant,
                        canon_skill, unverified_numbers)
from .config import *  # noqa: F401,F403
from .render import to_markdown
from .schemas import (BatchExtraction, HiringOutlook, Insight, LLMBrief, MarketBrief, ParsedRequest,
                      Recommendations, RunNotes, SalaryBand, SearchPlan, VariantList)
from .tools import search_jobs

SUPPORTED = set(COUNTRY_CURRENCY)


def _clean_where(loc: str) -> str:
    """Strip descriptive area/metro words that break Adzuna geocoding."""
    s = re.sub(r"\b(bay\s+area|metro\s+area|metropolitan\s+area|area|region)\b", "", loc, flags=re.I)
    s = re.sub(r"\bgreater\s+", "", s, flags=re.I)
    s = re.sub(r"\s+,", ",", s)
    return re.sub(r"\s{2,}", " ", s).strip(" ,") or loc.strip()


# =============================== STEP 1-2: intake + clarify ===============================
def intake(state, *, store: BaseStore | None = None):
    qa = state.get("clarifications", [])
    forced = state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS
    user_id = state.get("options", {}).get("user_id") or "default"
    saved = store.get(("preferences", user_id), "user_prefs") if store else None
    prefs = dict(saved.value) if saved else {}
    memory_hint = (f"\nRemembered user preferences from prior runs: {json.dumps(prefs)}. "
                   "Apply them as defaults ONLY when the current request does not state them.") if prefs else ""

    ctx = f"Request: {state['raw_request']}\n" + "".join(f"Q: {x['question']}\nA: {x['answer']}\n" for x in qa)
    p = llm.structured_call(ParsedRequest, [
        SystemMessage(prompts.INTAKE.format(forced=prompts.FORCED if forced else "", memory_hint=memory_hint)),
        HumanMessage(ctx),
    ])
    p.country_code = (p.country_code or "").lower() or None
    if p.currency:
        p.currency = p.currency.strip().upper()

    # Apply remembered preferences from LangGraph Store if still unspecified
    if not p.currency and prefs.get("currency"):
        p.currency = prefs["currency"]
        p.assumptions.append(f"Applied remembered preference from long-term store: currency={prefs['currency']}.")
    if p.work_mode == "any" and prefs.get("work_mode") in ("remote", "onsite", "hybrid"):
        p.work_mode = prefs["work_mode"]
        p.assumptions.append(f"Applied remembered preference from long-term store: work_mode={prefs['work_mode']}.")

    # Persist newly expressed preferences to LangGraph Store for future runs
    notes = []
    new_prefs = dict(prefs)
    if p.currency and p.currency != prefs.get("currency"):
        new_prefs["currency"] = p.currency
        notes.append(f"Saved user preference in Store ({user_id}): currency={p.currency}")
    if p.work_mode != "any" and p.work_mode != prefs.get("work_mode"):
        new_prefs["work_mode"] = p.work_mode
        notes.append(f"Saved user preference in Store ({user_id}): work_mode={p.work_mode}")
    if store and new_prefs != prefs:
        store.put(("preferences", user_id), "user_prefs", new_prefs)

    questions = p.clarifying_questions[:3]
    # deterministic guard: we cannot search without a supported country
    if not forced and p.country_code not in SUPPORTED and not (p.needs_clarification and questions):
        p.needs_clarification = True
        questions = [f"Which country is '{p.location}' in? (supported: {', '.join(sorted(SUPPORTED))})"]
    if forced or not questions:
        p.needs_clarification = False
        if forced and qa:
            p.assumptions.append("Clarification limit reached; proceeded with best-guess interpretation.")
    if p.needs_clarification and not questions:
        p.needs_clarification = False
    out = {"request": p.model_dump(), "pending_questions": questions if p.needs_clarification else []}
    if notes:
        out["notes"] = notes
    return out


def route_after_intake(state) -> str:
    """Decision 1: Is the request clear?"""
    return "clarify" if state["request"]["needs_clarification"] else "plan"


def clarify(state):
    """HUMAN-IN-THE-LOOP pause #1. Nothing before interrupt() may have side effects: on resume LangGraph
    re-runs this node from the top and interrupt() returns the user's answers."""
    qs = state["pending_questions"]
    answers = interrupt({"type": "clarify", "questions": qs, "round": state.get("clarify_rounds", 0) + 1})
    if isinstance(answers, str):
        answers = [answers]
    answers = list(answers) + ["(no answer given)"] * (len(qs) - len(answers))
    return {"clarifications": [{"question": q, "answer": str(a).strip() or "(no answer given)"} for q, a in zip(qs, answers)],
            "clarify_rounds": state.get("clarify_rounds", 0) + 1, "pending_questions": []}


# =============================== STEP 3: plan + gather ===============================
def plan(state):
    r = state["request"]
    p = llm.structured_call(SearchPlan, [SystemMessage(prompts.PLAN), HumanMessage(json.dumps(r))])
    p.country_code = r["country_code"] or p.country_code
    p.where = _clean_where(p.where or r["location"])
    p.max_days_old = max(1, min(p.max_days_old, 180))
    p.target_postings = max(20, min(p.target_postings, 500))
    uniq, seen = [], set()
    for v in p.title_variants:
        if v.lower() not in seen:
            seen.add(v.lower()); uniq.append(v)
    p.title_variants = uniq[:5]
    if r.get("role") and r["role"].lower() not in {v.lower() for v in p.title_variants}:
        p.title_variants.insert(0, r["role"])
    return {"plan": p.model_dump()}


def route_after_plan(state) -> str:
    return "plan_review" if state.get("options", {}).get("require_plan_approval") else "fetch"


def plan_review(state):
    """HUMAN-IN-THE-LOOP pause #2 (optional): approve or edit the plan before spending API calls.
    Resume with 'ok' / '' to approve, a dict of field overrides, or free text (LLM revises the plan)."""
    decision = interrupt({"type": "approve_plan", "plan": state["plan"]})
    plan_ = SearchPlan(**state["plan"])
    if isinstance(decision, dict):
        plan_ = plan_.model_copy(update={k: v for k, v in decision.items() if k in SearchPlan.model_fields})
        note = f"Plan edited by user: {decision}"
    elif isinstance(decision, str) and decision.strip().lower() not in ("", "ok", "y", "yes", "approve", "approved"):
        plan_ = llm.structured_call(SearchPlan, [SystemMessage(prompts.PLAN),
                                    HumanMessage(f"Current plan: {plan_.model_dump_json()}\nUser edit request: {decision}\n"
                                                 "Return the revised plan.")])
        plan_.country_code = state["plan"]["country_code"]
        note = f"Plan revised from user instruction: '{decision}'"
    else:
        note = "Search plan approved by user."
    return {"plan": plan_.model_dump(), "notes": [note]}


def fetch(state):
    """Tool-calling node. The MODEL decides which tool calls to make (titles, pages); code clamps unsafe args,
    parses the tool artifacts into state, dedupes, and falls back to deterministic calls if the model does nothing."""
    plan_ = state["plan"]
    pool, total, errors, fatal, ok_calls = list(state.get("postings", [])), state.get("total_matches", 0), [], False, 0

    def run_call(tc):
        nonlocal total, fatal, ok_calls
        args = {**tc["args"], "country": plan_["country_code"], "where": tc["args"].get("where") or plan_["where"]}
        args.setdefault("max_days_old", plan_["max_days_old"])
        if plan_.get("distance_km"):
            args["distance_km"] = plan_["distance_km"]
        try:
            msg = search_jobs.invoke({**tc, "args": args})
            art = msg.artifact or {}
        except Exception as e:
            return ToolMessage(f"ERROR: {e}", tool_call_id=tc["id"]), []
        if art.get("error"):
            errors.append(art["error"]); fatal = fatal or art.get("fatal", False)
        if art.get("postings"):
            ok_calls += 1; total = max(total, art.get("total", 0))
        return msg, art.get("postings", [])

    new = []
    try:
        model = llm.get_tool_model([search_jobs])
        msgs = [SystemMessage(prompts.FETCH), HumanMessage(
            f"Search plan: {json.dumps(plan_)}\nPostings already collected: {len(pool)}")]
        for _ in range(MAX_TOOL_ROUNDS):
            ai = model.invoke(msgs)
            msgs.append(ai)
            if not ai.tool_calls or fatal:
                break
            for tc in ai.tool_calls:
                tm, got = run_call(tc)
                new += got; msgs.append(tm)
    except Exception as e:
        errors.append(f"Tool-calling model failed: {type(e).__name__}: {str(e)[:150]}")

    if ok_calls == 0 and not fatal:   # model produced no usable call -> deterministic fallback
        for v in plan_["title_variants"]:
            _, got = run_call({"name": "search_jobs", "id": "fallback", "type": "tool_call",
                               "args": {"what": v, "where": plan_["where"], "country": plan_["country_code"],
                                        "max_days_old": plan_["max_days_old"], "pages": 2}})
            new += got
        if new:
            errors.append("Model made no successful tool call; used deterministic fallback fetch.")

    pool, dups = dedupe(pool + new)
    rel = sum(heuristic_relevant(p, plan_["title_variants"]) for p in pool)
    out = {"postings": pool, "total_matches": total, "heuristic_relevant": rel, "fatal_fetch_error": fatal,
           "fetch_errors": errors, "notes": [f"Fetch: +{len(new)} postings, {dups} duplicates removed, {len(pool)} unique "
                                             f"({rel} title-relevant)."]}
    return out


def route_after_fetch(state):
    """Decision 2: Enough postings? -> broaden & refetch (max 2), else analyse what we have."""
    if (state.get("heuristic_relevant", 0) < state.get("options", {}).get("min_postings", MIN_RELEVANT_POSTINGS)
            and state.get("retries", 0) < MAX_BROADEN_RETRIES and not state.get("fatal_fetch_error")):
        return "broaden"
    postings = sorted(state.get("postings", []), key=lambda p: p["age_days"] if p["age_days"] is not None else 9999)
    postings = postings[:MAX_POSTINGS_ANALYSED]
    if not postings:
        return "merge"
    role = state["request"]["role"]
    # Fan-out: one parallel analyse_batch per BATCH_SIZE postings (handles >200 postings by construction).
    return [Send("analyse_batch", {"role": role, "batch": postings[i:i + BATCH_SIZE]})
            for i in range(0, len(postings), BATCH_SIZE)]


def broaden(state):
    n = state.get("retries", 0) + 1
    p = SearchPlan(**state["plan"])
    empty_pool = len(state.get("postings", [])) == 0
    if empty_pool and "-" in p.where:
        p.where = p.where.split("-", 1)[0].strip()
    if n == 1:
        p.max_days_old = max(p.max_days_old, 90)
        try:
            extra = llm.structured_call(VariantList, [HumanMessage(prompts.BROADEN_VARIANTS.format(
                role=state["request"]["role"], where=p.where, existing=p.title_variants))]).variants
            p.title_variants = (p.title_variants + [v for v in extra if v.lower() not in {x.lower() for x in p.title_variants}])[:7]
        except llm.LLMError:
            pass
        msg = f"Broaden #1: where -> '{p.where}', date range -> {p.max_days_old} days, title variants -> {p.title_variants}"
    else:
        if empty_pool and "," in p.where:
            p.where = p.where.split(",", 1)[0].strip()
        p.max_days_old = 180
        p.distance_km = max(p.distance_km or 0, 100)
        msg = f"Broaden #2: where -> '{p.where}', date range -> 180 days, search radius -> {p.distance_km} km"
    return {"plan": p.model_dump(), "retries": n, "notes": [msg]}


# =============================== STEP 4: analyse (parallel) ===============================
def analyse_batch(payload):
    """Runs once per Send(). Receives its own payload, returns a slice of `batch_extractions` (reducer = append).
    If a batch fails it is split in halves and retried (up to 2 levels) so one bad call doesn't lose 40 postings."""
    batch, role = payload["batch"], payload["role"]

    def run(items):
        text = json.dumps([{"id": p["id"], "title": p["title"],
                            "text": p["description"][:DESCRIPTION_CHARS]} for p in items])
        return llm.structured_call(BatchExtraction, [SystemMessage(prompts.ANALYSE.format(role=role)), HumanMessage(text)]).items

    def analyse(items, depth=0):
        ids = {p["id"] for p in items}
        try:
            got = {i.posting_id: i for i in run(items) if i.posting_id in ids}
        except llm.LLMError as e:
            if len(items) > 1 and depth < 2:
                mid = len(items) // 2
                g1, e1 = analyse(items[:mid], depth + 1)
                g2, e2 = analyse(items[mid:], depth + 1)
                return {**g1, **g2}, e1 + e2
            return {}, [str(e)[:400]]
        missing = [p for p in items if p["id"] not in got]
        if missing and depth < 2:
            g2, e2 = analyse(missing, depth + 1)
            got.update(g2)
            return got, e2
        return got, []

    got, errs = analyse(batch)
    notes = [f"Analysis error: {e}" for e in errs[:1]]
    if len(got) < len(batch):
        notes.append(f"{len(batch) - len(got)} of {len(batch)} postings in a batch could not be analysed.")
    return {"batch_extractions": [i.model_dump() for i in got.values()], "notes": notes}


def merge(state):
    """Fan-in. Pure code: no LLM, so every number is reproducible from the postings."""
    cur = COUNTRY_CURRENCY.get(state["request"].get("country_code") or "", "USD")  # postings are in the local currency
    postings = state.get("postings", [])[:MAX_POSTINGS_ANALYSED]
    ext = state.get("batch_extractions", [])
    stats = compute_stats(postings, ext, cur, state.get("total_matches", 0), unanalysed=len(postings) - len(ext), role=state["request"]["role"])
    return {"stats": stats}


# =============================== STEP 5: brief ===============================
def _assemble(state, lb: LLMBrief | None, warnings: list[str]) -> MarketBrief:
    stats, req = state["stats"], state["request"]
    d, p, sk = stats["demand"], stats["pay"], stats["skills"]["top"]
    insights = []
    for i in (lb.insights if lb else []):
        n, conf = evidence(i.topic, stats)
        insights.append(Insight(topic=i.topic, statement=i.statement, confidence=conf, n_postings=n))
    top_names = [s["skill"] for s in sk]
    lead = [canon_skill(s) for s in (lb.lead_skills if lb else [])]
    lead = [s for s in lead if s in top_names][:8] or top_names[:6]
    band = SalaryBand(low=p["p25"], high=p["p75"], currency=p["currency"]) if p["p25"] and p["postings_with_disclosed_pay"] >= 5 else None
    if lb:
        summary, title, outlook = lb.summary, lb.suggested_title, HiringOutlook(label=lb.outlook, reason=lb.outlook_reason)
    else:   # deterministic template used when the LLM is unavailable or there is no data
        summary = (f"{d['postings_relevant']} relevant postings were analysed for {req['role']} in {req['location']}."
                   if d["postings_relevant"] else f"No usable postings were found for {req['role']} in {req['location']}.")
        title = req["role"]
        outlook = HiringOutlook(label="Competitive", reason="Insufficient evidence to judge; neutral default, treat as unknown.")
        if d["postings_relevant"]:
            insights.append(Insight(topic="demand", confidence=evidence("demand", stats)[1], n_postings=d["postings_relevant"],
                                    statement=f"{d['postings_relevant']} relevant postings; median age {d['median_age_days']} days."))
    qa_notes = state.get("clarifications", [])
    notes = RunNotes(questions_and_answers=qa_notes, postings_fetched=d["postings_fetched"], postings_analysed=d["postings_analysed"],
                     postings_relevant=d["postings_relevant"], retries_used=state.get("retries", 0),
                     assumptions=req.get("assumptions", []) + [
                         "Hiring outlook is a proxy from demand-side signals only; the jobs API has no candidate-supply data.",
                         f"All figures are in {p['currency']} (local currency of the search country); no FX conversion applied."
                         + (f" User asked for {req['currency']}." if req.get("currency") and req["currency"] != p["currency"] else "")],
                     warnings=warnings + state.get("fetch_errors", []) + state.get("notes", []))
    return MarketBrief(request=req, summary=summary, insights=insights,
                       recommendations=Recommendations(suggested_title=title, salary_band=band, lead_skills=lead),
                       hiring_outlook=outlook, run_notes=notes, stats=stats)


def write_brief(state):
    stats, warnings = state["stats"], []
    lb = None
    if stats["demand"]["postings_relevant"] > 0:
        allowed = allowed_numbers(stats)
        base = [SystemMessage(prompts.BRIEF), HumanMessage(
            f"REQUEST: {json.dumps(state['request'])}\nSTATS: {json.dumps(stats)}")]
        msgs = list(base)
        for attempt in range(2):   # second attempt only if the model wrote numbers that aren't in the stats
            try:
                lb = llm.structured_call(LLMBrief, msgs)
            except llm.LLMError as e:
                warnings.append(f"Brief LLM failed ({str(e)[:80]}); used deterministic template brief."); lb = None; break
            text = " ".join([lb.summary, lb.outlook_reason] + [i.statement for i in lb.insights])
            bad = unverified_numbers(text, allowed)
            if not bad:
                break
            if attempt == 0:
                msgs = base + [HumanMessage(f"These numbers are not in the stats: {bad}. Rewrite using only stats values.")]
            else:
                warnings.append(f"Unverified numbers remained in the brief text: {bad}")
    else:
        warnings.append("No relevant postings to analyse; brief contains no market claims.")
    brief = _assemble(state, lb, warnings)
    return {"brief": brief.model_dump(), "markdown": to_markdown(brief)}


def finalize(state):
    out = state.get("options", {}).get("out_dir") or f"outputs/{datetime.now():%Y%m%d-%H%M%S}"
    d = Path(out); d.mkdir(parents=True, exist_ok=True)
    (d / "brief.json").write_text(json.dumps(state["brief"], indent=2, ensure_ascii=False))
    (d / "brief.md").write_text(state["markdown"])
    qa = state.get("clarifications", [])
    (d / "questions.md").write_text("\n".join(f"- **Q:** {x['question']}\n  **A:** {x['answer']}" for x in qa) or "No clarifying questions were asked.")
    return {"output_paths": {"dir": str(d)}}
