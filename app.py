"""Talent Market Scout: Streamlit frontend.   Run:  streamlit run app.py

The UI is a thin client over the same LangGraph graph the CLI uses:
  * graph.stream(..., stream_mode="updates") drives the live progress panel
  * an "__interrupt__" chunk becomes a form (clarifying questions / plan approval)
  * submitting the form resumes the SAME thread with Command(resume=...)
"""
import os
import uuid

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Talent Market Scout", page_icon="📊", layout="wide")

# Streamlit Cloud keeps keys in st.secrets; expose them as env vars for the agent.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str) and _v.strip():
            os.environ[_k] = os.environ.get(_k) or _v.strip()
        elif hasattr(_v, "items"):
            for _sk, _sv in _v.items():
                if isinstance(_sv, str) and _sv.strip():
                    os.environ[_sk] = os.environ.get(_sk) or _sv.strip()
except Exception:
    pass

from langgraph.types import Command  # noqa: E402

from scout.graph import build_graph  # noqa: E402

S = st.session_state
EXAMPLES = ["Data Analyst, Bangalore", "Engineer, Texas", "Registered Nurse, Chicago", "Product Manager, London"]
STEP_LABELS = {"intake": "Understanding the request", "clarify": "Asking you a question", "plan": "Planning the search",
               "plan_review": "Reviewing the plan", "fetch": "Fetching job postings", "broaden": "Broadening the search",
               "analyse_batch": "Analysing postings", "merge": "Computing statistics", "write_brief": "Writing the brief",
               "finalize": "Saving outputs"}
CONF_ICON = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}


def new_session():
    S.graph, S.thread, S.phase = build_graph(), str(uuid.uuid4()), "input"
    S.interrupt, S.final, S.log, S.error = None, None, [], None
    S.pop("req", None)
    S.pop("approve", None)


if "graph" not in S:
    new_session()
    S.setdefault("conc", 2)
    S.setdefault("user_id", "default")


def cfg():
    return {"configurable": {"thread_id": S.thread}, "max_concurrency": S.conc}


def describe(node, upd):
    upd = upd or {}
    if node == "intake" and "request" in upd:
        r = upd["request"]
        tail = " (needs clarification)" if r["needs_clarification"] else ""
        return f"**Understood:** {r['role']} in {r['location']} [{r.get('country_code') or '?'}]{tail}"
    if node == "plan" and "plan" in upd:
        p = upd["plan"]
        return f"**Search plan:** {', '.join(p['title_variants'])} · last {p['max_days_old']} days · target {p['target_postings']}"
    if node in ("fetch", "broaden", "plan_review") and upd.get("notes"):
        return f"**{STEP_LABELS[node]}:** {upd['notes'][-1]}"
    if node == "analyse_batch":
        return f"**Analysed a batch:** {len(upd.get('batch_extractions', []))} postings"
    if node == "merge" and "stats" in upd:
        return f"**Statistics ready:** {upd['stats']['demand']['postings_relevant']} relevant postings"
    if node == "finalize" and "output_paths" in upd:
        return f"**Saved to** `{upd['output_paths']['dir']}`"
    return f"**{STEP_LABELS.get(node, node)}**"


def drive(inp):
    """Run/resume the graph until it finishes or pauses, streaming progress into a status box."""
    S.interrupt, S.error = None, None
    with st.status("Agent is working...", expanded=True) as status:
        try:
            for chunk in S.graph.stream(inp, cfg(), stream_mode="updates"):
                for node, upd in chunk.items():
                    if node == "__interrupt__":
                        S.interrupt = upd[0].value
                        continue
                    line = describe(node, upd)
                    S.log.append(line)
                    st.write(line)
        except Exception as e:  # surface, don't crash the page
            S.error = f"{type(e).__name__}: {str(e)[:600]}"
            status.update(label="Run failed", state="error")
            S.phase = "error"
            return
        if S.interrupt:
            S.phase = "approve" if S.interrupt["type"] == "approve_plan" else "clarify"
            status.update(label="Waiting for your input", state="complete", expanded=False)
        else:
            S.final = S.graph.get_state(cfg()).values
            S.phase = "done"
            status.update(label="Done", state="complete", expanded=False)


def run_and_refresh(inp):
    drive(inp)
    st.rerun()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("📊 Talent Market Scout")
    st.caption("Human-in-the-loop LangGraph agent: hiring request → evidence-backed market brief.")
    st.markdown("**Examples**")
    for ex in EXAMPLES:
        if st.button(ex, key=f"ex_{ex}", disabled=S.phase != "input"):
            S.req = ex
    S.conc = st.slider("Parallel analysis batches", 1, 4, S.conc, help="Lower this if your LLM key hits rate limits.")
    st.text_input("Profile ID (long-term memory)", key="user_id", disabled=S.phase != "input")
    uid = (S.get("user_id") or "default").strip() or "default"
    saved_item = S.graph.store.get(("preferences", uid), "user_prefs") if getattr(S.graph, "store", None) else None
    if saved_item and saved_item.value:
        st.caption(f"Remembered preferences: `{saved_item.value}`")
        if st.button("Clear remembered preferences", key="clear_prefs", disabled=S.phase != "input"):
            S.graph.store.delete(("preferences", uid), "user_prefs")
            st.rerun()
    st.markdown("**Agent graph**")
    st.graphviz_chart("""digraph { rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#eef2ff", fontsize=11];
      intake -> clarify [label="ambiguous"]; clarify -> intake; intake -> plan [label="clear"];
      plan -> plan_review [style=dashed]; plan_review -> fetch; plan -> fetch;
      fetch -> broaden [label="too few (max 2)"]; broaden -> fetch;
      fetch -> analyse_batch [label="Send x N"]; analyse_batch -> merge; merge -> write_brief -> finalize;
      clarify [fillcolor="#fde68a"]; plan_review [fillcolor="#fde68a"]; }""")
    st.caption("Yellow = human-in-the-loop pauses.")
    if S.phase != "input" and st.button("↺ New request"):
        new_session(); st.rerun()

st.title("Talent Market Scout")

# ------------------------------------------------------------------ phases
if S.phase == "input":
    st.write("Describe a hiring need and I'll pull live postings and build a market brief: demand, pay, skills and outlook.")
    st.text_input("Hiring request", key="req", placeholder="e.g. Data Analyst, Bangalore")
    st.checkbox("Let me review the search plan before fetching", key="approve")
    if st.button("Build market brief", type="primary") and S.get("req", "").strip():
        uid = (S.get("user_id") or "default").strip() or "default"
        run_and_refresh({"raw_request": S.req.strip(), "options": {"require_plan_approval": bool(S.get("approve")), "user_id": uid}})

elif S.phase == "clarify":
    qs = S.interrupt["questions"]
    st.info("⏸ I need a bit more detail so I search the right market.")
    with st.form("clarify"):
        answers = [st.text_input(q, key=f"ans_{S.interrupt['round']}_{i}") for i, q in enumerate(qs)]
        go = st.form_submit_button("Continue", type="primary")
    if go:
        run_and_refresh(Command(resume=answers))

elif S.phase == "approve":
    plan = S.interrupt["plan"]
    st.info("⏸ Here's my search plan. Edit anything, or approve as is.")
    with st.form("plan"):
        variants = st.text_area("Job title variants (one per line)", "\n".join(plan["title_variants"]))
        c1, c2, c3 = st.columns(3)
        days = c1.number_input("Max posting age (days)", 1, 180, int(plan["max_days_old"]))
        target = c2.number_input("Target postings", 20, 500, int(plan["target_postings"]))
        dist = c3.number_input("Radius km (0 = none)", 0, 200, int(plan.get("distance_km") or 0))
        instr = st.text_input("Or describe a change in words (optional; overrides the fields above)")
        go = st.form_submit_button("Approve & fetch", type="primary")
    if go:
        resume = instr.strip() or {"title_variants": [v.strip() for v in variants.splitlines() if v.strip()],
                                   "max_days_old": int(days), "target_postings": int(target), "distance_km": int(dist) or None}
        run_and_refresh(Command(resume=resume))

elif S.phase == "error":
    st.error(S.error)
    st.caption("Check your .env / secrets (LLM and Adzuna keys), then start a new request.")

elif S.phase == "done":
    f = S.final
    b, md = f["brief"], f["markdown"]
    r, rec, o, st_ = b["request"], b["recommendations"], b["hiring_outlook"], b["stats"]
    d, p = st_["demand"], st_["pay"]
    st.subheader(f"{r['role']} · {r['location']}")
    st.write(b["summary"])
    {"Favourable": st.success, "Competitive": st.warning, "Hard to fill": st.error}[o["label"]](
        f"**Hiring outlook: {o['label']}**: {o['reason']}")

    m = st.columns(5)
    m[0].metric("Relevant postings", d["postings_relevant"])
    m[1].metric("API-reported matches", d["api_reported_total_matches"])
    m[2].metric("Median pay (annual)", f"{p['currency']} {p['median']:,}" if p["median"] else "n/a")
    m[3].metric("Pay disclosed", f"{p['disclosure_share']:.0%}")
    m[4].metric("Median posting age", f"{d['median_age_days']} d" if d["median_age_days"] is not None else "n/a")

    t1, t2, t3, t4 = st.tabs(["Brief", "Charts", "Run notes", "Raw JSON"])
    with t1:
        st.markdown("#### Insights")
        st.dataframe(pd.DataFrame([{"Confidence": f"{CONF_ICON[i['confidence']]} {i['confidence']}", "Finding": i["statement"],
                                    "Postings behind it": i["n_postings"]} for i in b["insights"]]),
                     hide_index=True)
        st.markdown("#### Recommendations")
        st.markdown(f"- **Suggested title:** {rec['suggested_title']}")
        sb = rec["salary_band"]
        st.markdown(f"- **Salary band:** {sb['currency']} {sb['low']:,.0f} – {sb['high']:,.0f} / year *(middle 50% of postings that disclose pay)*"
                    if sb else "- **Salary band:** not enough postings disclose pay to recommend one")
        st.markdown(f"- **Lead the job description with:** {', '.join(rec['lead_skills']) or 'n/a'}")
    with t2:
        c1, c2 = st.columns(2)
        sk = st_["skills"]["top"]
        if sk:
            c1.markdown("**Top skills (% of relevant postings)**")
            c1.bar_chart(pd.DataFrame({"skill": [s["skill"] for s in sk], "%": [round(s["share"] * 100, 1) for s in sk]}).set_index("skill"))
        emp = d["top_employers"]
        if emp:
            c2.markdown("**Top hiring employers (postings)**")
            c2.bar_chart(pd.DataFrame({"employer": [e["employer"] for e in emp], "postings": [e["postings"] for e in emp]}).set_index("employer"))
        if not sk and not emp:
            st.info("Not enough data to chart.")
    with t3:
        n = b["run_notes"]
        st.markdown("**Clarifying questions**")
        for x in n["questions_and_answers"]:
            st.markdown(f"- {x['question']} → **{x['answer']}**")
        if not n["questions_and_answers"]:
            st.caption("None needed.")
        st.markdown(f"**Postings:** {n['postings_fetched']} fetched · {n['postings_analysed']} analysed · "
                    f"{n['postings_relevant']} relevant · broaden retries used: {n['retries_used']}")
        st.markdown("**Assumptions**")
        for a in n["assumptions"]:
            st.markdown(f"- {a}")
        if n["warnings"]:
            with st.expander("Warnings & decisions"):
                for w in n["warnings"]:
                    st.markdown(f"- {w}")
        with st.expander("Agent trace"):
            for line in S.log:
                st.markdown(f"- {line}")
    with t4:
        st.json(b, expanded=False)

    import json
    c1, c2, _ = st.columns([1, 1, 4])
    c1.download_button("⬇ brief.json", json.dumps(b, indent=2, ensure_ascii=False), "brief.json", "application/json")
    c2.download_button("⬇ brief.md", md, "brief.md", "text/markdown")
    st.divider()
    if st.button("Make another request", type="primary", key="make_another_request"):
        new_session()
        st.rerun()
