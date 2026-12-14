# Talent Market Scout Agent

A human-in-the-loop **LangGraph** agent that turns a hiring request ("Data Analyst, Bangalore") into an evidence-backed
talent-market brief: open jobs, pay, in-demand skills, and a hiring outlook, as JSON **and** Markdown.

## Graph

```
START -> intake --(ambiguous?)--> clarify  [interrupt #1] --> intake (re-parse with answers)
            |clear
            v
          plan --(approval on?)--> plan_review [interrupt #2, optional]
            |                          |
            v                          v
          fetch  (LLM tool-calling over @tool search_jobs; dedupe) <---- broaden (max 2)
            |  too few relevant? ------------------------------------------^
            |  enough / retries used up
            v
   Send() x N  ->  analyse_batch (parallel, 40 postings each)  ->  merge (pure code)  ->  write_brief  ->  finalize -> END
```

| Requirement | Where |
|---|---|
| `StateGraph` + typed state | `scout/state.py`, `scout/graph.py` |
| `interrupt()` / `Command(resume=)` + `MemorySaver` | `nodes.clarify`, `nodes.plan_review`, `cli.py`, `app.py` |
| Conditional edges (2 decisions) | `route_after_intake` (clear?), `route_after_fetch` (enough postings?) |
| `@tool` bound to the model | `tools.search_jobs`, bound in `nodes.fetch` |
| Pydantic structured output | `scout/schemas.py`, `llm.structured_call` |
| Extras + Stretch goal | 2nd pause (plan approval), `Send` parallel batches (>200 postings), retry + fallback model, Streamlit UI, LangGraph `Store` long-term memory (`scout/store.py`) |

## Design principles
1. **The LLM reads and writes; code counts.** The model only (a) parses the request, (b) flags relevance and lists skills per posting, (c) writes prose. All counts, medians, percentiles and shares come from `analytics.py`, so every number traces to postings.
2. **Guardrails against hallucination.** Extracted skills must literally appear in the posting text (else dropped and counted); numbers in the brief prose are checked against the stats (one rewrite, then a warning in run notes); recommended skills must come from the computed top skills; salary band is taken from stats, not the model.
3. **Confidence tags are computed, not self-reported** (`config.CONF`):
   - volume/demand/employers/recency: High >= 50 relevant postings, Medium >= 15, else Low
   - skills: High >= 40, Medium >= 15
   - pay: High >= 30 disclosing postings **and** (p75-p25)/median <= 0.6 **and** >= 25% of postings disclose pay; Medium >= 10; else Low. Low disclosure caps at Medium because employers that publish pay are not a random sample.
4. **Salary hygiene:** Adzuna's *predicted* salaries are ignored (not employer-disclosed); sub-threshold midpoints are treated as hourly and annualised (x2080); outliers beyond 0.3x-3x median are dropped and counted. One country per run means one currency, no FX.
5. **Bounded loops:** clarification rounds (2), broaden retries (2), tool rounds (4). When a bound is hit the agent proceeds and says so in run notes.
6. **Long-term memory (`scout/store.py`):** A JSON-backed LangGraph `Store` (`PersistentMemoryStore` extending `InMemoryStore`) persists user preferences (`currency`, `work_mode`) per `user_id` across runs and restarts, applying them as defaults when a new request omits them.

## Setup
### Windows PowerShell
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Add ADZUNA_APP_ID, ADZUNA_APP_KEY, and OPENROUTER_API_KEY to .env
python -m scout.cli "Data Analyst, Bangalore"
python -m scout.cli "Engineer, Texas" --answers "Software engineer" "Dallas-Fort Worth area"
python -m scout.cli "Data Analyst, Bangalore" --approve-plan
python -m scout.cli "Backend Engineer, Berlin, budget in EUR" --user-id alice
python -m scout.cli "Data Analyst, London" --user-id alice   # remembers EUR preference from Store
streamlit run app.py
python -m pytest -q --basetemp=.pytest-basetemp
```

### macOS / Linux
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # add ADZUNA_APP_ID/KEY and OPENROUTER_API_KEY
python -m scout.cli "Data Analyst, Bangalore"
python -m scout.cli "Engineer, Texas" --answers "Software engineer" "Dallas-Fort Worth area"
python -m scout.cli "Data Analyst, Bangalore" --approve-plan
streamlit run app.py
pytest -q
./scripts/run_samples.sh
```
Models are routed through OpenRouter (or directly via `google_genai:` / `anthropic:` / `openai:` if those provider keys are set). Set `OPENROUTER_API_KEY` in `.env`, then choose OpenRouter model IDs with `SCOUT_MODEL` and optionally `SCOUT_FALLBACK_MODEL`, for example `openai:openai/gpt-4o-mini` and `openai:google/gemini-2.5-flash-lite`. `SCOUT_MAX_TOKENS` (default `2048`) caps per-call token reservation so parallel batches do not trigger provider in-flight credit limits.

## Frontend (Streamlit)
**Live deployed app:** https://talent-market-scout-pntrd3dvnaxwr5kpzhbhf2.streamlit.app/

```bash
streamlit run app.py
```
Enter a request, watch the agent's steps stream in live, answer the clarifying questions (or review/edit the search plan) in a form, then get the brief with metrics, charts, run notes and JSON/Markdown downloads. The UI is a thin client over the same graph: `graph.stream(stream_mode="updates")` drives progress, an `__interrupt__` chunk becomes a form, and submitting resumes the same thread with `Command(resume=...)`.

**Deploy (free link):** push the repo to GitHub, then on https://share.streamlit.io choose *New app* -> repo, branch `main`, file `app.py`, and paste the values from `.streamlit/secrets.toml.example` into *Advanced settings -> Secrets*. Never commit real keys.

## Known limitations
- **Adzuna descriptions are truncated snippets**, so skills/pay mentioned later in the full ad are invisible. Skill shares are lower bounds.
- Adzuna's `count` is an estimate of total matches before relevance filtering; "jobs open" is reported both ways.
- **Hiring outlook uses demand-side proxies only**; no candidate-supply data exists in the API.
- Postings may be duplicated across employers/aggregators with different titles; fuzzy dedupe is exact-key on normalised title+company+location.
- Pay detection assumes annual or hourly values; monthly salaries would be mis-scaled. Thresholds are per-currency heuristics.
- `MemorySaver` is in-process; a server restart loses paused runs (swap in `SqliteSaver`/`PostgresSaver`).
- Only the countries Adzuna supports. Free-tier rate limits apply (retry with backoff, then partial results).
- Not run against live APIs in CI; offline tests cover the graph, not LLM answer quality.
