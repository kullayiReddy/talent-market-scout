# Talent Market Scout: write-up

## Architecture
A `StateGraph` over a typed `ScoutState` (`scout/state.py`), compiled with a `MemorySaver` checkpointer for thread-scoped pause/resume and a `PersistentMemoryStore` (`scout/store.py`, subclassing LangGraph's `InMemoryStore`) for cross-run user preferences (`currency`, `work_mode` under namespace `("preferences", user_id)`). State holds only JSON-compatible dicts so any checkpointer can serialise it. Fields with `operator.add` reducers (`clarifications`, `fetch_errors`, `batch_extractions`, `notes`) are append-only, which is what makes parallel fan-in safe. Everything else is last-write-wins.

Nodes: `intake -> clarify? -> plan -> plan_review? -> fetch <-> broaden -> analyse_batch x N -> merge -> write_brief -> finalize`.
Both routing decisions are conditional edges on state, not prompts: *request clear?* reads `request.needs_clarification`; *enough postings?* compares a cheap title-match count with a threshold and `retries < 2`. I used a heuristic rather than the LLM for the second one because it runs every loop and must be deterministic and free.

I split responsibilities by what each does well: the LLM handles language (parsing, relevance, skill extraction, prose); code handles arithmetic (medians, shares, dedupe, salary normalisation, confidence tags). That is why every number in the brief traces to postings, and why a malformed LLM response degrades the prose, not the facts (a template brief is produced from stats if the LLM fails outright).

Fetching is real tool calling: the model chooses titles and pages for `search_jobs`; code clamps country/pages, normalises descriptive metro phrases (e.g. `"Dallas-Fort Worth area"` -> `"Dallas, TX"` so Adzuna geocoding resolves it), parses `ToolMessage.artifact` into state, dedupes, and falls back to deterministic calls if the model makes none. Analysis fans out with `Send` (40 postings per call), so >200 postings need no special path.

## Human-in-the-loop
`clarify` calls `interrupt({questions})` and the checkpointer (`MemorySaver`, keyed by `thread_id`) persists state. The caller resumes with `Command(resume=answers)` on the same thread; LangGraph re-enters the node, `interrupt()` returns the answers, they are appended to `clarifications`, and the edge returns to `intake`, which re-parses with Q&A. A vague answer can trigger one narrower follow-up; after two pauses `intake` is told to stop asking and record assumptions instead, so the loop is bounded. Nothing with side effects runs before `interrupt()` in the node, because the node re-executes on resume. An optional second pause lets the user approve or edit the search plan (dict overrides or free-text revision) before spending API calls.

## Failure modes (honest)
- **Truncated descriptions:** Adzuna returns ~500-character snippets, so skill shares undercount and pay-in-text is missed. I report shares as "of relevant postings", not as truth about the market.
- **Outlook is a proxy.** There is no supply data, so "Hard to fill / Competitive / Favourable" is the model's judgement from demand signals. It is labelled as such in run notes, but it is the least grounded part of the brief.
- **Relevance is judged twice** (title heuristic for the retry gate, LLM for stats), so the two can disagree, e.g. an unusual title spelling can trigger a needless broaden.
- **Dedupe is exact-key** on normalised title+company+location; reposted ads with edited titles survive.
- **Salary heuristics:** hourly detection is a per-currency cutoff; monthly pay would be mis-scaled; predicted salaries are discarded, which can leave small markets with no pay data.
- **Number guard is lexical**: it catches invented figures, not wrong interpretations of correct ones.
- **Live behaviour not exhaustively tested:** the offline suite fakes the LLM and API, so prompt quality across providers and Adzuna edge cases (odd locations, unsupported countries) are only lightly exercised.

## What's next
1. Persistent database checkpointer (SQLite/Postgres) and vector/semantic retrieval on the `Store` instead of local JSON files (`MemorySaver` loses paused threads on server restart).
2. Fetch full job pages (where terms allow) or use a second source to fix truncation and cross-board duplicates.
3. Embedding-based relevance and near-duplicate detection, replacing both heuristics.
4. Supply-side signals (e.g. public workforce statistics) to ground the outlook.
5. An evaluation set of ~30 roles with human-checked briefs, and LangSmith tracing to track regressions across models.
