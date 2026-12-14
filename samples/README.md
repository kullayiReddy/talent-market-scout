Run `./scripts/run_samples.sh` after filling `.env`; it writes, per run, `brief.json`, `brief.md` and `questions.md`
(the clarifying questions asked and the answers given; "No clarifying questions were asked." for the clear request).

Both checked-in snapshots were generated against the live Adzuna and OpenRouter APIs:
- `01_clear_data_analyst_bangalore/`: clear request (`Data Analyst, Bangalore`) — skips the clarifying pause, analyses 129 postings across parallel batches.
- `02_ambiguous_engineer_texas/`: ambiguous request (`Engineer, Texas`) — pauses for 2 targeted clarifying questions (role first, location second), normalises `"Dallas-Fort Worth area"` for Adzuna geocoding, and analyses 289 postings (>200) across parallel `Send()` batches.
