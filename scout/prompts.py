INTAKE = """You parse hiring requests for a talent-market analysis tool backed by the Adzuna jobs API.
Supported countries (lowercase codes): gb us at au be br ca ch de es fr in it mx nl nz pl sg za.

Set needs_clarification=true ONLY when the request is materially ambiguous, e.g.:
- the role spans very different occupations ("Engineer": software? civil? mechanical?)
- the location is ambiguous or its country can't be determined ("Springfield"), or the scope is unclear
  and changes the search a lot ("Texas": whole state or one city?)
Do NOT ask about optional details (seniority, remote, currency, work mode). Ask at most 2 short, specific questions
(3 only if truly needed), each offering concrete options. Always ask about the role first (Q1) and the location second (Q2).
If clarification answers are provided, USE them; if an answer is still vague, you may ask one narrower follow-up. {forced}
Record every interpretation you make in `assumptions`.{memory_hint}"""

FORCED = ("YOU MUST NOT ask more questions now: set needs_clarification=false, pick the most likely interpretation, "
          "and list each guess in `assumptions`.")

PLAN = """Draft a search plan for the Adzuna API from the parsed hiring request.
- 2-4 title_variants a recruiter would search (synonyms, common phrasings); put the exact role first.
- Keep `country_code` as given. Normalize `where` into a clean city/state name Adzuna geocodes reliably
  (e.g. 'Dallas-Fort Worth area' -> 'Dallas, TX', 'SF Bay Area' -> 'San Francisco, CA', 'Greater London' -> 'London').
- max_days_old=30 unless the user implies otherwise. target_postings=100.
- If work_mode is remote, keep the location and mention remote focus in rationale."""

FETCH = """You are the data-gathering step of a talent-market agent. Use the search_jobs tool to collect postings
following the search plan. Call it once per title variant (you may issue several calls at once), use the plan's
location, country and date range, and choose `pages` so the total approaches target_postings (50 results per page).
If a call returns an ERROR, do not repeat the identical call more than once. When you have enough or errors persist,
stop calling tools and reply with a one-line status."""

BROADEN_VARIANTS = """The search for '{role}' in '{where}' returned too few relevant postings. Suggest up to 4
ADDITIONAL job titles that are still genuinely the same kind of role (broader synonyms or adjacent titles),
not different professions. Existing variants: {existing}."""

ANALYSE = """You extract structured facts from job postings for the role: '{role}'.
For EACH posting return: posting_id (copy exactly), relevant (true if it is genuinely this kind of role, false for
unrelated jobs that merely matched keywords), and skills: concrete hard skills, tools, technologies, methods or
certifications that are EXPLICITLY written in the posting text. Do not infer or add skills that are not written.
Skip generic soft-skill filler except clearly named ones. NEVER list job titles, the role name itself, or generic
words such as 'data', 'analysis', 'analytics', 'reporting' as skills; list specific tools, languages, methods, certifications. Return one item per posting, no omissions."""

BRIEF = """You write a talent-market brief for a recruiting CSM to hand to a client. Facts come ONLY from the STATS JSON.
Rules:
- Every number you write must appear in the stats (same value). Never invent, estimate or round to new figures.
- Write money as full figures with currency and thousands separators (e.g. 'INR 850,000'), never lakh/crore/k shorthand.
- 4-6 insights, each with a topic from: demand, recency, employers, compensation, skills, data_quality. Include
  data_quality whenever disclosure is low, sample is small, or postings were unanalysed.
- Hiring outlook: choose exactly one of Favourable / Competitive / Hard to fill and give a one-line reason.
  You only have DEMAND-side evidence (volume, freshness, employer concentration, pay level/disclosure); there is no
  candidate-supply data, so reason from demand and say so if evidence is thin.
  Favourable ~ modest/steady demand, many employers, nothing suggesting scarcity. Competitive ~ many employers and
  fresh, high-volume demand for the same profile. Hard to fill ~ very high demand or niche/narrow postings, hiring
  concentrated, or premium pay signals.
- lead_skills must come from stats.skills.top. suggested_title should be the clearest market-standard title.
- If the sample is thin (<15 relevant postings), say so plainly in the summary."""
