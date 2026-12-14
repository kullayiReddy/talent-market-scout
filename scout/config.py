"""Tunable constants. Every threshold used by the agent lives here so it can be justified in one place."""

MAX_CLARIFY_ROUNDS = 2      # after this many pauses we stop asking and proceed with stated assumptions
MAX_BROADEN_RETRIES = 2     # spec: at most two broaden-and-refetch loops
MIN_RELEVANT_POSTINGS = 15  # below this (heuristic title match) we consider the search "too thin"
MAX_TOOL_ROUNDS = 4         # model<->tool turns inside the fetch node
MAX_PAGES_PER_CALL = 5      # clamp on what the model may request in one tool call (5 x 50 = 250 postings)
RESULTS_PER_PAGE = 50       # Adzuna maximum
BATCH_SIZE = 40             # postings per LLM analysis call (keeps output reliable and context small)
MAX_POSTINGS_ANALYSED = 600 # hard cap on LLM analysis cost; newest postings are kept
DESCRIPTION_CHARS = 700     # per-posting text shown to the analysis LLM

# Adzuna country codes -> local currency. All postings in one run come from ONE country, so
# "one currency" is guaranteed by construction (no FX conversion, nothing to get wrong).
COUNTRY_CURRENCY = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL",
    "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "in": "INR",
    "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "za": "ZAR",
}

# A salary midpoint below this (in local currency) is treated as an HOURLY rate and annualised (x2080).
HOURLY_CUTOFF = {"USD": 400, "GBP": 300, "EUR": 300, "CAD": 400, "AUD": 400, "NZD": 400,
                 "SGD": 400, "CHF": 300, "INR": 3000, "BRL": 1500, "MXN": 3000, "PLN": 800, "ZAR": 3000}
HOURS_PER_YEAR = 2080

# Salary outlier fence relative to the median (after normalisation).
OUTLIER_LOW, OUTLIER_HIGH = 0.3, 3.0

# Confidence thresholds (justified in README).
CONF = {
    "volume":  {"high": 50, "medium": 15},   # demand / employers / recency: n relevant postings
    "skills":  {"high": 40, "medium": 15},   # n postings analysed
    "pay":     {"high": 30, "medium": 10},   # n postings disclosing pay
}
PAY_MAX_DISPERSION_FOR_HIGH = 0.6   # (p75-p25)/median must be <= this for High
PAY_MIN_DISCLOSURE_FOR_HIGH = 0.25  # below this share, pay evidence is capped at Medium (selection bias)
