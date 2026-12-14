import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    """Graph state. Values are plain JSON-compatible dicts (model_dump()'d Pydantic models) so the checkpointer
    can serialise them safely. `Annotated[..., operator.add]` fields are append-only reducers."""
    raw_request: str                                       # what the user typed
    options: dict                                          # require_plan_approval, out_dir
    request: dict                                          # ParsedRequest
    clarifications: Annotated[list[dict], operator.add]    # [{question, answer}] across all pauses
    clarify_rounds: int                                    # pauses used so far (bounded by MAX_CLARIFY_ROUNDS)
    pending_questions: list[str]                           # questions to show at the next pause
    plan: dict                                             # SearchPlan (overwritten by broaden)
    postings: list[dict]                                   # deduped pool across fetch retries
    total_matches: int                                     # API-reported total for the primary query
    heuristic_relevant: int                                # title-match count driving the retry decision
    fetch_errors: Annotated[list[str], operator.add]
    fatal_fetch_error: bool                                # e.g. bad API key: retrying is pointless
    retries: int                                           # broaden loops used (max 2)
    batch_extractions: Annotated[list[dict], operator.add] # fan-in of parallel Send() batches
    stats: dict                                            # deterministic numbers
    brief: dict                                            # MarketBrief
    markdown: str
    notes: Annotated[list[str], operator.add]              # decisions made along the way -> run notes
    output_paths: dict
