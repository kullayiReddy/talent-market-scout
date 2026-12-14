"""Pydantic models: LLM-facing schemas (what the model must return) and the final brief."""
from typing import Literal, Optional
from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Topic = Literal["demand", "recency", "employers", "compensation", "skills", "data_quality"]


# ---------- Step 1/2: intake ----------
class ParsedRequest(BaseModel):
    role: str = Field(description="Normalised job role, e.g. 'Data Analyst'")
    location: str = Field(description="City / region as the user stated it")
    country_code: Optional[str] = Field(None, description="Lowercase ISO-2 country code, or null if not determinable")
    seniority: Optional[str] = None
    work_mode: Literal["remote", "onsite", "hybrid", "any"] = "any"
    currency: Optional[str] = Field(None, description="Currency the user asked for, if any")
    needs_clarification: bool = Field(description="True ONLY if the request is materially ambiguous")
    clarifying_questions: list[str] = Field(default_factory=list, description="1-3 targeted questions if needs_clarification")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made to interpret the request")


# ---------- Step 3: plan ----------
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="1-5 job-title phrasings to search")
    where: str
    country_code: str
    max_days_old: int = 30
    target_postings: int = 100
    distance_km: Optional[int] = None
    rationale: str = ""


class VariantList(BaseModel):
    variants: list[str] = Field(description="Up to 4 additional, broader but still relevant job titles")


# ---------- Step 4: per-batch analysis ----------
class PostingExtraction(BaseModel):
    posting_id: str
    relevant: bool = Field(description="Does this posting match the requested role?")
    skills: list[str] = Field(default_factory=list, description="Concrete skills/tools/certifications named in the text")


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]


# ---------- Step 5: brief ----------
class LLMInsight(BaseModel):
    topic: Topic
    statement: str = Field(description="One finding. Use only numbers present in the stats.")


class LLMBrief(BaseModel):
    summary: str = Field(description="2-3 sentences")
    insights: list[LLMInsight] = Field(description="4-6 findings")
    suggested_title: str
    lead_skills: list[str] = Field(description="Top 5-8 skills to lead the job description with, from the stats")
    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line, citing demand-side evidence")


class Insight(BaseModel):
    topic: Topic
    statement: str
    confidence: Confidence      # set by code from evidence volume, not by the LLM
    n_postings: int             # set by code


class SalaryBand(BaseModel):
    low: float
    high: float
    currency: str
    period: str = "annual"
    basis: str = "middle 50% (p25-p75) of postings that disclose pay"


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[SalaryBand] = None
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[dict]
    postings_fetched: int
    postings_analysed: int
    postings_relevant: int
    retries_used: int
    assumptions: list[str]
    warnings: list[str]


class MarketBrief(BaseModel):
    request: dict
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    stats: dict
