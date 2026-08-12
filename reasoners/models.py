from __future__ import annotations

from pydantic import BaseModel, Field


class SourceItem(BaseModel):
    key: str
    title: str
    url: str
    published_date: str = ""
    author: str = ""
    highlights: list[str] = Field(default_factory=list)
    query: str = ""


class IdentitySeedPlan(BaseModel):
    queries: list[str] = Field(min_length=2, max_length=3)
    distinguishing_signals: list[str] = Field(default_factory=list, max_length=5)
    disambiguation_note: str
    confident: bool


class IdentityResolution(BaseModel):
    canonical_name: str
    professional_identity: str
    source_keys: list[str] = Field(default_factory=list)
    confident: bool


class IdentityCheck(BaseModel):
    matches: bool
    concerns: list[str] = Field(default_factory=list, max_length=4)
    source_keys: list[str] = Field(default_factory=list)
    confident: bool


class ThemeSpec(BaseModel):
    name: str
    objective: str
    queries: list[str] = Field(min_length=1, max_length=2)


class ResearchPlan(BaseModel):
    themes: list[ThemeSpec] = Field(min_length=3, max_length=5)
    routing_rationale: str
    confident: bool


class Claim(BaseModel):
    statement: str
    category: str
    source_keys: list[str] = Field(default_factory=list)
    is_inference: bool = False


class ClaimExtraction(BaseModel):
    summary: str
    claims: list[Claim] = Field(default_factory=list, max_length=8)
    confident: bool


class CoverageAssessment(BaseModel):
    coverage_score: float = Field(ge=0.0, le=1.0)
    gaps: list[str] = Field(default_factory=list, max_length=4)
    confident: bool


class ClaimVerification(BaseModel):
    accepted_claims: list[Claim] = Field(default_factory=list, max_length=8)
    rejected_notes: list[str] = Field(default_factory=list, max_length=5)
    confident: bool


class GapPlan(BaseModel):
    query: str
    rationale: str
    confident: bool


class ThemeResult(BaseModel):
    theme: str
    summary: str
    claims: list[Claim] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    coverage_score: float = Field(ge=0.0, le=1.0)
    sources: list[SourceItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ProfileSummary(BaseModel):
    headline: str
    executive_summary: str
    background: list[str] = Field(default_factory=list, max_length=6)
    confident: bool


class SignalSummary(BaseModel):
    likely_priorities: list[str] = Field(default_factory=list, max_length=6)
    recent_signals: list[str] = Field(default_factory=list, max_length=6)
    source_keys: list[str] = Field(default_factory=list)
    confident: bool


class OutreachPlan(BaseModel):
    conversation_starters: list[str] = Field(default_factory=list, max_length=6)
    messaging_angles: list[str] = Field(default_factory=list, max_length=6)
    cautions: list[str] = Field(default_factory=list, max_length=6)
    confident: bool
