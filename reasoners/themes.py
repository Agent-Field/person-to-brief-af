import asyncio
import os

from agentfield import AgentRouter

from .helpers import dedupe_sources, llm_routing_kwargs, merge_theme_results, render_sources, valid_claims
from .models import (
    ClaimExtraction,
    ClaimVerification,
    CoverageAssessment,
    GapPlan,
    ResearchPlan,
    SourceItem,
    ThemeResult,
    ThemeSpec,
)

NODE_ID = os.getenv("AGENT_NODE_ID", "person-to-brief-af")
router = AgentRouter(prefix="", tags=["adaptive-research"])
MAX_THEME_QUERIES = 2
MAX_RESEARCH_DEPTH = 1


@router.reasoner()
async def plan_research_themes(
    identity_text: str,
    inbound_context: str = "",
    team_goal: str = "prepare relevant, respectful marketing outreach",
    max_themes: int = 4,
    model: str | None = None,
) -> dict:
    result = await router.ai(
        system=(
            "You are a research director for ethical B2B inbound preparation. Select 3-5 non-overlapping themes whose "
            "answers will help a marketing team understand the person's professional context. Each theme gets 1-2 Exa "
            "queries. Cover current role/company, career expertise, recent public signals, and expressed priorities; add "
            "another theme only when context warrants it. Public professional facts only. Never target sensitive traits."
        ),
        user=(
            f"Resolved identity: {identity_text}\nInbound context: {inbound_context or 'none'}\n"
            f"Team goal: {team_goal}\nMaximum themes: {max(3, min(max_themes, 5))}"
        ),
        schema=ResearchPlan,
        model=model,
        **llm_routing_kwargs(model),
    )
    if not result.confident:
        name = identity_text.split(":", 1)[0]
        result = ResearchPlan(
            themes=[
                ThemeSpec(name="Current role and company", objective="Verify present responsibilities and company context.", queries=[f'"{name}" current role company']),
                ThemeSpec(name="Career and expertise", objective="Understand relevant professional background and demonstrated expertise.", queries=[f'"{name}" career biography expertise']),
                ThemeSpec(name="Recent public signals", objective="Find dated professional news, interviews, talks, or posts.", queries=[f'"{name}" interview news talk 2025 2026']),
                ThemeSpec(name="Priorities and point of view", objective="Identify publicly expressed business priorities and language.", queries=[f'"{name}" strategy priorities interview']),
            ],
            routing_rationale="Fallback professional research coverage.",
            confident=False,
        )
    result.themes = result.themes[: max(3, min(max_themes, 5))]
    return result.model_dump()


@router.reasoner()
async def extract_theme_claims(theme: str, objective: str, evidence_text: str, model: str | None = None) -> dict:
    result = await router.ai(
        system=(
            "Extract a concise theme summary and up to 8 useful professional claims from the bounded corpus. Every claim "
            "must cite one or more bracketed source keys. Separate observation from inference with is_inference=true. "
            "Prefer dated, decision-relevant facts and exact public viewpoints. Never include private contact, family, home, "
            "health, political, religious, ethnicity, sexuality, or other sensitive information."
        ),
        user=f"Theme: {theme}\nObjective: {objective}\n\nEvidence:\n{evidence_text}",
        schema=ClaimExtraction,
        model=model,
        **llm_routing_kwargs(model),
    )
    if not result.confident:
        result = ClaimExtraction(summary="Evidence was insufficient for confident extraction.", claims=[], confident=False)
    return result.model_dump()


@router.reasoner()
async def assess_theme_coverage(theme: str, objective: str, evidence_text: str, model: str | None = None) -> dict:
    result = await router.ai(
        system=(
            "Assess whether this evidence corpus answers the research objective with diversity, recency, and identity "
            "consistency. Return a calibrated 0-1 coverage score and only material gaps that another focused search could fill."
        ),
        user=f"Theme: {theme}\nObjective: {objective}\n\nEvidence:\n{evidence_text}",
        schema=CoverageAssessment,
        model=model,
        **llm_routing_kwargs(model),
    )
    if not result.confident:
        result = CoverageAssessment(coverage_score=0.35, gaps=["Coverage assessment was uncertain."], confident=False)
    return result.model_dump()


@router.reasoner()
async def verify_theme_claims(
    theme: str,
    candidate_claims: list[dict],
    evidence_text: str,
    model: str | None = None,
) -> dict:
    result = await router.ai(
        system=(
            "Independently verify candidate claims against the supplied excerpts. Accept only claims directly supported by "
            "their cited source keys, or clearly labeled inferences supported by multiple keys. Reject name collisions, "
            "overstatement, stale-role assumptions, and unsupported causality. Do not add new claims."
        ),
        user=f"Theme: {theme}\nCandidate claims: {candidate_claims}\n\nEvidence:\n{evidence_text}",
        schema=ClaimVerification,
        model=model,
        **llm_routing_kwargs(model),
    )
    if not result.confident:
        result = ClaimVerification(accepted_claims=[], rejected_notes=["Verifier was not confident."], confident=False)
    return result.model_dump()


@router.reasoner()
async def plan_gap_search(
    identity_text: str,
    theme: str,
    objective: str,
    gaps: list[str],
    model: str | None = None,
) -> dict:
    result = await router.ai(
        system=(
            "Write one precise Exa query that fills the most important remaining professional research gap without "
            "repeating the broad searches. Prefer a date, organization, event, publication, or first-party source signal."
        ),
        user=f"Identity: {identity_text}\nTheme: {theme}\nObjective: {objective}\nGaps: {'; '.join(gaps)}",
        schema=GapPlan,
        model=model,
        **llm_routing_kwargs(model),
    )
    if not result.confident:
        result = GapPlan(query=f'"{identity_text.split(":", 1)[0]}" {theme} official interview', rationale="Fallback focused query.", confident=False)
    return result.model_dump()


@router.reasoner()
async def research_theme(
    identity_text: str,
    theme: dict,
    depth: int = 0,
    seen_urls: list[str] | None = None,
    model: str | None = None,
) -> dict:
    spec = ThemeSpec(**theme)
    bundles = await asyncio.gather(*(
        router.call(f"{NODE_ID}.exa_search_web", query=query, num_results=5, category=None, model=model)
        for query in spec.queries[:MAX_THEME_QUERIES]
    ))
    prior_urls = set(seen_urls or [])
    sources = dedupe_sources([
        SourceItem(**item) for bundle in bundles for item in bundle.get("sources", []) if item.get("url") not in prior_urls
    ])
    warnings = [bundle["warning"] for bundle in bundles if bundle.get("warning")]
    if not sources:
        return ThemeResult(theme=spec.name, summary="No new public evidence was retrieved.", claims=[], gaps=[spec.objective], coverage_score=0.0, sources=[], warnings=warnings).model_dump()
    evidence = render_sources(sources)
    extraction_dict, coverage_dict = await asyncio.gather(
        router.call(f"{NODE_ID}.extract_theme_claims", theme=spec.name, objective=spec.objective, evidence_text=evidence, model=model),
        router.call(f"{NODE_ID}.assess_theme_coverage", theme=spec.name, objective=spec.objective, evidence_text=evidence, model=model),
    )
    extraction = ClaimExtraction(**extraction_dict)
    coverage = CoverageAssessment(**coverage_dict)
    valid_keys = {source.key for source in sources}
    candidate_claims = valid_claims(extraction.claims, valid_keys)
    verification_dict = await router.call(
        f"{NODE_ID}.verify_theme_claims",
        theme=spec.name,
        candidate_claims=[claim.model_dump() for claim in candidate_claims],
        evidence_text=evidence,
        model=model,
    )
    verification = ClaimVerification(**verification_dict)
    accepted = valid_claims(verification.accepted_claims, valid_keys)
    primary = ThemeResult(
        theme=spec.name,
        summary=extraction.summary,
        claims=accepted,
        gaps=coverage.gaps,
        coverage_score=coverage.coverage_score,
        sources=sources,
        warnings=[
            *warnings,
            *([f"Claim verifier rejected {len(verification.rejected_notes)} unsupported item(s)."] if verification.rejected_notes else []),
        ],
    )
    needs_depth = depth < MAX_RESEARCH_DEPTH and bool(coverage.gaps) and (coverage.coverage_score < 0.72 or len(accepted) < 2)
    if not needs_depth:
        return primary.model_dump()
    gap_dict = await router.call(
        f"{NODE_ID}.plan_gap_search",
        identity_text=identity_text,
        theme=spec.name,
        objective=spec.objective,
        gaps=coverage.gaps,
        model=model,
    )
    gap = GapPlan(**gap_dict)
    deep_dict = await router.call(
        f"{NODE_ID}.research_theme",
        identity_text=identity_text,
        theme=ThemeSpec(name=spec.name, objective=spec.objective, queries=[gap.query]).model_dump(),
        depth=depth + 1,
        seen_urls=[*prior_urls, *(source.url for source in sources)],
        model=model,
    )
    return merge_theme_results(primary, ThemeResult(**deep_dict)).model_dump()
