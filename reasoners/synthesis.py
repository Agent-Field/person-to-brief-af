import asyncio
import os
from datetime import datetime, timezone

from agentfield import AgentRouter

from .helpers import (
    build_pdf,
    attach_best_source_citations,
    dedupe_sources,
    evidence_based_outreach_fallback,
    evidence_based_signal_fallback,
    llm_routing_kwargs,
    neutralize_inferred_pronouns,
    public_professional_strings,
    public_professional_text,
    render_themes,
    source_registry,
)
from .models import OutreachPlan, ProfileSummary, SignalSummary, SourceItem, ThemeResult

NODE_ID = os.getenv("AGENT_NODE_ID", "person-to-brief-af")
router = AgentRouter(prefix="", tags=["brief-synthesis"])


@router.reasoner()
async def synthesize_profile(identity_text: str, themes_text: str, model: str | None = None) -> dict:
    current_date = datetime.now(timezone.utc).date().isoformat()
    result = await router.ai(
        system=(
            "Create a factual executive profile for a B2B marketing team. Distinguish verified background from unknowns. "
            "Do not invent chronology, achievements, personal details, or gender. Use the person's name or singular they; "
            "never infer gendered pronouns. Keep the tone concise and respectful."
        ),
        user=f"Current UTC date: {current_date}\nIdentity: {identity_text}\n\nVerified research:\n{themes_text}",
        schema=ProfileSummary,
        model=model,
        **llm_routing_kwargs(model),
    )
    if not result.confident:
        result = ProfileSummary(headline="Professional profile requires review", executive_summary="The verified corpus was not sufficient for a confident executive summary.", background=[], confident=False)
    return result.model_dump()


@router.reasoner()
async def synthesize_signals(
    identity_text: str,
    themes_text: str,
    valid_source_keys: list[str],
    model: str | None = None,
) -> dict:
    current_date = datetime.now(timezone.utc).date().isoformat()
    result = await router.ai(
        system=(
            "Identify likely professional priorities and dated recent signals from verified research. Phrase priorities as "
            "hypotheses unless directly stated. Cite only supplied keys. Avoid sensitive-attribute inference."
        ),
        user=f"Current UTC date: {current_date}\nIdentity: {identity_text}\nValid keys: {valid_source_keys}\n\nVerified research:\n{themes_text}",
        schema=SignalSummary,
        model=model,
        **llm_routing_kwargs(model),
    )
    result.source_keys = [key for key in result.source_keys if key in set(valid_source_keys)]
    if not result.confident or not result.source_keys:
        result = SignalSummary(likely_priorities=[], recent_signals=[], source_keys=[], confident=False)
    return result.model_dump()


@router.reasoner()
async def synthesize_outreach(
    identity_text: str,
    inbound_context: str,
    team_goal: str,
    themes_text: str,
    model: str | None = None,
) -> dict:
    current_date = datetime.now(timezone.utc).date().isoformat()
    result = await router.ai(
        system=(
            "Turn verified professional context into respectful marketing preparation, not manipulation. Suggest specific "
            "conversation starters and value-aligned messaging angles. Add cautions for weak evidence, assumptions, stale "
            "signals, and topics that would feel invasive. Never recommend using sensitive personal traits. Return 3-6 "
            "conversation starters and 3-6 messaging angles whenever at least two verified professional claims exist; "
            "lack of information about the marketer's product is not a reason to return empty lists—make the prompts "
            "discovery-oriented. Set confident=true when the suggestions stay within the verified corpus."
        ),
        user=(
            f"Current UTC date: {current_date}\nIdentity: {identity_text}\n"
            f"Inbound context: {inbound_context or 'none'}\nTeam goal: {team_goal}\n\n"
            f"Verified research:\n{themes_text}"
        ),
        schema=OutreachPlan,
        model=model,
        **llm_routing_kwargs(model),
    )
    if not result.confident:
        result = OutreachPlan(conversation_starters=[], messaging_angles=[], cautions=["Human review is required before outreach."], confident=False)
    return result.model_dump()


@router.reasoner()
async def assemble_person_brief(
    identity: dict,
    theme_results: list[dict],
    inbound_context: str = "",
    team_goal: str = "prepare relevant, respectful marketing outreach",
    model: str | None = None,
) -> dict:
    typed_results = [ThemeResult(**item) for item in theme_results]
    for result in typed_results:
        result.theme = public_professional_text(result.theme, "Professional research")
        result.summary = public_professional_text(result.summary, "No safe verified summary available.")
        safe_claims = []
        for claim in result.claims:
            claim.statement = public_professional_text(claim.statement)
            if claim.statement:
                safe_claims.append(claim)
        result.claims = safe_claims
        result.gaps = public_professional_strings(result.gaps)
        result.warnings = public_professional_strings(result.warnings)
    sources = dedupe_sources([source for result in typed_results for source in result.sources])
    identity["canonical_name"] = public_professional_text(identity.get("canonical_name"), "Person")
    identity["professional_identity"] = public_professional_text(
        identity.get("professional_identity"),
        "Resolved from cited public professional evidence.",
    )
    identity_text = f"{identity['canonical_name']}: {identity['professional_identity']}"
    themes_text = render_themes(typed_results)
    profile_dict, signals_dict, outreach_dict = await asyncio.gather(
        router.call(f"{NODE_ID}.synthesize_profile", identity_text=identity_text, themes_text=themes_text, model=model),
        router.call(f"{NODE_ID}.synthesize_signals", identity_text=identity_text, themes_text=themes_text, valid_source_keys=[item.key for item in sources], model=model),
        router.call(f"{NODE_ID}.synthesize_outreach", identity_text=identity_text, inbound_context=inbound_context, team_goal=team_goal, themes_text=themes_text, model=model),
    )
    profile = ProfileSummary(**profile_dict)
    signals = SignalSummary(**signals_dict)
    outreach = OutreachPlan(**outreach_dict)
    fallback_priorities, fallback_recent = evidence_based_signal_fallback(typed_results)
    if not signals.likely_priorities:
        signals.likely_priorities = fallback_priorities
    if not signals.recent_signals:
        signals.recent_signals = fallback_recent
    fallback_starters, fallback_angles = evidence_based_outreach_fallback(typed_results)
    if not outreach.conversation_starters:
        outreach.conversation_starters = fallback_starters
    if not outreach.messaging_angles:
        outreach.messaging_angles = fallback_angles
    cited_keys = {
        *identity.get("source_keys", []),
        *signals.source_keys,
        *(key for result in typed_results for claim in result.claims for key in claim.source_keys),
    }
    cited_sources = [source for source in sources if source.key in cited_keys] or sources[:10]
    cautions = public_professional_strings(list(dict.fromkeys([
        *outreach.cautions,
        *(warning for result in typed_results for warning in result.warnings if warning),
        *(f"Open gap in {result.theme}: {gap}" for result in typed_results for gap in result.gaps),
    ])))[:10]
    canonical_name = identity["canonical_name"]

    def neutralize_items(items: list[str]) -> list[str]:
        return [neutralize_inferred_pronouns(item, canonical_name) for item in items]

    brief = {
        "canonical_name": identity["canonical_name"],
        "professional_identity": identity["professional_identity"],
        "headline": public_professional_text(neutralize_inferred_pronouns(profile.headline, canonical_name), "Professional profile"),
        "executive_summary": public_professional_text(
            neutralize_inferred_pronouns(profile.executive_summary, canonical_name),
            "The cited public-professional corpus was insufficient for a safe summary.",
        ),
        "background": attach_best_source_citations(neutralize_items(public_professional_strings(profile.background)), typed_results),
        "likely_priorities": attach_best_source_citations(neutralize_items(public_professional_strings(signals.likely_priorities)), typed_results),
        "recent_signals": attach_best_source_citations(neutralize_items(public_professional_strings(signals.recent_signals)), typed_results),
        "conversation_starters": attach_best_source_citations(neutralize_items(public_professional_strings(outreach.conversation_starters)), typed_results),
        "messaging_angles": attach_best_source_citations(neutralize_items(public_professional_strings(outreach.messaging_angles)), typed_results),
        "cautions": neutralize_items(cautions),
    }
    pdf_path = build_pdf(brief, cited_sources)
    return {
        "brief": brief,
        "research_themes": [
            {
                "theme": result.theme,
                "summary": result.summary,
                "claims": [claim.model_dump() for claim in result.claims],
                "gaps": result.gaps,
                "coverage_score": result.coverage_score,
                "source_keys": [source.key for source in result.sources],
                "warnings": result.warnings,
            }
            for result in typed_results
        ],
        "sources": source_registry(cited_sources),
        "pdf_path": pdf_path,
        "confidence": "confident" if profile.confident and signals.confident and outreach.confident else "needs_review",
    }
