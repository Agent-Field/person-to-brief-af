import asyncio
import os

from agentfield import AgentRouter

from .helpers import (
    dedupe_sources,
    public_professional_strings,
    public_professional_text,
    source_registry,
)
from .models import IdentityResolution, ResearchPlan

NODE_ID = os.getenv("AGENT_NODE_ID", "person-to-brief-af")
router = AgentRouter(prefix="", tags=["orchestration"])


@router.reasoner(tags=["entry"])
async def research_person(
    person: str,
    context: str = "",
    team_goal: str = "prepare relevant, respectful marketing outreach",
    max_themes: int = 4,
    model: str | None = None,
) -> dict:
    """Resolve one person, adaptively research public professional context, and write a cited PDF brief."""
    person = public_professional_text(person.strip()[:200])
    context = public_professional_text(context.strip()[:1000])
    team_goal = public_professional_text(team_goal.strip()[:500])
    if len(person) < 2:
        return {
            "pdf_path": None,
            "research": {
                "status": "needs_input",
                "message": "Provide a person's name and company context.",
            },
        }
    identity_bundle = await router.call(
        f"{NODE_ID}.resolve_person_identity", person=person, context=context, model=model
    )
    identity = IdentityResolution(**identity_bundle["identity"])
    if identity_bundle["status"] != "resolved":
        safe_identity = identity.model_dump()
        safe_identity["canonical_name"] = public_professional_text(
            safe_identity["canonical_name"], person
        )
        safe_identity["professional_identity"] = public_professional_text(
            safe_identity["professional_identity"],
            "Identity could not be resolved confidently from public professional evidence.",
        )
        safe_crosscheck = dict(identity_bundle["crosscheck"])
        safe_crosscheck["concerns"] = public_professional_strings(safe_crosscheck.get("concerns", []))
        return {
            "pdf_path": None,
            "research": {
                "status": "needs_identity_review",
                "identity_candidate": safe_identity,
                "crosscheck": safe_crosscheck,
                "sources": source_registry(identity_bundle["sources"]),
                "warnings": public_professional_strings(identity_bundle["warnings"]),
                "message": "Multiple people may match. Add company, role, location, or profile URL and run again.",
            },
        }
    identity.canonical_name = public_professional_text(identity.canonical_name, person)
    identity.professional_identity = public_professional_text(
        identity.professional_identity,
        "Resolved from cited public professional evidence.",
    )
    identity_text = f"{identity.canonical_name}: {identity.professional_identity}"
    plan_dict = await router.call(
        f"{NODE_ID}.plan_research_themes",
        identity_text=identity_text,
        inbound_context=context,
        team_goal=team_goal,
        max_themes=max(3, min(max_themes, 5)),
        model=model,
    )
    plan = ResearchPlan(**plan_dict)
    theme_results = await asyncio.gather(*(
        router.call(f"{NODE_ID}.research_theme", identity_text=identity_text, theme=theme.model_dump(), depth=0, seen_urls=[], model=model)
        for theme in plan.themes[:5]
    ))
    assembled = await router.call(
        f"{NODE_ID}.assemble_person_brief",
        identity=identity.model_dump(),
        theme_results=list(theme_results),
        inbound_context=context,
        team_goal=team_goal,
        model=model,
    )
    all_sources = dedupe_sources([
        *identity_bundle["sources"],
        *assembled.get("sources", []),
    ])
    assembled["sources"] = source_registry(all_sources)
    assembled.update({
        "status": "succeeded",
        "model_route": model or os.getenv("AI_MODEL", "openrouter/minimax/minimax-m2.7"),
        "provider_policy": "groq_only_no_fallbacks" if model is None else "explicit_model_override",
        "identity_crosscheck": {
            **identity_bundle["crosscheck"],
            "concerns": public_professional_strings(identity_bundle["crosscheck"].get("concerns", [])),
        },
        "routing_rationale": public_professional_text(plan.routing_rationale),
        "budgets": {"max_themes": min(max_themes, 5), "queries_per_theme": 2, "max_gap_depth": 1, "results_per_query": 5},
        "method_note": "Public professional web research for marketing preparation. Verify time-sensitive claims before use.",
    })
    # Keep the generated artifact as the first top-level entry-reasoner field.
    # The control plane canonicalizes flat JSON object keys, so the complete
    # dossier is intentionally nested under `research` after the PDF deliverable.
    pdf_path = assembled.pop("pdf_path")
    return {"pdf_path": pdf_path, "research": assembled}
