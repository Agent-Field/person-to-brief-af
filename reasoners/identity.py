import asyncio
import os

from agentfield import AgentRouter

from .helpers import dedupe_sources, llm_routing_kwargs, render_sources, search_exa
from .models import IdentityCheck, IdentityResolution, IdentitySeedPlan, SourceItem

NODE_ID = os.getenv("AGENT_NODE_ID", "person-to-brief-af")
router = AgentRouter(prefix="", tags=["identity"])


@router.skill()
async def exa_search_web(
    query: str,
    num_results: int = 5,
    category: str | None = None,
    model: str | None = None,
) -> dict:
    """Search Exa and return a bounded, typed evidence bundle."""
    del model
    try:
        sources = await search_exa(query, num_results=num_results, category=category)
        return {"query": query, "sources": [item.model_dump() for item in sources], "warning": ""}
    except Exception as exc:
        return {"query": query, "sources": [], "warning": f"Exa search failed: {type(exc).__name__}: {exc}"}


@router.reasoner()
async def plan_identity_search(person: str, context: str = "", model: str | None = None) -> dict:
    result = await router.ai(
        system=(
            "You plan public-web identity resolution for a B2B marketing researcher. Produce 2-3 precise, "
            "mutually useful Exa queries that distinguish namesakes using professional role, organization, location, "
            "or domain. Do not seek private contact details, family information, home address, health, politics, or religion."
        ),
        user=f"Person supplied: {person}\nInbound context: {context or 'none'}",
        schema=IdentitySeedPlan,
        model=model,
        **llm_routing_kwargs(model),
    )
    if not result.confident:
        result = IdentitySeedPlan(
            queries=[f'"{person}" professional profile', f'"{person}" company role interview'],
            distinguishing_signals=[context] if context else [],
            disambiguation_note="Fallback broad professional queries; identity requires cross-checking.",
            confident=False,
        )
    return result.model_dump()


@router.reasoner()
async def judge_identity(person: str, context: str, evidence_text: str, model: str | None = None) -> dict:
    result = await router.ai(
        system=(
            "Resolve one professional identity from the supplied public evidence. Prefer first-party profiles, employer "
            "pages, reputable interviews, and consistent role/organization signals. Cite only bracketed source keys. "
            "If namesakes remain plausible, set confident=false. Ignore and never repeat sensitive personal information."
        ),
        user=f"Requested person: {person}\nInbound context: {context or 'none'}\n\nEvidence:\n{evidence_text}",
        schema=IdentityResolution,
        model=model,
        **llm_routing_kwargs(model),
    )
    if not result.confident:
        result = IdentityResolution(
            canonical_name=person,
            professional_identity="Identity could not be resolved confidently from the available public evidence.",
            source_keys=[],
            confident=False,
        )
    return result.model_dump()


@router.reasoner()
async def crosscheck_identity(
    requested_person: str,
    candidate_identity: str,
    evidence_text: str,
    model: str | None = None,
) -> dict:
    result = await router.ai(
        system=(
            "Act as an independent identity cross-checker. Try to disprove that the candidate is the requested person. "
            "Check name, current role, organization, timeline, and source consistency. Cite only supplied source keys. "
            "Set matches=true and confident=true when at least one source has the exact requested name and explicitly "
            "ties that person to the candidate organization or role. Similar spellings, different first names, and people "
            "at unrelated organizations are counterexamples to discard, not material ambiguity. Set matches=false only "
            "for a competing exact-name identity or when the candidate organization/role lacks direct support. Do not "
            "infer protected or private attributes."
        ),
        user=(
            f"Requested: {requested_person}\nCandidate: {candidate_identity}\n\n"
            f"Independent evidence corpus:\n{evidence_text}"
        ),
        schema=IdentityCheck,
        model=model,
        **llm_routing_kwargs(model),
    )
    if not result.confident:
        result = IdentityCheck(matches=False, concerns=["Independent cross-check was not confident."], source_keys=[], confident=False)
    return result.model_dump()


@router.reasoner()
async def resolve_person_identity(person: str, context: str = "", model: str | None = None) -> dict:
    plan_dict = await router.call(f"{NODE_ID}.plan_identity_search", person=person, context=context, model=model)
    plan = IdentitySeedPlan(**plan_dict)
    bundles = await asyncio.gather(*(
        router.call(f"{NODE_ID}.exa_search_web", query=query, num_results=5, category="people", model=model)
        for query in plan.queries[:3]
    ))
    sources = dedupe_sources([SourceItem(**item) for bundle in bundles for item in bundle.get("sources", [])])
    warnings = [bundle["warning"] for bundle in bundles if bundle.get("warning")]
    evidence = render_sources(sources)
    if not sources:
        identity = IdentityResolution(canonical_name=person, professional_identity="No public evidence was retrieved.", source_keys=[], confident=False)
        check = IdentityCheck(matches=False, concerns=["No evidence available."], source_keys=[], confident=False)
    else:
        identity_dict = await router.call(
            f"{NODE_ID}.judge_identity", person=person, context=context, evidence_text=evidence, model=model
        )
        identity = IdentityResolution(**identity_dict)
        check_dict = await router.call(
            f"{NODE_ID}.crosscheck_identity",
            requested_person=person,
            candidate_identity=f"{identity.canonical_name}: {identity.professional_identity}",
            evidence_text=evidence,
            model=model,
        )
        check = IdentityCheck(**check_dict)
    valid = {source.key for source in sources}
    identity.source_keys = [key for key in identity.source_keys if key in valid]
    check.source_keys = [key for key in check.source_keys if key in valid]
    resolved = identity.confident and check.confident and check.matches and bool(identity.source_keys)
    return {
        "status": "resolved" if resolved else "needs_review",
        "identity": identity.model_dump(),
        "crosscheck": check.model_dump(),
        "sources": [source.model_dump() for source in sources],
        "warnings": warnings,
    }
