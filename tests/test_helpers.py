import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from pypdf import PdfReader

from reasoners.helpers import (
    _link_source_keys,
    attach_best_source_citations,
    build_pdf,
    clean_web_text,
    dedupe_sources,
    evidence_based_outreach_fallback,
    evidence_based_signal_fallback,
    llm_routing_kwargs,
    neutralize_inferred_pronouns,
    public_professional_text,
    public_professional_strings,
    slugify,
    source_registry,
    valid_claims,
)
from reasoners.models import Claim, SourceItem, ThemeResult


class HelperTests(unittest.TestCase):
    def test_default_model_is_hard_pinned_to_groq(self):
        routing = llm_routing_kwargs()
        self.assertEqual(routing["extra_body"]["provider"]["only"], ["groq"])
        self.assertFalse(routing["extra_body"]["provider"]["allow_fallbacks"])

    def test_empty_outreach_gets_evidence_based_fallbacks(self):
        result = ThemeResult(
            theme="AI work",
            summary="Verified work.",
            claims=[Claim(statement="Morgan developed an LLM-powered news platform", category="project", source_keys=["SRC-1"])],
            coverage_score=0.8,
            sources=[SourceItem(key="SRC-1", title="Profile", url="https://example.com/profile")],
        )
        starters, angles = evidence_based_outreach_fallback([result])
        self.assertIn("AI and LLM delivery", starters[0])
        self.assertIn("SRC-1", starters[0])
        self.assertIn("reliable AI delivery", angles[0])

    def test_signal_fallbacks_are_cited(self):
        result = ThemeResult(
            theme="Priorities and recent activity",
            summary="Verified work.",
            claims=[Claim(statement="Morgan published an AI article in 2026", category="publication", source_keys=["SRC-1"])],
            coverage_score=0.8,
            sources=[SourceItem(key="SRC-1", title="Article", url="https://example.com/article")],
        )
        priorities, recent = evidence_based_signal_fallback([result])
        self.assertIn("SRC-1", priorities[0])
        self.assertIn("SRC-1", recent[0])

    def test_inferred_gender_pronouns_are_neutralized(self):
        self.assertEqual(
            neutralize_inferred_pronouns("She leads projects and her work is public.", "Morgan Lee"),
            "Morgan Lee leads projects and their work is public.",
        )

    def test_synthesized_items_get_best_matching_claim_citation(self):
        result = ThemeResult(
            theme="AI work",
            summary="Verified work.",
            claims=[Claim(statement="Morgan developed an LLM-powered news platform", category="project", source_keys=["SRC-1"])],
            coverage_score=0.8,
            sources=[SourceItem(key="SRC-1", title="Profile", url="https://example.com/profile")],
        )
        items = attach_best_source_citations(["Developed an LLM-powered platform for news"], [result])
        self.assertEqual(items, ["Developed an LLM-powered platform for news (SRC-1)"])

    def test_known_source_keys_become_clickable_external_links(self):
        linked = _link_source_keys("Signal (SRC-1)", {"SRC-1": "https://example.com/evidence?a=1&b=2"})
        self.assertIn('<link href="https://example.com/evidence?a=1&amp;b=2"', linked)
        self.assertIn("<u>SRC-1</u>", linked)

    def test_slugify_is_path_safe(self):
        self.assertEqual(slugify("Patrick Collison / Stripe"), "patrick-collison-stripe")

    def test_web_text_is_safe_for_strict_json(self):
        self.assertEqual(clean_web_text("line one\nline two\x00tail"), "line one line two tail")

    def test_final_privacy_membrane_filters_personal_topics(self):
        items = [
            "Discuss product strategy",
            "Research their hobbies",
            "Ask about spouse",
            "Do not inquire about fatherhood",
            "Open gap: salary and compensation details",
        ]
        self.assertEqual(public_professional_strings(items), ["Discuss product strategy"])

    def test_mixed_professional_and_email_text_drops_contact_sentence(self):
        value = "Leads enterprise sales. Email jane@example.com"
        self.assertEqual(public_professional_text(value), "Leads enterprise sales.")
        claims = [Claim(statement=value, category="role", source_keys=["SRC-1"])]
        kept = valid_claims(claims, {"SRC-1"})
        self.assertEqual([item.statement for item in kept], ["Leads enterprise sales."])

    def test_dedupe_sources_keeps_richer_excerpt(self):
        sparse = SourceItem(key="SRC-1", title="A", url="https://example.com/a", highlights=["short"])
        rich = SourceItem(key="SRC-1", title="A", url="https://example.com/a", highlights=["a much richer excerpt"])
        result = dedupe_sources([sparse, rich])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].highlights, ["a much richer excerpt"])
        self.assertNotIn("highlights", source_registry(result)[0])

    def test_claim_filter_drops_bad_keys_and_sensitive_content(self):
        claims = [
            Claim(statement="Leads the company", category="role", source_keys=["SRC-1"]),
            Claim(statement="Personal phone is 555-0100", category="private", source_keys=["SRC-1"]),
            Claim(statement="Unsupported", category="role", source_keys=["SRC-X"]),
        ]
        kept = valid_claims(claims, {"SRC-1"})
        self.assertEqual([item.statement for item in kept], ["Leads the company"])

    def test_pdf_builder_writes_a_valid_pdf(self):
        brief = {
            "canonical_name": "Test Person",
            "headline": "Professional profile",
            "executive_summary": "A concise verified summary.",
            "professional_identity": "Executive at Example Co.",
            "background": ["One item"],
            "likely_priorities": ["One priority"],
            "recent_signals": ["One signal"],
            "conversation_starters": ["One starter"],
            "messaging_angles": ["One angle"],
            "cautions": ["Verify recency"],
        }
        source = SourceItem(key="SRC-1", title="Example", url="https://example.com")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(build_pdf(brief, [source], output_root=directory))
            self.assertTrue(path.is_absolute())
            self.assertTrue(path.read_bytes().startswith(b"%PDF"))

    def test_pdf_builder_preserves_pdf_subdirectory_in_host_response(self):
        brief = {
            "canonical_name": "Test Person",
            "headline": "Professional profile",
            "executive_summary": "A concise verified summary.",
            "professional_identity": "Executive at Example Co.",
        }
        source = SourceItem(key="SRC-1", title="Example", url="https://example.com")
        with tempfile.TemporaryDirectory() as directory:
            container_root = Path(directory) / "output"
            host_root = Path(directory) / "host-output"
            with patch.dict("os.environ", {"OUTPUT_RESPONSE_ROOT": str(host_root)}):
                response_path = Path(build_pdf(brief, [source], output_root=str(container_root / "pdf")))
            self.assertEqual(response_path.parent, host_root / "pdf")
            self.assertTrue((container_root / "pdf" / response_path.name).is_file())

    def test_pdf_includes_agentfield_and_project_links(self):
        brief = {
            "canonical_name": "Test Person",
            "headline": "Professional profile",
            "executive_summary": "A concise verified summary.",
            "professional_identity": "Executive at Example Co.",
        }
        source = SourceItem(key="SRC-1", title="Example", url="https://example.com")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(build_pdf(brief, [source], output_root=directory))
            reader = PdfReader(path)
            urls = {
                str(annotation.get_object().get("/A", {}).get("/URI", ""))
                for page in reader.pages
                for annotation in page.get("/Annots", [])
            }
            self.assertIn("https://agentfield.ai", urls)
            self.assertIn("https://github.com/Agent-Field/person-to-brief-af", urls)


if __name__ == "__main__":
    unittest.main()
