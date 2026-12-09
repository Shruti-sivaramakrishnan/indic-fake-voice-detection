import pytest

from user_guidance import (
    CYBERCRIME_URL,
    EMERGENCY_HELPLINE,
    FINANCIAL_FRAUD_HELPLINE,
    SANCHAR_SAATHI_URL,
    get_guidance_plan,
)


@pytest.mark.parametrize("verdict", ["real", "fake", "uncertain"])
@pytest.mark.parametrize("language", ["English", "Hindi", "Tamil", "Kannada"])
def test_guidance_is_complete_for_every_interface_language(verdict, language):
    plan = get_guidance_plan(verdict, language)

    assert plan.verdict == verdict
    assert plan.title
    assert plan.intro
    assert len(plan.steps) == 5
    assert all(step.title and step.body for step in plan.steps)
    assert plan.evidence_title
    assert plan.evidence_body
    assert plan.caution


def test_unknown_verdict_uses_cautious_inconclusive_path():
    plan = get_guidance_plan("unexpected", "English")

    assert plan.verdict == "uncertain"
    assert "inconclusive" in plan.intro.lower()


def test_fake_guidance_prioritizes_stopping_and_preserving_evidence():
    plan = get_guidance_plan("fake", "English")
    combined = " ".join([plan.intro, *(step.body for step in plan.steps)])

    assert "Do not send money" in combined
    assert "original audio" in combined
    assert FINANCIAL_FRAUD_HELPLINE in combined
    assert EMERGENCY_HELPLINE in combined


def test_guidance_distinguishes_screening_from_proof():
    plan = get_guidance_plan("fake", "English")

    assert "screening result" in plan.evidence_body
    assert "not proof" in plan.evidence_body
    assert "based only on this model result" in plan.caution


def test_reporting_routes_are_official_https_services():
    assert CYBERCRIME_URL == "https://www.cybercrime.gov.in/"
    assert SANCHAR_SAATHI_URL == "https://sancharsaathi.gov.in/"
