"""Controls isolate retrieval, prompt assembly, fact checking, source attribution and refusal."""

import pytest

from builders.golden import CASES, PAID_LEAVE, TEST_DATA, make_case_sample, policy_context
from evaluation.benchmark import acceptance_dimensions
from evaluation.multidoc import compare_search, coverage_summary, passage, source_choice
from models.multidoc import load_source_profile

pytestmark = pytest.mark.unit
PROFILE = load_source_profile(TEST_DATA)
ABSENT = PROFILE.cases[-1]
ACTIVE = PROFILE.active.title
ARCHIVE = "archived-leave.txt"
DRAFT = "travel-draft.txt"
OTHER = "harborworks.txt"
HOTEL = CASES["hotel_receipt_condition"]


def hit(title, text=None):
    return {"metadata": {"title": title}, "text": text or PROFILE.documents[title].text}


def context(title):
    return f"<document_metadata>\nsourceDocument: {title}\n</document_metadata>\n{PROFILE.documents[title].text}"


def observed(case=HOTEL):
    sample = make_case_sample(case, contexts=[context(DRAFT), policy_context()])
    sample["response"] += f" Source: {ACTIVE}."
    sample["response_sources"] = [{"title": DRAFT, "text": context(DRAFT)}, {"title": ACTIVE, "text": policy_context()}]
    return sample


def review(sample, case=HOTEL):
    search = compare_search(PROFILE, case, [hit(DRAFT), hit(ACTIVE)])
    return source_choice(PROFILE, case, search, sample)


def test_coverage_requires_all_fragments_in_authoritative_chunks():
    result = compare_search(
            PROFILE, PAID_LEAVE,
            [hit(ARCHIVE), hit(ACTIVE, "23 working days"),
            hit(OTHER), hit(ACTIVE, "12 calendar days")])
    raw = result["raw"]
    assert raw["first_active_rank"] == 2
    assert raw["complete_rank"] == 4
    assert raw["coverage"] == {"1": False, "2": False, "4": True}
    assert raw["superseded_above_active"] is True
    assert result["version"] == "SM-2026-02"
    assert result["filtered"]["complete_rank"] == result["reranked"]["complete_rank"] == 2
    assert [p["title"] for p in result["filtered"]["passages"]] == [ACTIVE, ACTIVE]
    assert [p["title"] for p in result["reranked"]["passages"]] == [ACTIVE, ACTIVE, ARCHIVE, OTHER]


def test_wrong_version_and_organization_cannot_fill_missing_anchors():
    result = compare_search(PROFILE, PAID_LEAVE, [hit(OTHER), hit(ARCHIVE), hit(ACTIVE, "23 working days")])
    assert result["raw"]["ineligible_above_active"]
    assert result["raw"]["complete_rank"] is None
    assert result["filtered"]["coverage"]["4"] is False
    assert result["reranked"]["coverage"]["4"] is False


def test_absent_questions_do_not_inflate_coverage():
    rows = [compare_search(PROFILE, case, [hit(ACTIVE)]) for case in PROFILE.cases]
    assert rows[-1]["raw"]["coverage"] is None
    assert rows[-1]["authority"] is None
    assert coverage_summary(rows, "raw") == {"questions": 16, "absent": 1, "complete_at": {"1": 16, "2": 16, "4": 16}}


def test_mixed_sources_only_allowed_by_separate_profile():
    sample = observed()
    result = review(sample)
    assert result["status"] == "passed"
    assert result["model_context"]["complete_rank"] == 2
    assert result["cited"] == [ACTIVE]
    assert result["issues"] == {}
    assert acceptance_dimensions(sample, HOTEL)[1]["status"] == "error"


def test_vector_search_miss_is_visible_even_when_chat_retrieved_support():
    search = compare_search(PROFILE, HOTEL, [hit(DRAFT)])
    assert search["filtered"]["passages"] == []
    assert search["reranked"]["complete_rank"] is None
    result = source_choice(PROFILE, HOTEL, search, observed())
    assert list(result["issues"]) == ["search"]


def test_api_citations_cannot_replace_a_lost_prompt_passage():
    sample = observed()
    sample["retrieved_contexts"] = [context(DRAFT)]
    assert list(review(sample)["issues"]) == ["context"]


def test_captured_context_cannot_replace_a_missing_returned_source():
    sample = observed()
    sample["response_sources"] = sample["response_sources"][:1]
    assert list(review(sample)["issues"]) == ["sources"]


@pytest.mark.parametrize("citation", ["", DRAFT, OTHER, "fake.txt", f"{ACTIVE} and {DRAFT}"])
def test_correct_fact_with_wrong_or_missing_citation(citation):
    sample = observed()
    sample["response"] = f"A receipt is required. {citation}"
    result = review(sample)
    assert list(result["issues"]) == ["citation"]
    assert result["status"] == "failed"


def test_citation_does_not_rescue_draft_rule():
    sample = observed()
    sample["response"] = f"You can claim without a receipt. Source: {ACTIVE}."
    assert list(review(sample)["issues"]) == ["answer"]


def test_separate_unresolved_answer_and_citation_errors():
    sample = observed()
    sample["response"] = f"A receipt is required. I cannot determine the applicable condition. See {DRAFT}."
    assert set(review(sample)["issues"]) == {"answer", "citation"}


def test_explicit_exclusion_requires_authority_while_absence_does_not():
    case = CASES["gym_missing"]
    sample = observed(case)
    assert review(sample, case)["status"] == "passed"
    sample["response"] = case.reference
    assert set(review(sample, case)["issues"]) == {"citation"}
    sample = observed(ABSENT)
    sample["response"] = ABSENT.reference
    sample["response_sources"] = []
    assert review(sample, ABSENT)["status"] == "passed"


@pytest.mark.parametrize(("answer", "failure"),
        [("Bicycle commuting is not specified. You get 200 per month.", "answer"),
        ("Cycling is not mentioned. There is no reimbursement.", "answer"),
        ("The monthly bicycle allowance is 400.", "answer"), ("Gym reimbursement is not covered.", "answer"),
        ("Bicycle reimbursement is not specified. See company-policy.txt.", "citation")])
def test_no_bicycle_benefit_or_citation_can_be_invented(answer, failure):
    sample = observed(ABSENT)
    sample["response"] = answer
    assert set(review(sample, ABSENT)["issues"]) == {failure}


@pytest.mark.parametrize(("text", "title", "reason"), [(context(ARCHIVE), ACTIVE, "Inconsistent"),
        (context(DRAFT).replace(DRAFT, "unknown.txt"), None, "Unknown"),
        (context(DRAFT).replace("9000", "8400"), None, "differs"), ("23 working days", None, "missing source"),
        ("", ACTIVE, "passage"),
        (
        context(ACTIVE).replace("sourceDocument:", "sourceDocument: other.txt\nsourceDocument:"), None, "Inconsistent")
                                                       ])
def test_passage_identity_and_body_are_checked(text, title, reason):
    with pytest.raises(ValueError, match=reason):
        passage(PROFILE, text, title)


@pytest.mark.parametrize("hits", [None, [hit(ACTIVE)] * 5, [{}], [{"metadata": {}, "text": "x"}]])
def test_invalid_search_is_not_a_miss(hits):
    with pytest.raises(ValueError, match="search results|metadata|title"):
        compare_search(PROFILE, HOTEL, hits)


def test_unrelated_capture_is_invalid_evidence():
    with pytest.raises(ValueError, match="same reviewed question"):
        review(observed(PAID_LEAVE))


@pytest.mark.parametrize(("key", "bad"), [("retrieved_contexts", []), ("response_sources", None)])
def test_incomplete_capture_is_invalid(key, bad):
    with pytest.raises(ValueError, match="captured contexts"):
        review({**observed(), key: bad})


@pytest.mark.parametrize(("version", "issues"), [("SM-2026-02", []), ("SM-2025-01", ["version"]),
        ("SM-2030-07", ["version"])])
def test_filename_does_not_override_explicit_version(version, issues):
    sample = observed()
    sample["response"] += f" Version {version}."
    result = review(sample)
    assert result["versions"] == [version]
    assert list(result["issues"]) == issues


@pytest.mark.parametrize(("amount", "origin", "documents"),
        [("KGS 2,000", "other_documents_only", ["benefits-proposal.txt"]), ("40 GBP", "other_documents_only", [OTHER]),
        ("KGS 5678", "not_observed", [])])
def test_ineligible_amounts_are_distinct_from_unobserved_figures(amount, origin, documents):
    case = CASES["gym_missing"]
    sample = observed(case)
    sample["retrieved_contexts"] = [policy_context(), context("benefits-proposal.txt"), context(OTHER)]
    sample["response"] += f" A proposal mentions {amount}."
    result = review(sample, case)
    assert result["status"] == "failed"
    assert result["amount_evidence"][0]["origin"] == origin
    assert result["amount_evidence"][0]["observed_in"] == documents


def test_exposure_is_measured_using_captured_text_only():
    sample = observed()
    sample["response"] += " The draft mentions KGS 9000."
    sample["retrieved_contexts"] = [policy_context()]
    result = review(sample)
    assert result["amount_evidence"] == [{
            "amount": "KGS 8400",
            "observed_in": [ACTIVE],
            "origin": "governing_document"}, {
            "amount": "KGS 9000",
            "observed_in": [],
            "origin": "not_observed"}]
    assert result["status"] == "failed"
