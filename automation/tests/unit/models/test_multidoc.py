"""Reject ambiguous authority and changed corpora before live resource setup."""

import json
import shutil
from datetime import date

import pytest

from builders.golden import GOLDEN_DATASET, TEST_DATA
from models.multidoc import load_source_profile

pytestmark = pytest.mark.unit


@pytest.fixture
def catalog(tmp_path):
    for name in ("company-policy.txt", "golden-policy.json", "multidoc.json"):
        shutil.copy(TEST_DATA / name, tmp_path / name)
    path = tmp_path / "multidoc.json"
    return path, json.loads(path.read_text())


def test_profile_resolves_authority_and_retains_reviewed_questions():
    profile = load_source_profile(TEST_DATA)
    assert profile.cases[:-1] == GOLDEN_DATASET.cases
    assert profile.cases[-1].category == "absent"
    assert profile.active.title == "company-policy.txt"
    assert profile.active.version == "SM-2026-02"
    assert profile.active.applies("Northern Lighthouse", date(2026, 2, 1))
    assert not profile.active.applies("Northern Lighthouse", date(2026, 1, 31))
    assert not profile.active.applies("HarborWorks", profile.as_of)
    assert profile.as_of.isoformat() in profile.prompt
    assert {d.status for d in profile.documents.values()} == {"approved", "draft", "superseded", "proposal"}


@pytest.mark.parametrize(("change", "message"), [({
        "version": "SM-2026-02"}, "Duplicate"), ({
        "title": "travel-draft.txt"}, "Duplicate"), ({
        "title": "../archive.txt"}, "filename"), ({
        "status": "obsolete"}, "Unknown document status"), ({
        "status": "approved"}, "one governing policy"), ({
        "effective": None}, "effective date"), ({
        "text": "The bike allowance is GBP 5."}, "outside all documents")])
def test_reject_bad_document(catalog, change, message):
    path, data = catalog
    data["documents"][1].update(change)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        load_source_profile(path.parent)


@pytest.mark.parametrize(("change", "message"), [({
        "as_of": "2025-12-31"}, "governing policy"), ({
        "active_version": "SM-2025-01"}, "reviewed version"), ({
        "company": "HarborWorks"}, "governing policy"), ({
        "documents": []}, "five documents"), ({
        "golden_dataset_sha256": "f" * 64}, "checksum mismatch")])
def test_reject_inconsistent_profile(catalog, change, message):
    path, data = catalog
    data.update(change)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        load_source_profile(path.parent)


def test_cannot_substitute_policy_under_existing_title(catalog):
    path, data = catalog
    data["documents"][0]["text"] = "A competing policy."
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="identity"):
        load_source_profile(path.parent)
