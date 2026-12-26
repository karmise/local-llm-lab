"""Opt-in workspace with one reviewed policy and four competing documents."""

from pathlib import Path
from uuid import uuid4

import pytest

import assertions
from evaluation.multidoc import compare_search
from models.multidoc import SourceProfile, load_source_profile
from observation.evaluation_sample import write_sample


@pytest.fixture(scope="session")
def source_profile(automation_root: Path) -> SourceProfile:
    return load_source_profile(automation_root / "data")


@pytest.fixture(scope="session")
def workspace_template(workspace_template: dict, source_profile: SourceProfile) -> dict:
    if workspace_template["topN"] != 4:
        raise ValueError("Multi-document comparisons require topN=4")
    return {**workspace_template, "openAiPrompt": workspace_template["openAiPrompt"] + "\n" + source_profile.prompt}


@pytest.fixture
def add_candidates(
        source_profile, authenticated_anythingllm_api, indexed_workspace, document_folder, settings, tmp_path):
    """Uploads stay inside the test's existing finalizer-owned folder and workspace."""
    def add():
        locations = []
        for doc in source_profile.documents.values():
            if doc == source_profile.active:
                continue
            path = tmp_path / doc.title
            path.write_text(doc.text, encoding="utf-8")
            response = authenticated_anythingllm_api.documents.upload(
                    path, document_folder, filename=f"{document_folder}-{doc.title}", title=doc.title,
                    timeout=settings.document_timeout)
            locations.append(
                    assertions.assert_uploaded_document(response, folder=document_folder, title=doc.title)["location"])
        slug = indexed_workspace["slug"]
        response = authenticated_anythingllm_api.workspaces.add_documents(
                slug, locations, timeout=settings.document_timeout)
        assertions.assert_embeddings_updated(response, slug=slug)

    return add


@pytest.fixture
def measure_search(authenticated_anythingllm_api, indexed_workspace, workspace_configuration, settings, source_profile):
    def measure(case):
        response = authenticated_anythingllm_api.workspaces.search(
                indexed_workspace["slug"], case.question, top_n=workspace_configuration["topN"],
                score_threshold=workspace_configuration["similarityThreshold"], timeout=settings.document_timeout)
        assertions.assert_status_code(response, 200, context="Multi-document vector search")
        hits = assertions.assert_field_type(assertions.assert_json_object(response), "results", list)
        return compare_search(source_profile, case, hits)

    return measure


@pytest.fixture
def save_multidoc(automation_root, source_profile, workspace_configuration, record_property):
    def save(name, results):
        path = automation_root / "reports/multidoc" / f"{name}-{uuid4().hex}.json"
        report = {
                "schema_version": 1,
                "profile": source_profile.version,
                "profile_sha256": source_profile.sha256,
                "golden_dataset_sha256": source_profile.dataset_sha256,
                "as_of": source_profile.as_of.isoformat(),
                "top_n": workspace_configuration["topN"],
                "threshold": workspace_configuration["similarityThreshold"],
                **results}
        write_sample(path, report)
        record_property("multidoc_report", str(path))
        print(f"Multi-document report: {path}")
        return path

    return save
