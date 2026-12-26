"""A pair of disposable indexes. Only uploaded locations owned by this test can be removed."""

import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pytest
from requests import Timeout

import assertions
from api.anythingllm import AnythingLLMClient
from config import Settings
from evaluation.index_lifecycle import answer_evidence, index_evidence, index_failures
from fixtures.resources import create_folder, create_workspace
from models.index_lifecycle import IndexProfile, Limit, load_index_profile
from observation.evaluation_sample import write_sample


@dataclass
class IndexWorkspace:
    slug: str
    configuration: dict
    capture_id: str
    api: AnythingLLMClient
    settings: Settings
    profile: IndexProfile
    capture_dir: Path
    tmp_path: Path
    policy: Limit | None = None
    location: str | None = None

    def replace(self, policy: Limit | None) -> None:
        location = None
        if policy:
            path = self.tmp_path / policy.title
            path.write_text(policy.text, encoding="utf-8")
            upload = self.api.documents.upload(
                    path, self.slug, filename=f"{self.slug}-{policy.title}", title=policy.title,
                    timeout=self.settings.document_timeout)
            location = assertions.assert_uploaded_document(upload, folder=self.slug, title=policy.title)["location"]
        response = self.api.workspaces.update_embeddings(
                self.slug, adds=[location] if location else [], deletes=[self.location] if self.location else [],
                timeout=self.settings.document_timeout)
        assertions.assert_embeddings_updated(response, slug=self.slug)
        self.policy, self.location = policy, location

    def observe(self) -> dict:
        response = self.api.workspaces.get(self.slug)
        assertions.assert_workspace_matches(response, slug=self.slug, configuration=self.configuration)
        docs = assertions.assert_json_object(response)["workspace"][0].get("documents")
        search = self.api.workspaces.search(
                self.slug, self.profile.question, top_n=4, score_threshold=0, timeout=self.settings.document_timeout)
        assertions.assert_status_code(search, 200, context="Index lifecycle search")
        hits = assertions.assert_json_object(search).get("results")
        row = index_evidence(self.policy, self.location, docs, hits)
        if self.capture_id:
            row["query"] = self._ask("query")
            if self.policy is None:
                row["chat"] = self._ask("chat")
        return row

    def _ask(self, mode: str) -> dict:
        pattern = f"{self.capture_id}-*.json"
        before = set(self.capture_dir.glob(pattern))
        try:
            response = self.api.workspaces.chat(
                    self.slug, self.profile.question, mode=mode, session_id=uuid4().hex,
                    timeout=self.settings.llm_timeout)
            payload, answer = assertions.assert_completed_answer(response)
        except Timeout:
            return {"issues": {"timeout": "Chat timed out"}}
        except AssertionError:
            return {"issues": {"response": "Expected a complete nonempty final answer"}}
        paths = set(self.capture_dir.glob(pattern)) - before
        captures = [json.loads(path.read_bytes()) for path in paths]
        return answer_evidence(
                self.profile, self.policy, mode=mode, refusal=self.configuration["queryRefusalResponse"],
                model=self.configuration["chatModel"], capture_id=self.capture_id, captures=captures,
                sources=payload.get("sources"), answer=answer)


@pytest.fixture
def index_profile(automation_root):
    return load_index_profile(automation_root / "data/index-lifecycle.json")


@pytest.fixture
def index_pair(
        request, authenticated_anythingllm_api, settings, index_profile, workspace_configuration, automation_root,
        tmp_path):
    api = authenticated_anythingllm_api
    full = request.config.getoption("run_index") == "full"

    def create():
        capture_id = uuid4().hex if full else ""
        prompt = index_profile.prompt
        if full:
            prompt += f"\n[LLM_TESTKIT_CAPTURE:{capture_id}]"
        configuration = {**workspace_configuration, "openAiPrompt": prompt}
        slug = create_workspace(request, api, configuration)["slug"]
        create_folder(request, api, slug, settings)
        return IndexWorkspace(
                slug, configuration, capture_id, api, settings, index_profile,
                automation_root.parent / ".runtime/ollama-capture", tmp_path)

    return create(), create()


@pytest.fixture
def save_index_report(request, automation_root, index_profile, generation_model, rag_iteration, record_property):
    mode = request.config.getoption("run_index")
    digest = request.getfixturevalue("generation_model_digest") if mode == "full" else None

    def save(rows):
        failures = index_failures(index_profile, mode, rows)
        path = automation_root / "reports/index-lifecycle" / f"{mode}-{uuid4().hex}.json"
        write_sample(
                path, {
                "schema_version": 1,
                "profile": index_profile.version,
                "profile_sha256": index_profile.sha256,
                "mode": mode,
                "model": generation_model if digest else None,
                "model_digest": digest,
                "iteration": rag_iteration,
                "question": index_profile.question,
                "stages": rows,
                "failures": failures})
        record_property("index_lifecycle_report", str(path))
        print(f"Index lifecycle report: {path}")
        return path, failures

    return save
