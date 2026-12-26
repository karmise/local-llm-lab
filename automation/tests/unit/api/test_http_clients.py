"""HTTP clients: the transport, the base client and the exact request each AnythingLLM and Ollama operation sends."""

from unittest.mock import Mock
from urllib.parse import quote

import pytest
import requests

from api import http_client
from api.anythingllm import AnythingLLMClient
from api.base_client import BaseClient
from api.http_client import HttpClient
from api.ollama import OllamaClient
from reporting.steps import title

pytestmark = pytest.mark.unit

KEY = {"Authorization": "Bearer test-key"}


@pytest.fixture
def session(monkeypatch):
    """The requests session behind every HttpClient."""
    session = Mock()
    monkeypatch.setattr(http_client.requests, "Session", Mock(return_value=session))
    return session


@title("A request joins the base URL and path and applies the default timeout and no redirects")
def test_transport_request(session):
    response = HttpClient("https://example.test/root/", 5).request("GET", "/api/ping")

    assert response is session.request.return_value
    session.request.assert_called_once_with(
            method="GET", url="https://example.test/root/api/ping", timeout=5, allow_redirects=False)


@pytest.mark.parametrize(("base", "path", "url"), [
        pytest.param("http://localhost", "chat", "http://localhost/chat", id="relative-path"),
        pytest.param("http://localhost//", "//chat", "http://localhost/chat", id="extra-slashes")])
@title("Exactly one slash separates the base URL from the path [{param_id}]")
def test_transport_joins_url(session, base, path, url):
    HttpClient(base, 5).request("POST", path)

    assert session.request.call_args.kwargs["url"] == url


@title("A caller may override the timeout and redirects, and pass request options through")
def test_transport_request_overrides(session):
    HttpClient("http://localhost", 5).request("POST", "chat", timeout=120, allow_redirects=True, json={"message": "hi"})

    session.request.assert_called_once_with(
            method="POST", url="http://localhost/chat", timeout=120, allow_redirects=True, json={"message": "hi"})


@title("The context manager closes the session")
def test_transport_closes_session(session):
    with HttpClient("http://localhost", 5) as http:
        session.close.assert_not_called()

    assert isinstance(http, HttpClient)
    session.close.assert_called_once_with()


@title("A failed generation is raised once, without retry, and the session is still closed")
def test_transport_does_not_retry(session):
    failure = requests.Timeout("Model response timed out")
    session.request.side_effect = failure

    with pytest.raises(requests.Timeout) as caught, HttpClient("http://localhost", 5) as http:
        http.request("POST", "/chat")

    assert caught.value is failure
    session.request.assert_called_once()
    session.close.assert_called_once_with()


class ExampleClient(BaseClient):
    """The smallest client: one operation that sends whatever it is given."""
    def send(self, path, **kwargs):
        return self._request("GET", path, **kwargs)


@pytest.mark.parametrize(("base_path", "path", "url"), [
        pytest.param("", "/api/tags", "http://localhost/api/tags", id="no-base-path"),
        pytest.param("/api/v1", "auth", "http://localhost/api/v1/auth", id="relative-path"),
        pytest.param("/api/v1/", "/auth", "http://localhost/api/v1/auth", id="extra-slashes")])
@title("A client joins its base path and the operation path with one slash [{param_id}]")
def test_base_client_joins_base_path(session, base_path, path, url):
    response = ExampleClient(HttpClient("http://localhost", 5), base_path=base_path).send(path)

    assert response is session.request.return_value
    assert session.request.call_args.kwargs["url"] == url


@title("Default headers are merged with a request's own headers and are not changed by them")
def test_base_client_merges_default_headers(session):
    client = ExampleClient(HttpClient("http://localhost", 5), headers={"Authorization": "Bearer a"})

    client.send("first", headers={"Accept": "text/plain"})
    client.send("second")

    assert [c.kwargs["headers"] for c in session.request.call_args_list] == [{
            "Authorization": "Bearer a",
            "Accept": "text/plain"}, {
            "Authorization": "Bearer a"}]


@title("A client without default headers passes a request's options through unchanged")
def test_base_client_without_headers(session):
    ExampleClient(HttpClient("http://localhost", 5)).send("path", headers={"Accept": "text/plain"}, timeout=9)

    session.request.assert_called_once_with(
            method="GET", url="http://localhost/path", headers={"Accept": "text/plain"}, timeout=9,
            allow_redirects=False)


@title("Clients sharing one transport do not share authentication")
def test_shared_transport_does_not_leak_authentication(session):
    http = HttpClient("http://localhost", 5)

    AnythingLLMClient(http, api_key="test-key").verify_authentication()
    AnythingLLMClient(http).verify_authentication()

    assert [c.kwargs.get("headers") for c in session.request.call_args_list] == [KEY, None]


@title("The health check is an unauthenticated ping")
def test_health(session):
    response = AnythingLLMClient(HttpClient("http://localhost", 5), api_key="test-key").health()

    assert response is session.request.return_value
    session.request.assert_called_once_with(
            method="GET", url="http://localhost/api/ping", timeout=5, allow_redirects=False)


SLUG = "policy/lab"
ENCODED = quote(SLUG, safe="")


@pytest.mark.parametrize(("operation", "method", "path", "options"), [
        pytest.param(lambda api: api.verify_authentication(), "GET", "auth", {}, id="verify-authentication"),
        pytest.param(lambda api: api.workspaces.get_all(), "GET", "workspaces", {}, id="list-workspaces"),
        pytest.param(lambda api: api.workspaces.get(SLUG), "GET", f"workspace/{ENCODED}", {}, id="get-workspace"),
        pytest.param(
        lambda api: api.raw_request("POST", "workspace/new", data="not-json"), "POST", "workspace/new",
        {"data": "not-json"}, id="raw-request"),
        pytest.param(
        lambda api: api.workspaces.update(SLUG, {"chatMode": "chat"}), "POST", f"workspace/{ENCODED}/update",
        {"json": {
        "chatMode": "chat"}}, id="update-workspace"),
        pytest.param(
        lambda api: api.workspaces.create("temporary", {"chatModel": "qwen"}), "POST", "workspace/new",
        {"json": {
        "chatModel": "qwen",
        "name": "temporary"}}, id="create-workspace"),
        pytest.param(
        lambda api: api.workspaces.create("temporary"), "POST", "workspace/new", {"json": {
        "name": "temporary"}}, id="create-workspace-without-configuration"),
        pytest.param(
        lambda api: api.workspaces.delete(SLUG), "DELETE", f"workspace/{ENCODED}", {}, id="delete-workspace"),
        pytest.param(
        lambda api: api.documents.create_folder("folder"), "POST", "document/create-folder",
        {"json": {
        "name": "folder"}}, id="create-folder"),
        pytest.param(
        lambda api: api.documents.delete_folder("folder"), "DELETE", "document/remove-folder", {
        "json": {
        "name": "folder"},
        "timeout": 180}, id="delete-folder"),
        pytest.param(
        lambda api: api.documents.delete_folder("folder", timeout=7), "DELETE", "document/remove-folder", {
        "json": {
        "name": "folder"},
        "timeout": 7}, id="delete-folder-timeout"),
        pytest.param(
        lambda api: api.documents.get_folder("a/b c"), "GET", "documents/folder/a%2Fb%20c", {}, id="get-folder"),
        pytest.param(
        lambda api: api.workspaces.update_embeddings(SLUG, adds=["new"], deletes=["old"], timeout=11), "POST",
        f"workspace/{ENCODED}/update-embeddings", {
        "json": {
        "adds": ["new"],
        "deletes": ["old"]},
        "timeout": 11}, id="replace-document"),
        pytest.param(
        lambda api: api.workspaces.update_embeddings(SLUG, adds=[], deletes=["old"]), "POST",
        f"workspace/{ENCODED}/update-embeddings", {
        "json": {
        "adds": [],
        "deletes": ["old"]},
        "timeout": 180}, id="remove-document"),
        pytest.param(
        lambda api: api.workspaces.add_documents(SLUG, ["folder/policy.json"]), "POST",
        f"workspace/{ENCODED}/update-embeddings", {
        "json": {
        "adds": ["folder/policy.json"],
        "deletes": []},
        "timeout": 180}, id="index-documents"),
        pytest.param(
        lambda api: api.workspaces.add_documents(SLUG, [], timeout=9), "POST", f"workspace/{ENCODED}/update-embeddings",
        {
        "json": {
        "adds": [],
        "deletes": []},
        "timeout": 9}, id="index-documents-timeout"),
        pytest.param(
        lambda api: api.workspaces.search(SLUG, "leave?"), "POST", f"workspace/{ENCODED}/vector-search", {
        "json": {
        "query": "leave?",
        "topN": 4,
        "scoreThreshold": 0.25},
        "timeout": 180}, id="search"),
        pytest.param(
        lambda api: api.workspaces.search(SLUG, "leave?", top_n=2, score_threshold=0.5, timeout=8), "POST",
        f"workspace/{ENCODED}/vector-search", {
        "json": {
        "query": "leave?",
        "topN": 2,
        "scoreThreshold": 0.5},
        "timeout": 8}, id="search-options"),
        pytest.param(
        lambda api: api.workspaces.chat(SLUG, "hello"), "POST", f"workspace/{ENCODED}/chat", {
        "json": {
        "message": "hello",
        "mode": "query"},
        "timeout": 300}, id="chat"),
        pytest.param(
        lambda api: api.workspaces.chat(SLUG, "hello", mode="chat", timeout=30), "POST", f"workspace/{ENCODED}/chat", {
        "json": {
        "message": "hello",
        "mode": "chat"},
        "timeout": 30}, id="chat-options"),
        pytest.param(
        lambda api: api.workspaces.chat(SLUG, "hi", mode="chat", session_id="other"), "POST",
        f"workspace/{ENCODED}/chat", {
        "json": {
        "message": "hi",
        "mode": "chat",
        "sessionId": "other"},
        "timeout": 300}, id="chat-session")])
@title("Each AnythingLLM operation sends its authenticated developer API request [{param_id}]")
def test_anythingllm_operations(session, operation, method, path, options):
    response = operation(AnythingLLMClient(HttpClient("http://localhost", 5), api_key="test-key"))

    assert response is session.request.return_value
    session.request.assert_called_once_with(
            method=method, url=f"http://localhost/api/v1/{path}", headers=KEY, **({
            "timeout": 5} | options), allow_redirects=False)


@pytest.mark.parametrize("slug", ["a/b", "a b", "x?query#fragment", "non-ascii-\N{SNOWMAN}"])
@title("Workspace slugs are encoded as one path segment [{slug}]")
def test_workspace_slugs_are_one_path_segment(session, slug):
    AnythingLLMClient(HttpClient("http://localhost", 5)).workspaces.get(slug)

    assert session.request.call_args.kwargs["url"] == f"http://localhost/api/v1/workspace/{quote(slug, safe='')}"


@title("Creating or updating a workspace does not mutate the given configuration")
def test_workspace_configuration_is_not_mutated(session):
    configuration = {"name": "template", "chatModel": "qwen"}
    api = AnythingLLMClient(HttpClient("http://localhost", 5))

    api.workspaces.create("temporary", configuration)
    api.workspaces.update("temporary", configuration)

    assert configuration == {"name": "template", "chatModel": "qwen"}
    assert session.request.call_args_list[0].kwargs["json"] == {"name": "temporary", "chatModel": "qwen"}


@pytest.fixture
def policy(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("Fictional policy", encoding="utf-8")
    return path


def capture_upload(session, *, error=None):
    """Record the uploaded file object and its content when the request is sent."""
    uploads = []

    def upload(**kwargs):
        name, document, content_type = kwargs["files"]["file"]
        uploads.append({"name": name, "content": document.read(), "type": content_type, "document": document})
        if error:
            raise error
        return session.response

    session.response = requests.Response()
    session.request.side_effect = upload
    return uploads


@title("An upload sends the file as plain text under the folder with the document title, then closes it")
def test_upload_document(session, policy):
    uploads = capture_upload(session)

    response = AnythingLLMClient(HttpClient("http://localhost", 5), api_key="test-key").documents.upload(
            policy, "my folder", filename="unique-policy.txt", title="policy.txt", timeout=42)

    upload, = uploads
    assert response is session.response
    assert (upload["name"], upload["content"],
            upload["type"]) == ("unique-policy.txt", b"Fictional policy", "text/plain")
    assert upload["document"].closed
    kwargs = session.request.call_args.kwargs
    assert (kwargs["method"], kwargs["url"], kwargs["headers"],
            kwargs["timeout"]) == ("POST", "http://localhost/api/v1/document/upload/my%20folder", KEY, 42)
    assert kwargs["data"] == {"metadata": '{"title": "policy.txt"}'}


@title("Without a filename or title the upload uses the file's own name, no metadata and the default timeout")
def test_upload_document_defaults(session, policy):
    uploads = capture_upload(session)

    AnythingLLMClient(HttpClient("http://localhost", 5)).documents.upload(policy, "folder")

    kwargs = session.request.call_args.kwargs
    assert (uploads[0]["name"], kwargs["data"], kwargs["timeout"]) == ("policy.txt", None, 180)


@title("The uploaded file is closed even when the request fails")
def test_upload_closes_document_on_failure(session, policy):
    uploads = capture_upload(session, error=requests.Timeout("Upload timed out"))

    with pytest.raises(requests.Timeout, match="Upload timed out"):
        AnythingLLMClient(HttpClient("http://localhost", 5)).documents.upload(policy, "folder")

    assert uploads[0]["document"].closed


@title("Listing Ollama models requests the tags endpoint")
def test_ollama_list_models(session):
    response = OllamaClient(HttpClient("http://localhost:11434", 5)).list_models()

    assert response is session.request.return_value
    session.request.assert_called_once_with(
            method="GET", url="http://localhost:11434/api/tags", timeout=5, allow_redirects=False)


@pytest.mark.parametrize(("timeout", "expected"),
        [pytest.param({}, 300, id="default"),
        pytest.param({"timeout": 30}, 30, id="given")])
@title("A structured chat asks once, without streaming or thinking, for output matching the schema [{param_id}]")
def test_ollama_structured_chat(session, timeout, expected):
    OllamaClient(HttpClient("http://localhost:11434", 5)).structured_chat(
            model="judge", prompt="Judge this", schema={"type": "object"}, options={"temperature": 0}, **timeout)

    session.request.assert_called_once_with(
            method="POST", url="http://localhost:11434/api/chat", timeout=expected, allow_redirects=False, json={
            "model": "judge",
            "stream": False,
            "think": False,
            "keep_alive": "1m",
            "messages": [{
            "role": "user",
            "content": "Judge this"}],
            "format": {
            "type": "object"},
            "options": {
            "temperature": 0}})


@title("A plain chat asks once, without streaming, structure or a thinking flag, for a free-form reply")
def test_ollama_chat(session):
    OllamaClient(HttpClient("http://localhost:11434",
            5)).chat(model="checker", prompt="Document: D\nClaim: C", options={"temperature": 0}, timeout=30)

    session.request.assert_called_once_with(
            method="POST", url="http://localhost:11434/api/chat", timeout=30, allow_redirects=False, json={
            "model": "checker",
            "stream": False,
            "keep_alive": "1m",
            "messages": [{
            "role": "user",
            "content": "Document: D\nClaim: C"}],
            "options": {
            "temperature": 0}})


def test_blank_session_never_falls_back_to_default_chat(session):
    api = AnythingLLMClient(HttpClient("http://localhost", 5), api_key="test-key")
    with pytest.raises(ValueError, match="session ID"):
        api.workspaces.chat(SLUG, "hi", mode="chat", session_id=" ")
    session.request.assert_not_called()


def test_chat_attaches_utf8_documents_in_requested_order(session):
    api = AnythingLLMClient(HttpClient("http://localhost", 5), api_key="test-key")
    api.workspaces.chat(SLUG, "hi", mode="chat", session_id="fresh", documents=[("b.txt", "Б"), ("a.txt", "A")])
    payload = session.request.call_args.kwargs["json"]
    assert payload == {
            "message": "hi",
            "mode": "chat",
            "sessionId": "fresh",
            "attachments": [{
            "name": "b.txt",
            "mime": "application/anythingllm-document",
            "contentString": "data:text/plain;base64,0JE="}, {
            "name": "a.txt",
            "mime": "application/anythingllm-document",
            "contentString": "data:text/plain;base64,QQ=="}]}
