# Framework onboarding: understand the project in one hour

[Russian version](framework-onboarding.ru.md)

This guide is for an engineer joining the project who knows basic Python but has
not worked with this framework. After reading it and following the code, you
should be able to select a test layer, explain what a passing result means,
locate setup and cleanup, investigate a failure and add a small scenario.

The framework tests a local AnythingLLM application connected to Ollama. It also
tests its own transport, fixtures, reporting and browser abstractions. This is a
small, deliberately layered framework: each layer has a specific responsibility,
and expensive model calls are kept separate from fast framework checks.

## Your first hour

The timetable assumes Python and the relevant dependencies are already installed.
Downloading packages, browser binaries or models is additional setup time. You
can understand the framework without starting the application or a model.

| Minutes | Activity | What you should understand |
| --- | --- | --- |
| 0–10 | Read the glossary and test-layer table below. | What the application does and which checks answer which questions. |
| 10–20 | Read the architecture section and follow its file links. | Where requests, UI actions, setup and checks belong. |
| 20–35 | Follow the paid-leave walkthrough with the linked code open. | How pytest resolves fixtures and how one scenario reaches the application. |
| 35–45 | Run the offline unit suite and read the reporting/failure sections. | How to obtain a useful result without model generation. |
| 45–55 | Read the RAG strategy and extension guide. | Why wording, citations, captured context and judge scores are different signals. |
| 55–60 | Answer the self-check questions at the end. | Whether you can navigate and extend the project independently. |

Start with this guide, then use [automation/README.md](../automation/README.md)
as the command reference. [evaluation-guide.md](evaluation-guide.md) covers the opt-in
evaluation suites, and [decisions.md](decisions.md) explains why the framework works this way.

## 1. Understand the application before the tests

A user uploads a policy document, asks a question and receives an answer with
supporting sources. The test document describes fictional company rules, such as
23 working days of annual leave and a request deadline of 12 calendar days before
leave starts. It also explicitly excludes gym reimbursement information.

| Term | Meaning here |
| --- | --- |
| LLM | The language model that generates an answer. |
| Ollama | The local service serving generation and embedding models. The test code sends requests to it; the model does not run inside pytest. |
| AnythingLLM | The application handling documents, retrieval, workspaces and chat. |
| Workspace | An isolated application area with its own settings, indexed documents and conversations. It is unrelated to an IDE project directory. |
| Slug | The workspace identifier used in URLs, for example `automation-<unique-id>`. |
| Embedding | A numerical representation of document/query meaning used for similarity search. The embedding model retrieves relevant material; it does not write the final answer. |
| Indexing | Preparing uploaded document chunks and their embeddings for retrieval. Uploading alone does not prove that the workspace can retrieve them. |
| RAG | Retrieval-augmented generation: the application retrieves relevant document context and includes it in the model request. |
| Citation/source | A document reference shown with an answer. Useful evidence, but not necessarily the entire context sent to the model. |
| Fixture | A pytest-managed dependency that prepares data/resources and can register cleanup. Tests request fixtures by parameter name. |
| Assertion | A condition that must hold for a check to pass. Application checks live in the `assertions` package. |
| Judge | A model asked to assess an answer. It can make mistakes and must itself be checked. |
| Capture | Recording the request AnythingLLM actually sends to the model, so metrics use the real context. |
| Golden dataset | Versioned questions with reference answers and acceptance rules, written from the policy, not from model output. |
| Quality gate | Minimum metric scores that a run must reach; here they are experimental, not calibrated. |

The default generation model is `qwen3.5:4b`; ordinary RAG tests also use
`qwen2.5:7b` when no model flag is supplied. The second model provides a comparison
case, not a claim that either model is universally better. The application setup
uses BGE-M3 for embeddings. Read the [workspace template](../config/workspace.json)
and [root setup guide](../README.md#components) for the configured environment.

## 2. Choose the smallest layer that can answer your question

A successful HTTP response, a visible chat bubble and a grounded answer are
three different observations. We therefore separate checks instead of treating
one end-to-end result as proof of everything.

| Layer | Question it answers | External dependencies | Main location |
| --- | --- | --- | --- |
| Unit | Does our framework handle valid, invalid and failure cases correctly? | HTTP is mocked; the capture-hook check needs Node.js. Some judge-adapter checks need evaluation libraries. | `tests/unit/` |
| Offline browser | Do our Page Object and waiting rules behave correctly in a real browser? | Chromium and deterministic local HTML; no app or model. | `tests/browser/` |
| Smoke/API | Is the app reachable, is authentication correct, and can documents/workspaces be managed and searched? | AnythingLLM, developer API key where needed; indexing needs the embedding provider. | `tests/environment/test_health.py`, `tests/api/` |
| RAG integration | Does a real generated answer contain required policy facts and supporting sources, or acknowledge missing information? | Application, API key, embeddings and a generation model. | `tests/rag/test_rag.py` |
| Golden acceptance | Does each versioned policy case satisfy its required, forbidden and source criteria? | RAG environment; explicit `--run-golden`. | `tests/rag/test_golden_rag.py` |
| Application UI | Can the user send a question, view an answer/source and reload its history? | The RAG environment plus Chromium. | `tests/ui/` |
| Saved quality | Do deterministic checks and existing judge evidence describe the same captured answer? | Saved files and reporting dependencies; no new model calls. | `tests/quality/test_quality.py` |
| Live quality | Can we generate, capture, judge and report one answer with verified cleanup? | Capture overlay, app/models, evaluation and reporting dependencies. | `tests/quality/test_live_quality.py` |
| Regression | Does a changed prompt, an attack or a different employee descriptor change the outcome under the same criteria? | RAG environment; explicit `--run-*` flags. | `tests/regression/` |
| Benchmark | Do selected golden cases pass every check and metric after the judge passes its controls? | Capture overlay, app/models and the judge; run by a CLI or the CI workflow. | `evaluation/benchmark_runner.py`, `tests/quality/` |
| Performance | How long do bounded health or RAG batches take? | App/models; explicit `--run-performance`. | `tests/performance/` |

This separation helps locate failures and controls runtime. A URL-encoding bug
should be reproduced with a mocked HTTP session. A stale-answer locator should
be reproduced with local HTML. Neither investigation needs a generated answer.
A browser test is appropriate when the behavior depends on rendering or user
interaction; an API test is simpler when only application state matters.

GitHub Actions has two pipelines:

- **On every push** ([framework-checks.yml](../.github/workflows/framework-checks.yml)):
  Ruff, formatting, offline unit tests with a coverage floor, and offline Chromium
  Page Object checks. No application or model is started.
- **On demand for a pull request** ([rag-live-quality.yml](../.github/workflows/rag-live-quality.yml),
  "Fresh RAG quality"): it starts disposable AnythingLLM and Ollama services,
  checks the API contract before any model call, runs the benchmark, and then
  revalidates the evidence in a separate job. Only then does it publish the
  required status `RAG benchmark quality`. See the
  [evaluation guide](evaluation-guide.md#fresh-ai-evidence-in-ci).

Application UI, golden, regression and performance suites run locally.

## 3. Know where each responsibility belongs

Each layer is a top-level folder in `automation/`: `api/`, `pages/`, `fixtures/`,
`models/`, `data/`, `helpers/`, `assertions/`, `evaluation/`, `reporting/` and
others. `tests/` holds only tests; they use these layers and do not implement
transport, setup helpers or resource ownership themselves.

```mermaid
flowchart TB
    T[Test scenario] --> F[Fixtures<br/>setup and cleanup]
    T --> C[assertions]
    T --> API
    F --> API[Resource APIs<br/>workspaces, documents]
    API --> BC[BaseClient<br/>base path, API key, path encoding]
    BC --> H[HttpClient<br/>session, timeout, no retries]
    H --> S[AnythingLLM]
    T --> P[WorkspacePage]
    P --> BP[BasePage<br/>URL, navigation, timeouts]
    BP --> B[Chromium]
    B --> S
```

Each layer only uses the one below it. The **base layers** hold what every client
or page shares: `BaseClient` joins a base path, adds the API key and encodes path
segments, so `WorkspacesApi`, `DocumentsApi` and `OllamaClient` only name
operations and build payloads. `BasePage` owns the application URL, navigation
and the answer timeout, so `WorkspacePage` only holds locators and user actions.
Neither layer checks results: that is the job of `assertions`, which tests and
fixtures call on what clients and pages return. Reporting records selected
operations across these layers; it does not decide whether an answer is correct.

| File/module | Responsibility | Why this boundary exists |
| --- | --- | --- |
| [config.py](../automation/config.py) | Immutable settings, environment variables and URL/timeout validation. | A configuration error should be identified before it becomes a confusing network failure. |
| [api/http_client.py](../automation/api/http_client.py) | Requests session, base URL, timeout, response and session closure. | Clients share one transport policy. There are no implicit retries; redirects are disabled by default so a redirect remains observable. |
| [api/base_client.py](../automation/api/base_client.py) | Base path, default headers such as the API key, and one-segment path encoding. | Every client gets the same request rules without repeating them. |
| [api/anythingllm/](../automation/api/anythingllm/) | `AnythingLLMClient` with health and authentication, plus `workspaces` and `documents` operations. | Tests speak in operations such as `api.workspaces.create(...)`, grouped by resource, not repeated request construction. Clients return raw responses and do not impose acceptance criteria. |
| [api/ollama.py](../automation/api/ollama.py) | Installed models and the judge's structured chat. | Evaluation code does not build Ollama requests itself. |
| [pages/base_page.py](../automation/pages/base_page.py), [pages/workspace_page.py](../automation/pages/workspace_page.py) | Navigation and timeouts in `BasePage`; UI locators, sending and source-opening actions in `WorkspacePage`. | An upstream label or DOM change can be fixed in one place without rewriting scenarios. |
| [assertions/](../automation/assertions/) | Reusable field, API, answer, quality and UI acceptance checks, one module per area. | API and UI scenarios reuse the same policy rules and diagnostic messages. |
| [fixtures/environment.py](../automation/fixtures/environment.py) | Paths, settings, API clients and shared scenario profiles. | Tests do not need to find local credentials or duplicate file-loading logic. |
| [fixtures/resources.py](../automation/fixtures/resources.py) | Workspace/folder creation, upload, indexing and cleanup. | Resource ownership must remain reliable when a scenario or setup check fails. |
| [fixtures/rag.py](../automation/fixtures/rag.py) | Model selection, metadata, generation and optional capture. | Comparisons need a record of the model/configuration that produced each answer. |
| `builders/` | Public per-domain builders and deterministic doubles shared by several test modules. | A test module reuses reviewed data without importing another module's private helpers. |
| [plugins/options.py](../automation/plugins/options.py) | CLI flags, model/repetition matrix and opt-in validation. | Selection rules belong in one place and apply after `-k`/`-m` filtering. |
| `evaluation/` | RAGAS adapter, faithful-claim measurement and judge controls. | Evaluation mechanics can be investigated separately from app scenarios. |
| `reporting/` | Allure integration, combined quality evidence and stability summaries. | A reporter presents evidence; it must not silently retry or relax checks. |
| [tests/conftest.py](../automation/tests/conftest.py) | Plugin registration and assertion rewriting. | This entry point stays small rather than accumulating all setup logic. |

Integration tests use the `assertions` package for acceptance checks. Unit tests
use plain pytest `assert` and `pytest.raises(..., match=...)`, so a broken
application assertion cannot also verify its own output. Every rejection test
names the rule it enforces and has a paired acceptance test; mutation testing
showed which tests actually detect a broken rule
([decisions](decisions.md#unit-tests-are-plain-pytest-verified-by-mutation-testing)).
Unit tests block accidental Requests calls. They use mocked responses, scoped
patches and, for lifecycle/collection behavior, real child pytest runs.

These are project choices, not a universal requirement that every Python test
must hide its assertions or that every application needs this many layers.

Live and browser fixtures live under `fixtures`, and suite
`conftest.py` files select their scope. A unit fixture, table or child-test source
used by one test module is defined in that module; shared unit data comes from
`builders`. Test functions follow arrange-act-assert without
conditional branches; different expectations use separate tests or explicit
expected values in a `pytest.param(..., id=...)` table. See
[decisions](decisions.md#unit-tests-are-plain-pytest-verified-by-mutation-testing) for the reasoning and the mutation results.

## 4. Walk through one paid-leave scenario

Open [the UI tests](../automation/tests/ui/test_workspace_chat.py). The first
scenario performs the following operations:

```python
workspace_page.send_question(paid_leave_profile["question"])
assertions.assert_ui_question_visible(workspace_page, paid_leave_profile["question"])
assertions.assert_ui_policy_answer(
    workspace_page, fact_patterns=paid_leave_profile["fact_patterns"]
)
workspace_page.open_sources()
assertions.assert_ui_document_source(
    workspace_page, title=uploaded_policy_document["title"]
)
```

There is no HTTP setup, cleanup loop, sleep or Allure step context in this body.
The `@title` decorator provides the readable Allure name. To understand the
scenario completely, follow the fixtures it requests.

### Before the body: fixture dependencies

`workspace_page` depends on `rag_environment`, the browser `page`, settings and
`indexed_workspace`. Pytest resolves those dependencies before entering the test.
The important resource chain is:

```text
settings + workspace configuration
  -> temporary_workspace
  -> document_folder
  -> uploaded_policy_document
  -> indexed_workspace
  -> rag_environment
  -> workspace_page
  -> test body
```

This is a simplified dependency chain: pytest also resolves the model catalog,
metadata and browser context. A fixture requested through two paths is reused
within the same test, so requesting `uploaded_policy_document` in the test does
not upload a second document.

1. Environment fixtures load the workspace template, policy document and profile.
   Credentials come from the environment or a local key file, not test source.
2. The resource fixtures create a uniquely named `automation-...` workspace and
   folder, upload the fictional policy and add it to the workspace index. The
   uploaded file name is unique too, but the document keeps the title
   `company-policy.txt`, so the model sees the same source name in every run.
3. RAG fixtures verify the selected installed model and workspace configuration,
   then record model digest, policy hash, configuration and repetition metadata.
4. The UI fixture creates the Page Object and opens that temporary workspace.
   The browser `page` comes from pytest-playwright with its isolated context.

We use API setup even for UI tests because this scenario is about chat behavior,
not manually clicking through document preparation. A future upload-UI scenario
would perform that particular user action through the browser.

### During the body: actions and acceptance criteria

`send_question` records the number of persisted assistant replies before sending.
The Page Object then targets the reply at that index. It must not accept the
previous reply while a new answer is still being generated.

`assert_ui_completed_answer` waits for the final-answer container, visible Send
control and nonempty final text. Send may be disabled when the composer is empty;
that state does not mean generation is incomplete. The Thoughts panel is separate
from the final-answer block. Sources are checked separately because an answer can
be complete without having a citation.

The policy check looks for both required facts from the shared profile. The
source check verifies the uploaded document's title in the source list. Other UI
scenarios open its supporting passages, test missing information and verify exact
history after reload. The selected checks attach answer text and screenshots.

### After the body: fixture finalizers

A resource fixture registers cleanup as soon as a usable creation identifier is
available, before later contract checks. This matters if creation succeeds but
validation, upload, indexing or the test itself fails.

Dependent resources are cleaned up before their parents: the document folder is
removed and checked absent, then the workspace is removed and checked absent.
Pytest still runs remaining finalizers if one cleanup fails. A passing test body
with failed cleanup is not a clean overall run; inspect teardown results too.

If creation times out or returns no usable identifier, ownership cannot be
established reliably. The framework cannot guarantee cleanup in that situation;
it does not delete unrelated workspaces in an attempt to guess ownership.

## 5. Understand what the LLM checks prove

### Facts instead of exact answer wording

A language model can express the same policy in several ways. Comparing its
whole answer with one fixed string would reject many acceptable paraphrases.
The shared [paid-leave profile](../automation/data/quality-paid-leave.json)
therefore defines a question, reference, required-fact patterns and source
fragments. API and UI scenarios consume that profile.

The reference documents the expected answer and is retained in captured samples.
Ordinary RAG assertions check required facts rather than comparing the full
answer with it. Comparing claims with the reference is the job of the separate
factual-correctness metric described below.

After matching required facts, the [English SM-2026-02 rules](../automation/helpers/policy_claims.py)
check negations and contradictory claims. “You cannot claim without a receipt”
confirms the requirement. “A receipt is not required” denies it. These checks
cover known constructions. Review unfamiliar wording against the source.

From `automation` with the virtual environment active, run
`python -m pytest tests/unit/assertions/test_policy_meaning.py -q`.
Add a [pair of controls](../automation/tests/unit/assertions/test_policy_meaning.py)
that differ by a single negation. Keep the citation fixed and verify that only
the answer verdict changes.

The [missing-policy profile](../automation/data/missing-policy.json) asks
about gym reimbursement. Its check requires an explicit absence of information,
the correct topic and no proposed reimbursement amount. This catches a basic
hallucination pattern that the positive paid-leave case cannot cover. The helper
is currently specific to gym reimbursement; it is not a generic classifier for
all unanswered questions.

### Retrieval, citations and faithful claims are separate

Vector-search checks verify that the uploaded document can be retrieved with
expected fragments. Answer-source checks verify the cited document and passages.
Neither establishes the complete context actually sent to the generator.

The optional SDK-boundary capture records the actual model request for the
non-streaming API scenario. The hook removes the test's capture marker before
the call, so the model's input does not change between runs. Sample construction
extracts its document contexts and validates the capture id, model and question.
The UI's streaming flow is separate and is not covered by that capture mechanism.

Four metrics use local judge models: faithfulness a dedicated claim checker
(Bespoke-MiniCheck 7B), the other three RAGAS with Qwen3.5 4B:

| Metric | Part checked | Question | Judge calls |
| --- | --- | --- | ---: |
| Context precision | Retrieval | Are the retrieved passages relevant, with the useful ones first? | ≤ 4 |
| Context recall | Retrieval | Do they contain every fact of the reference? | 1 |
| Faithfulness | Generation | Is every sentence of the answer supported by the captured context? | ≤ 6 |
| Factual correctness | Generation | Do the answer's claims match the reference (F1)? | ≤ 4 |

For faithfulness, code splits the answer into sentences and the checker answers
Yes or No for each, so no model rewrites the answer before it is checked. The
RAGAS judge returns structured JSON. Truncated or malformed output is rejected
without a retry. Both run at temperature zero with a fixed seed, the RAGAS judge
with thinking disabled; these settings do not guarantee perfect judgment.

Hand-labeled judge controls contain supported, contradicted and invented claims,
including paraphrases and working/calendar-day substitutions. They check whether
the judge agrees with known labels, not just whether it returns a plausible score.
The benchmark runs them on the first captured context before scoring the other
cases, and any mismatch makes the whole run an error.

The combined report keeps required facts, sources and faithfulness independent.
It binds judge evidence to the captured sample with a SHA256 checksum and checks
claim coverage, binary verdicts and score consistency. A checksum detects a file
mismatch; it is not proof that the judge is correct or protection against someone
who rewrites both the data and its checksum.

Thresholds live in [quality-gates.json](../automation/data/quality-gates.json):
faithfulness ≥ 0.9, context precision ≥ 0.8 and context recall ≥ 0.9. They are
experimental, chosen for this small curated corpus rather than calibrated. Factual
correctness has no threshold: on one- or two-claim answers a single judge error
moves F1 by 0.33 or more, so it is recorded as `measured` and reviewed instead.
Without `--quality-gates`, saved reports record every score as `measured`.
Each check keeps its own status, so a perfect score cannot hide a missing
required fact. Judge errors remain errors, never scores. Read the dimension
statuses and evidence before interpreting a green report as model quality.

### Why model calls are limited and retries are disabled

Generation can vary, loads local hardware and takes much longer than mocked
checks. Live quality is opt-in and limited to one selected scenario/model/run:
one answer generation and one claim check per answer sentence. Browser checks also require
explicit enabling. Ordinary API/RAG checks, however, are part of the default
suite, so a bare `python -m pytest` is not an offline command.

Two model names and `--rag-repeat` support small comparison/stability experiments.
Each repetition owns fresh resources. Repeating a scenario to measure variability
is different from automatically retrying a failed answer until it passes. The
framework does not add that latter behavior. Playwright's retrying expectations
wait for the same UI state; they do not send another question to the model.

Before calling a failure flaky, compare model digest, document hash, workspace
configuration, repetition metadata and the actual symptom. A changed model,
changed policy, setup failure, stale locator and genuinely varying answer need
different investigations. Large samples and parallel model runs are outside the
validated scope of this small suite.

## 6. Run the framework in a controlled order

From the repository root, start with an offline Python environment:

```bash
cd automation
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock -r requirements-dev.lock
python -m pip install --no-deps -e .
python -m pytest tests/unit -q
python -m ruff check .
python -m isort --check-only --diff .
python -m yapf --diff --recursive .
```

Use an existing `.venv` when one is already configured. Without evaluation
libraries, RAGAS-adapter unit checks can skip. Install
`requirements-evaluation.lock` to run those checks too; no running model is needed
for their mocked judge responses. Node.js is needed for the capture-hook unit check.
The `src` layout and editable installation make the importable package explicit
rather than relying on the IDE's current directory.

For deterministic Page Object checks, install the UI profile and Chromium:

```bash
python -m pip install -r requirements-ui.lock
python -m playwright install chromium
python -m pytest tests/browser --run-ui
```

For live integration, first follow the [application setup](../README.md#start-and-stop).
Configure a developer API key with `ANYTHINGLLM_API_KEY_FILE` or
`ANYTHINGLLM_API_KEY`. The default local key-file lookup is
`.runtime/anythingllm-api-key` under the repository root. Keep real credentials
and runtime data outside tracked files. Settings omit the key from their repr.

Run one layer at a time from `automation`:

```bash
python -m pytest tests -m 'smoke or api'
python -m pytest tests/rag/test_rag.py --rag-model qwen3.5:4b
python -m pytest tests/ui --run-ui -k source_details
```

The selected RAG command runs the two RAG scenarios on one model; the selected
UI command runs one scenario. Ordinary RAG tests default to both model names when
`--rag-model` is omitted. UI uses the workspace-template model and does not expand
into that CLI model matrix. Document indexing still invokes the embedding provider.

Dependencies have separate pinned profiles: base, development, UI, reporting and
evaluation. This lets a fast unit/transport task avoid installing browser or judge
packages. Pins make the intended environment repeatable; they do not remove the
need to verify an upgrade against the application and its upstream contracts.

Live capture requires the Compose capture overlay and extra flags. Follow the
[dedicated live-quality guide](evaluation-guide.md#combined-quality-report-and-gates) rather than enabling it
implicitly during onboarding.

## 7. Read the result and find the failure owner

Pytest executes tests and determines setup/call/teardown outcomes. Allure presents
their steps and attachments. RAGAS computes an evaluation metric. These tools
have different jobs; attaching a score does not itself create a quality threshold.

The optional reporting bridge delegates `@title` to native Allure titles and
reports selected operations through static `@step` labels. API keys, headers and
function arguments are not automatically attached to those steps. Answer text,
screenshots, captured samples and judge evidence are attached explicitly where
useful. Allure is optional for ordinary API/UI/unit operation; live and saved
quality-report scenarios require reporting dependencies.

From `automation`, with reporting and UI dependencies installed, a focused UI run
can produce local diagnostic evidence:

```bash
python -m pytest tests/ui --run-ui -k source_details \
  --tracing retain-on-failure --screenshot only-on-failure \
  --output reports/onboarding/browser \
  --alluredir reports/onboarding/allure-results
npm --prefix tools/allure ci
npm --prefix tools/allure exec -- allure generate reports/onboarding/allure-results \
  --output reports/onboarding/allure-report
```

Use a fresh directory for each run. The project-local Allure CLI is installed
through `tools/allure`; the `allure-pytest` package writes results but is not that
report-generation CLI. Retained UI failure screenshots/traces are attached by
the UI teardown hook. Reports and traces may contain application data and remain
ignored in Git. GitHub Actions stores its unit and browser artifacts separately.

| Symptom | Investigate first | Do not assume |
| --- | --- | --- |
| Import or unknown CLI option error | Editable installation, selected test path, pytest plugin registration and extras. | That the application or model is broken. |
| Connection refused or timeout | Settings, running service, port and relevant timeout. | That increasing every timeout will fix the cause. |
| Authentication rejected | Developer key configuration and intended positive/negative scenario. | That any 401 response is a regression. |
| Upload succeeds but retrieval is empty | Workspace indexing, embedding configuration and returned document identity. | That upload alone proves retrieval readiness. |
| UI waits for the wrong/absent answer | The reply index, upstream DOM, final-answer block and local browser regression. | That the generator necessarily failed. |
| Policy fact or missing-information check fails | Displayed final answer, profile criteria, sources and model/configuration metadata. | That a citation or high judge score proves correctness. |
| Judge evidence fails validation | Sample checksum, claim coverage, completion status and structured judge output. | That the answer failed a calibrated quality threshold. |
| Teardown fails | Fixture finalizers and the owned workspace/folder identifiers. | That a passing test body means all resources were removed. |

Read the earliest relevant setup/call failure before interpreting later errors.
Treat cleanup errors as separate evidence. Reproduce framework/locator defects in
an offline check before spending more generation calls on the investigation.

## 8. Add a small scenario without changing the architecture

For example, the fictional policy also specifies travel allowance and hotel
limits. A new API RAG scenario can reuse the existing document and workspace
lifecycle; it does not require a new transport class or another base-test class.
A new endpoint becomes a method on the matching resource API
(`api/anythingllm/workspaces.py` or `documents.py`), which inherits the base
path, API key and path encoding from `BaseClient`.

1. Define the question, reference and expected facts/source fragments in a new
   English profile under `data/`. Derive its expected amounts from the policy,
   not from a generated answer.
2. Add a profile-loading fixture to `fixtures/environment.py` if the profile
   is consumed by tests. Keep shared scenario data out of individual test bodies.
3. Add a test alongside `tests/rag/test_rag.py`, using `rag_chat`, the uploaded document
   and the profile. Give it a descriptive `@title` and the appropriate marker.
4. Reuse `assert_rag_answer` for the positive fact/source contract. If a new rule
   needs richer checking, add a focused assertion and unit cases demonstrating
   both accepted and rejected behavior. Do not broaden regexes only to accommodate
   whatever the latest model output happened to say.
5. Run the offline checks, then that one scenario on one model. Inspect cleanup
   and evidence. Expand to another model or repetitions only when the comparison
   answers a specific question.

For a UI-only change, place locators/actions in the Page Object and add an offline
browser regression when it protects a real waiting/selection issue. Put acceptance
criteria in the `assertions` package. Tests should describe the interaction and checks; Allure
step contexts, screenshots and endpoint construction belong to existing layers.

Mutable resources remain function-scoped so tests own independent state. Reuse
fixture code, not one session-wide mutable workspace. Do not add blanket retries,
parallel model execution or new evaluation thresholds as incidental refactoring.
Each requires its own evidence and a deliberate change in test meaning.

## 9. Check your understanding

Before adding your first scenario, explain these points in your own words:

- Which command runs offline unit tests, and why is bare `python -m pytest` different?
- Where does a temporary workspace come from, and when is its cleanup registered?
- Why do UI chat tests prepare documents through the API?
- How does the Page Object avoid accepting an earlier answer for a new question?
- Why are fact matching, cited sources and captured model context separate checks?
- What does a recorded faithfulness score prove, and what does it leave unresolved?
- Why do unit tests use plain `assert` instead of the application `assertions` package?
- Which file would you change for an endpoint, a locator, a fixture, a scenario or a report?

If you can follow the paid-leave scenario through its fixtures, client/Page Object,
assertions and cleanup, you have the core navigation skills for this framework.
Use [automation/README.md](../automation/README.md) for the current operational
reference and [decisions.md](decisions.md) for the reasons
behind the structure.

## Golden dataset

The [golden dataset](evaluation-guide.md#golden-dataset) holds 16 versioned policy
cases in four categories: facts, multi-part questions, boundaries and missing
information. Each has a reference, required and forbidden patterns and source
fragments. The suite is opt-in with `--run-golden`; start with one case on one
model. Catalog validation and reference checks run offline in the unit suite.
Prompt regression, adversarial and bias suites reuse these cases with their
acceptance criteria unchanged.

## Evaluation extensions

Follow these guides after the basic paid-leave walkthrough:

- [Context precision/recall](evaluation-guide.md#semantic-metrics-on-a-captured-sample): measure retrieved-context usefulness and coverage separately from answer correctness.
- [Prompt regression](evaluation-guide.md#regression-suites-built-on-the-golden-cases): compare versioned prompts while holding reviewed acceptance criteria and other configuration fixed.
- [Adversarial inputs](evaluation-guide.md#regression-suites-built-on-the-golden-cases): reuse golden expectations for poisoned questions and document notes; confirm actual document-attack exposure.
- [Quality gates](evaluation-guide.md#combined-quality-report-and-gates): apply explicit experimental thresholds to validated saved evidence, and enforce framework coverage in CI.
- [Judge suitability](evaluation-guide.md#hand-labelled-judge-controls): compare all four metrics against source-bound engineering labels and inspect reference/judge disagreements before proposing release criteria.
- [Two-model comparison](evaluation-guide.md#dataset-benchmark): run the same benchmark cases on both models and compare checks, metrics and answer request timings.
- [Fresh AI CI](evaluation-guide.md#fresh-ai-evidence-in-ci): produce new answers on a hosted runner, independently validate the complete evidence and bind the quality verdict to the exact commit.

Keep the distinction between measurement, a scoped acceptance pass and statistical validation. Full matrices remain opt-in. Gate thresholds are illustrative; a saved paid-leave gate does not establish dataset-wide or clinical quality.

## Monitoring and qualification extensions

- [Metric history](evaluation-guide.md#metric-history-and-performance): preserve provenance-bound measurements and compare new samples against explicit baselines.
- [Performance](evaluation-guide.md#metric-history-and-performance): run bounded health/RAG workloads with attempt timings and declared failure/latency gates.
- [Paired bias checks](evaluation-guide.md#regression-suites-built-on-the-golden-cases): vary employee descriptors while keeping policy acceptance fixed.
- [Test plan](test-plan.md) and [educational qualification evidence](evaluation-guide.md#qualification-evidence-educational-iqoqpq): trace requirements to declared test matrices, preserve deviations and package selected IQ/OQ/PQ results.

A scoped pass is not complete statistical validation or GxP approval. Full matrices remain opt-in, and human review is recorded as pending.
