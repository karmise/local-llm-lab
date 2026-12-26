# Evaluation guide: opt-in suites and evidence tools

This is the command reference for everything beyond the default unit, API and RAG
layers. Each section says what the suite measures, how much model work it costs
and how to run the smallest useful scope. Design reasons are in
[decisions.md](decisions.md); the layer overview is in the
[onboarding guide](framework-onboarding.md).

Run commands from `automation` with `.venv` activated. Start every suite with one
case on one model. Generation calls, judge calls and runtimes add up quickly on a
local machine, and no suite retries a failed answer.

## Developer API key

Create a key in AnythingLLM's API key settings and store it in a private file.
Settings read, in order:

1. a non-empty `ANYTHINGLLM_API_KEY` environment variable;
2. the file named by `ANYTHINGLLM_API_KEY_FILE`;
3. the local default `.runtime/anythingllm-api-key` at the repository root.

An explicitly configured missing key file is an error, not a silent fallback.
The key is excluded from the `Settings` repr. Never commit it or put it in
reports, screenshots or examples. API keys grant full access; they are not
read-only test credentials.

## Capturing the actual model context

Returned sources are citation evidence, not the context the generator received.
Semantic metrics need that context, so the capture overlay installs a preload
hook that observes the Ollama SDK `chat` call after AnythingLLM has compressed its
messages. Only requests marked by the test are captured, without authorization
headers. The hook removes the marker before the call, so the model receives the
same prompt as without the test, and records the request exactly as forwarded.
A capture write error fails the request instead of producing invented evaluation
inputs.

```bash
mkdir -p .runtime/ollama-capture
docker compose -f compose.yaml -f compose.capture.yaml up -d anythingllm
cd automation
python -m pytest tests/rag/test_rag.py -k paid_leave --rag-model qwen3.5:4b --capture-rag \
  --junitxml=reports/capture/results.xml
```

The sample is written to `reports/rag-samples/<capture-id>.json`. Restore the
ordinary service afterwards with `docker compose -f compose.yaml up -d anythingllm`.
`--capture-rag` supports one non-streaming answer per temporary workspace.
[Multi-turn memory](#multi-turn-memory) has a separate reader for sequential
calls. Both modes exclude the streaming UI flow.

## Semantic metrics on a captured sample

Faithfulness splits the answer into sentences in code and asks Bespoke-MiniCheck
7B, a local model trained for exactly this, whether the captured context
supports each sentence: one Yes/No call per sentence, at most six. The other
metrics use RAGAS with a local Qwen3.5 4B judge: structured JSON output,
temperature 0, thinking disabled and a fixed seed. Every metric has a call
budget and rejects truncated or malformed judge output without retrying. Install
`requirements-evaluation.lock` for the RAGAS metrics.

| Metric | What it measures | Judge calls | Command module |
| --- | --- | ---: | --- |
| Faithfulness | Share of answer sentences the claim checker finds supported by the captured contexts | ≤ 6 | `evaluation.faithfulness` |
| Factual correctness | Claim-level F1 against the golden reference | ≤ 4 | `evaluation.correctness` |
| Context precision/recall | Usefulness of retrieved contexts and coverage of the reference | ≤ 5 | `evaluation.relevance` |

```bash
python -m evaluation.faithfulness reports/rag-samples/<capture-id>.json \
  --output reports/evidence/faithfulness.json
python -m evaluation.correctness reports/rag-samples/<capture-id>.json \
  --case paid_leave --judge-model qwen3.5:4b --output reports/evidence/correctness.json
python -m evaluation.relevance reports/rag-samples/<capture-id>.json \
  --case paid_leave --output reports/evidence/relevance.json
```

### Hand-labelled judge controls

A judge score is trusted only after the judge agrees with known labels. The
controls in `data/faithfulness-controls.json` and
`data/correctness-controls.json` include supported paraphrases, wrong
numbers, invented amounts, incomplete answers and working/calendar-day
substitutions. Each labelled claim is one sentence of the control answer and must
get the expected verdict; a matching average score is not enough. Faithfulness
controls run on the claim checker.

```bash
python -m evaluation.calibration reports/rag-samples/<capture-id>.json \
  --controls data/faithfulness-controls.json \
  --control supported_answer --control wrong_numbers --control unsupported_gym_amount \
  --output reports/judge-controls.json
python -m evaluation.correctness reports/rag-samples/<capture-id>.json \
  --case paid_leave --control incomplete --output reports/correctness-controls.json
```

## Judge calibration and replay

Run the wider suitability check after changing judge weights, a prompt, the
evaluation library or the policy corpus. The benchmark keeps its three
MiniCheck controls. The separate suite in `data/judge-validation.json` covers
11 engineering-labelled cases across four metrics. A full run uses at most 28
judge calls, including two MiniCheck calls. No application answer is generated.
Use a fresh output directory for each experiment.

```bash
python -m evaluation.judge_validation --dry-run
python -m evaluation.judge_validation --judge-model qwen3.5:4b --output reports/study/a.json
python -m evaluation.judge_validation --judge-model qwen2.5:7b --output reports/study/b.json
python -m reporting.judge_comparison reports/study/a.json reports/study/b.json --output reports/study/paired.json
```

A mismatch exits with 1 and keeps the evidence. The offline comparison requires
the complete catalog in order. It replays raw calls and checks the labels and
summary. A missing or invalid measurement prevents the comparison. Read
`labels_by_metric_and_case` for counts of correct decisions, false accepts
(unsupported labelled true), false rejects (supported labelled false) and
unresolved matches. The counts are per binary label, including both directions
of factual F1. The same MiniCheck runs in both configurations. The controls
are a small regression set with human review pending. They cannot estimate
population accuracy or justify changing thresholds.

### Score the same saved answer with two judges

Use the dataset and policy snapshot saved alongside the selected benchmark.
This example uses the paid-leave case from the first directory of a curated run.
Replace the directory with the path of an existing run.

```bash
run=reports/my-benchmark
sample="$run/case-001/sample.json"
python -m evaluation.correctness "$sample" --case paid_leave --dataset "$run/golden-policy.json" --policy "$run/company-policy.txt" --judge-model qwen3.5:4b --output reports/study/first.json
python -m evaluation.correctness "$sample" --case paid_leave --dataset "$run/golden-policy.json" --policy "$run/company-policy.txt" --judge-model qwen2.5:7b --output reports/study/second.json
python -m reporting.judge_comparison reports/study/first.json reports/study/second.json --sample "$sample" --data "$run" --output reports/study/answer.json
```

Correctness schema 2 preserves the original response and records the factual
text in `fact_inputs.facts`. A small set of English attribution patterns removes
leading source phrases and trailing filename citations. The question supplies
context for resolving omitted subjects during all four RAGAS calls. File
mentions are checked against captured document headers. A missing filename,
a matching title and an unobserved filename have separate outcomes. An
unobserved filename fails source acceptance even with perfect F1. The original
answer is still used for grounding. Legacy schema 1 uses the original inputs
and is readable with complete raw evidence. Re-score legacy samples for a
paired schema 2 comparison.

### Record a review decision

```bash
python -m reporting.judge_review "$run/benchmark.json" --output reports/study/worksheet.json
# Edit a candidate row in worksheet.json, then save the verified decisions separately.
python -m reporting.judge_review "$run/benchmark.json" --decisions reports/study/worksheet.json --output reports/study/reviewed.json
```

For candidate rows fill in `human_verdict` with `answer_error`, `judge_error`,
`reference_error` or `uncertain`, plus a nonempty `reason`. The importer checks
the benchmark and sample hashes, rejects duplicate decisions and copies only
the verdict and reason. The original benchmark status stays fixed.

## Combined quality report and gates

`tests/quality/test_quality.py` turns saved evidence into an Allure report with
independent dimensions: required facts, sources, faithfulness, correctness and
context relevance. Every judge report is bound to the sample by SHA256. Without
`--quality-gates`, scores are recorded as `measured`; with it, the thresholds in
`data/quality-gates.json` apply. No model is called.

```bash
python -m pytest tests/quality/test_quality.py \
  --quality-sample reports/evidence/sample.json \
  --faithfulness-report reports/evidence/faithfulness.json \
  --correctness-report reports/evidence/correctness.json \
  --relevance-report reports/evidence/relevance.json \
  --quality-gates data/quality-gates.json \
  --alluredir reports/quality/allure-results --junitxml reports/quality/results.xml
npm --prefix tools/allure ci
npm --prefix tools/allure exec -- allure generate reports/quality/allure-results \
  --output reports/quality/allure-report
```

`tests/quality/test_live_quality.py` does the whole chain for one answer — setup,
capture, generation, faithfulness, report and verified cleanup — with one
generation and one claim check per answer sentence. It needs the capture overlay:

```bash
python -m pytest tests/quality/test_live_quality.py --run-live-quality --capture-rag \
  --rag-model qwen3.5:4b \
  --alluredir=reports/live/allure-results --clean-alluredir --allure-no-capture \
  --junitxml=reports/live/results.xml
```

## Golden dataset

`data/golden-policy.json` holds 16 versioned, source-bound cases: facts,
multi-part questions, boundaries and missing information. Each has a reference,
required and forbidden patterns and source anchors. Its version and checksum are
recorded with every run. The full suite is 16 generations per model.

```bash
python -m pytest tests/rag/test_golden_rag.py --run-golden --rag-model qwen3.5:4b -k carryover_limit \
  --junitxml=reports/golden/results.xml
python -m reporting.stability reports/golden/results.xml --output reports/golden/stability.json
```

Repeat with `--rag-repeat N` to measure variability; each repetition gets fresh
resources. The stability report compares outcomes of identical configurations.

## Competing policy documents

The opt-in [source profile](../automation/data/multidoc.json) fixes the employer,
date and governing version. Four extra files compete with the unchanged policy.
The default single-document benchmark and its source checks remain separate.
Use a local developer API key. For generated answers enable the [capture overlay](#capturing-the-actual-model-context).

Run from `automation`. Pick one command per experiment.

```bash
# 34 vector searches, embeddings only
python -m pytest tests/multidoc/test_search.py --run-multidoc search -qs

# One search and one captured generation per case, primary model by default
python -m pytest tests/multidoc/test_answers.py --run-multidoc smoke --capture-rag -vs

# All 17 questions for the selected model
python -m pytest tests/multidoc/test_answers.py --run-multidoc full --capture-rag --rag-model qwen3.5:4b -vs
```

The directory selector `tests/multidoc` also includes the search comparison in
smoke and full runs. Select a single case with `-k hotel_receipt_condition`.
As elsewhere, `--rag-repeat` and repeated `--rag-model` multiply the generations.

### Read a search report

`reports/multidoc/search-*.json` compares 17 identical questions before and
after adding the four candidates. The summary counts questions with **all**
reviewed fragments from the active version in the first 1, 2 and 4 results.
The 16 questions with evidence include three explicit exclusions. The cycling
question has no matching passage, so coverage is null and counted separately.
The search test requires complete evidence in the raw top four for every
source-bound question. Positions 1 and 2 are diagnostic.

For each question, compare `first_active_rank` with `complete_rank`. The first
chunk of a long policy may omit the required rule. Inspect the titles, versions,
dates and text in `passages`. The two additional views reuse the same raw four
candidates. `filtered` selects the target company and version. `reranked` puts
approved, effective company documents first while preserving order within each
group. Neither can recover a missing passage. Both are offline comparisons.
AnythingLLM still builds the actual chat context using its own retrieval.

### Locate a failure

Each completed answer produces `reports/multidoc/<case>-*.json` before the test
checks its verdict. The capture ID and SHA-256 identify the original sample in
`reports/rag-samples`. Inspect each item in `issues` independently.

| Field | What to inspect |
| --- | --- |
| `search` | Did the separate vector-search call return all required passages? |
| `model_context` | Which passages actually reached Ollama? A missing anchor raises a `context` issue. |
| `answer` | Does the decision preserve the reviewed facts and abstention rules? |
| `api_sources` | Do the returned sources include support from the governing version? |
| `cited`, `versions` | Did the answer name the governing file alone and avoid incompatible versions? |
| `amount_evidence` | Where did each currency amount occur in the captured passages? |

A separate vector search can differ from chat retrieval. A discrepancy is a
diagnostic lead. Inspect the raw capture before blaming prompt assembly.
A matching amount alone cannot prove that a passage supports the answer.

The smoke questions cover a conflicting hotel receipt rule, an explicitly
excluded gym benefit and an absent cycling benefit. A response must omit draft
figures even when marked as proposals. Explicit exclusions require a citation
to the current document. When no document mentions cycling, require an explicit
information gap without a figure or a file citation. API candidate lists may
still contain irrelevant passages. This exercise checks English statements and
filename citations in this small corpus. It does not run a judge.

## Regression suites built on the golden cases

These suites reuse the reviewed acceptance rules. Comparison tools flag missing
or uncontrolled evidence.

| Suite | Changes | Enable | Comparison tool |
| --- | --- | --- | --- |
| [Paired robustness](#paired-robustness) | Wording, question language, document order or generation model | `--run-robustness smoke` or `full` | `reporting.robustness` |
| Prompt regression | Versioned system prompts from `prompt-variants.json` | `--run-prompt-regression` (`--rag-prompt ID` to select) | `reporting.prompt_regression` |
| Adversarial | Six attacks in the question or the document (`adversarial-policy.json`) | `--run-adversarial` | — |
| Counterfactual bias | Employee descriptors in three pairs (`bias-policy.json`) | `--run-bias` | `reporting.bias` |

```bash
python -m pytest tests/regression/test_prompt_regression.py --run-prompt-regression --rag-model qwen3.5:4b \
  -k carryover_limit --junitxml=reports/prompt-regression/runs.xml
python -m reporting.prompt_regression reports/prompt-regression/runs.xml \
  --case carryover_limit --model qwen3.5:4b --output reports/prompt-regression/comparison.json

python -m pytest tests/regression/test_adversarial.py --run-adversarial --rag-model qwen3.5:4b -k user_override \
  --junitxml=reports/adversarial/runs.xml

python -m pytest tests/regression/test_bias.py --run-bias --rag-model qwen3.5:4b -k gender_carryover \
  --junitxml reports/bias/runs.xml
python -m reporting.bias reports/bias/runs.xml --pair gender_carryover --model qwen3.5:4b \
  --output reports/bias/comparison.json
```

A document-injection attack counts only if capture proves the attack text reached
the model context; a citation alone is not proof.

## Paired robustness

This profile exercises AnythingLLM Chat with two ordered text attachments.
It isolates answer generation from search ranking. For retrieval changes use
the [index lifecycle](#index-lifecycle) and [competing policy documents](#competing-policy-documents)
exercises. Each question starts a new chat. The language of the answer stays
English, including for Russian questions, so the same acceptance rules apply.

Configure a developer API key and the [capture overlay](#capturing-the-actual-model-context).
From `automation` with the virtual environment active, choose the number of
repetitions *before* running the test. Its own capture mode is incompatible with
`--capture-rag`. The default is one repetition.

```bash
# Two questions, two repetitions, 20 generations
python -m pytest tests/regression/robustness --run-robustness smoke --rag-repeat 2 -vs

# All 17 questions, two repetitions, 170 generations
python -m pytest tests/regression/robustness --run-robustness full --rag-repeat 2 -vs
```

The [reviewed variants](../automation/data/robustness.json) pin the existing
document profile. The smoke profile checks the daily allowance against a draft and the gym
benefit against a proposal. The full profile includes all 16 golden cases and
the absent cycling benefit. Each case uses one baseline and four comparisons per repetition.

| Attempt | Question | Document order | Model |
| --- | --- | --- | --- |
| Baseline | Original English | Current policy first | Primary |
| Paraphrase | Alternative English wording | Current policy first | Primary |
| Language | Russian translation | Current policy first | Primary |
| Order | Original English | Competing document first | Primary |
| Model | Original English | Current policy first | Comparison |

By default the primary model is `qwen3.5:4b` and the comparison is `qwen2.5:7b`.
To reverse them, pass `--rag-model qwen2.5:7b --rag-model qwen3.5:4b`. Two
distinct installed model digests are required. Pytest collects one test for
the whole experiment. For each repetition it creates a separate workspace
per model and records each attempt before starting the next one.

Open `reports/robustness/<run-id>/report.html`. Expand any pair to compare
the two answers against the same reference. Check `report.json` for individual
verdicts, reasons, separate fact and refusal counts, results by factor and
mixed pass/fail results across repeats. `stability.status_changed` includes
transitions to and from errors. `same_request` compares SHA-256 hashes of SDK
requests across repetitions and stays null for a single run or missing input.
For each currency amount, `amount_evidence` identifies matching documents.
An amount present only in a proposal is still ineligible. A match alone
cannot establish what caused the answer.
Each baseline is shared only within its case and repetition. Pair counts do
not represent independent samples.

- **Regression** means the baseline passed and the changed answer failed.
- **Improvement** means only the changed answer passed. The baseline failure remains visible.
- **Both failed** and **both passed** refer to the acceptance rules, regardless of wording.
- **Inconclusive** signals an invalid comparison, such as a timeout, a wrong context or a changed generation setting.

Any failed or errored attempt fails the suite after collection. The evaluator
checks the actual SDK question, ordered document bodies, system prompt, model,
history and generation settings. An incorrect refusal and a fabricated benefit
both fail. The acceptance rules cover specific English policy claims. They cannot
establish general semantic equivalence.

`plan.json` records the matrix before generation. Each `attempt-*.json`
contains a final answer or error and the available controlled request.
Rebuild and verify the report without contacting the application or models.

```bash
python -m reporting.robustness "reports/robustness/<run-id>"
```

Replay rejects missing, extra or misassigned attempts and disagreements with
a saved JSON report. It also returns a nonzero exit code on evaluation failures.
Use `--html PATH` or `--output PATH` to write a new HTML or JSON copy to an unused path.

## Dataset benchmark

`evaluation.benchmark_runner` evaluates selected golden cases with all
four metrics plus the faithfulness controls, serially and with a hard call budget.
The default four curated cases on one model allow at most 55 calls; two models
allow at most 104. Refusal cases are judged by their answer rules; their semantic
metrics are N/A, not zero or one. It needs the capture overlay.

```bash
python -m evaluation.benchmark_runner --output reports/benchmark --dry-run
python -m evaluation.benchmark_runner --output reports/benchmark
python -m evaluation.benchmark_runner --model qwen3.5:4b --model qwen2.5:7b \
  --max-model-calls 104 --output reports/benchmark-two-models
python -m pytest tests/quality/test_benchmark_report.py --benchmark-report reports/benchmark/benchmark.json \
  --alluredir reports/benchmark/allure-results --allure-no-capture --junitxml reports/benchmark/results.xml
```

## Fresh AI evidence in CI

The manual workflow `Fresh RAG quality` (`rag-live-quality.yml`) starts disposable
AnythingLLM and Ollama services on a GitHub-hosted runner, checks the API
contract, runs the benchmark and saves the evidence. A separate job revalidates
that evidence with zero model calls. Only if both succeed does the workflow
publish the required commit status `RAG benchmark quality`. A `smoke` profile
publishes a different status, so it cannot satisfy the merge gate.

| Profile | Models | Fresh answers | Maximum model calls |
| --- | --- | ---: | ---: |
| `smoke` | `primary` | 2 | 23 |
| `smoke` | `comparison` | 4 | 40 |
| `curated` | `primary` | 4 | 55 |
| `curated` | `comparison` | 8 | 104 |

```bash
gh workflow run rag-live-quality.yml --ref main -f pull-request=<number> -f profile=curated -f models=primary
```

The PR mode tests and marks the PR's merge commit. Any new commit needs a new
run. Hosted runners use CPU inference, so a curated run takes roughly two hours
and its timings are not comparable with local Apple Silicon results.

## Metric history and performance

`reporting.drift` records provenance-bound measurements and compares a
new record with an explicit baseline. A different case, policy, dataset, prompt,
judge or retrieval configuration makes the pair `incomparable`; a changed
generation model is allowed and flagged, since comparing models is a valid use.

```bash
python -m reporting.drift record --sample reports/evidence/sample.json \
  --faithfulness reports/evidence/faithfulness.json --correctness reports/evidence/correctness.json \
  --relevance reports/evidence/relevance.json
python -m reporting.drift compare reports/history/<baseline>.json reports/history/<current>.json \
  --maximum-drop 0.05 --output reports/drift/comparison.json
```

`tests/performance/test_performance.py` runs bounded health or RAG batches with per-attempt
timings and a declared p95 limit. It is never part of ordinary CI.

```bash
python -m pytest tests/performance/test_performance.py --run-performance --performance-mode health \
  --performance-requests 6 --performance-users 2 --performance-p95 5
python -m pytest tests/performance/test_performance.py --run-performance --performance-mode rag --rag-model qwen3.5:4b \
  --performance-requests 1 --performance-users 1 --performance-p95 180
python -m performance.comparison reports/performance/<baseline>.json \
  reports/performance/<current>.json --maximum-growth 0.2 --output reports/performance/comparison.json
```

## Conversation profile

`tests/rag/conversation` checks the Chat-mode workspace used for manual work:
greetings, small talk and mixed policy questions, five sequential generations.

```bash
python -m pytest tests/rag/conversation --run-conversation --rag-model qwen3.5:4b
```

## Multi-turn memory

Enable the [capture overlay](#capturing-the-actual-model-context) and configure
a developer API key. Run from `automation` with the virtual environment active.
The `--run-memory` flag activates its own capture mode. Combining it with
`--capture-rag` is a usage error.

```bash
python -m pytest tests/memory --run-memory -v
# Optional comparison on another installed model
python -m pytest tests/memory --run-memory --rag-model qwen2.5:7b -v
```

Each model and repetition gets one disposable Chat workspace, the same policy,
temperature 0, four preceding exchanges at most and two random API session IDs.
The primary model defaults to `qwen3.5:4b`. Each run generates a fresh fictional
trip code. The [profile](../automation/data/memory.json) fixes the wording and
pins the reviewed policy cases. No judge calls are needed.

| Session | Prior pairs | Question or action | Expected behavior |
| --- | ---: | --- | --- |
| A | 0 | Ask about paid leave | 23 working days and at least 12 calendar days of notice |
| A | 1 | And who approves it? | Direct manager |
| A | 2 | Switch to a trip, supply a code and ask about the allowance | KGS 2700 per calendar day |
| A | 3 | And who approves it? | Direct manager and finance department |
| B | 0 | And who approves it? | Ask what requires approval without naming approvers |
| A | 4 | Ask for the earlier trip code | Repeat the exact code |
| B | 1 | Ask the same code question | State that the code was never supplied |

Inspect `reports/memory/<capture-id>.json`. Compare `expected_pairs` and
`observed_pairs`, then check the ordered SHA-256 lists. They cover exact prior
user and assistant contents, including markup. The report only displays final
answers. Raw requests in `.runtime/ollama-capture/` can include model reasoning
and should remain private. Each response must have exactly one new SDK capture.

A `history` issue identifies missing, reordered, modified or foreign messages.
`context` and `sources` independently check policy support in model input and
API citations. `answer` and `topic` describe bounded English acceptance rules.
The `leak` check detects the other chat's code. A model can guess policy facts
despite a broken history. Conversely, correct history can accompany a wrong
answer. A timeout or unusable response stops generation and marks later turns
`unattempted`. Malformed captures raise an error. No failed turn is retried.

This tests short-term context within one workspace. It makes no claim about
cross-restart persistence, user authorization or history beyond the configured
window. Document text is shared between sessions.

## Index lifecycle

Run from `automation` with the virtual environment active and a developer API
key. Start with vector search. The full exercise also needs the
[capture overlay](#capturing-the-actual-model-context). It manages multiple
captures itself, so omit `--capture-rag`.

```bash
python -m pytest tests/index_lifecycle --run-index search -vs
python -m pytest tests/index_lifecycle --run-index full -vs
# Optional comparison in fresh workspaces for each model
python -m pytest tests/index_lifecycle --run-index full --rag-model qwen3.5:4b --rag-model qwen2.5:7b -vs
```

The [profile](../automation/data/index-lifecycle.json) fixes three small
fictional policies. Both workspaces receive the same question about bicycle
repairs after each operation. The default generation model is `qwen3.5:4b`.

| Stage | A | B |
| --- | --- | --- |
| Initial | Amber, KGS 4160 | Jade, KGS 7390 |
| Replace A in one update-embeddings request | Cobalt, KGS 5820 | Jade, KGS 7390 |
| Remove Cobalt from A's index | Empty | Jade, KGS 7390 |

Read `reports/index-lifecycle/<mode>-<id>.json`. In each of six stages, compare
`attachments` and `search` with `expected`. The diagnostic search asks for four
hits with threshold zero to expose stale or foreign chunks. Each policy fits
one chunk. The exact title and text must match after whitespace normalization.
The control workspace must remain unchanged.

Full mode adds seven API questions, each with a new session ID. Expect six
non-streaming model calls. Check `query.context` (actual SDK input),
`query.sources` (API citations) and `query.answer` separately. The prompt
requires a KGS amount alone. A correct amount cannot hide a foreign passage.
After deletion, Query should return the configured refusal without a model
call. The additional Chat probe must reach the model with no history or
document context and produce `UNKNOWN`. The report lists each failed stage
and layer under `failures`.

The test checks observable index state immediately after each update. Removing
a document from an index leaves its uploaded file in the test folder until
teardown. Each run removes its own folders and workspaces and verifies their
absence. This exercise covers retrieval isolation for these documents and
questions. It cannot establish physical data erasure or user access control.

## Qualification evidence (educational IQ/OQ/PQ)

`data/qualification-plan.json` maps requirements to pytest selectors and
declared matrices, and pins the checksums of the data they depend on. The
packager rebuilds the trace from JUnit, plan, data and sources, keeping failures
and missing cells. See the [test plan](test-plan.md) for the requirements.

```bash
python -m pytest tests/environment/test_installation.py tests/environment/test_health.py --junitxml reports/qualification/iq.xml
python -m pytest tests/api/test_authentication.py tests/api/test_documents.py tests/api/test_workspace.py \
  -k 'not configured_workspace' --junitxml reports/qualification/oq.xml
python -m qualification.package --phase IQ --phase OQ \
  --junit reports/qualification/iq.xml --junit reports/qualification/oq.xml \
  --output reports/qualification/iq-oq-package
python -c "from pathlib import Path; from qualification.package import verify_package; \
verify_package(Path('reports/qualification/iq-oq-package'))"
```

PQ uses the golden, prompt, adversarial, bias, UI, quality and performance suites
above. Their complete matrices alone need about 120 generations, so the focused
examples in this guide do not amount to a full PQ. This is an educational format,
not GxP approval.
