# Are the Campaigns Working? A budget-allocation agent for marketing campaigns

> HackerRank Orchestrate, December 2026. An agent that tells a marketing agency **which ads to fund, where to run them, and how much to spend** for each client campaign, using only the evidence that existed at the decision date. It ships with an independent evaluator that checks every plan.

| | |
|---|---|
| **Language** | Python 3.11 |
| **Type** | Offline batch CLI (no server, no database to host) |
| **Input** | 500 scored requests, 30 campaign briefs, 8 SQLite files, ad images and videos |
| **Output** | `output.csv` (500 plans), per-case traces, an evaluation report, a usage report |
| **Tests** | 335 passing, including a 37/37 regression against the worked sample plans |
| **Evaluator result** | 500 PASS, 0 WARN, 0 FAIL on the submitted file |
| **Cost of the submitted run** | $0.00 (Groq free tier, about 553K tokens) |

---

## Table of contents

1. [The problem and the use case](#1-the-problem-and-the-use-case)
2. [Why we built it this way](#2-why-we-built-it-this-way)
3. [How it works](#3-how-it-works)
4. [Repository layout](#4-repository-layout)
5. [Installation and setup](#5-installation-and-setup)
6. [Running it (deployment and operation)](#6-running-it-deployment-and-operation)
7. [Output format](#7-output-format)
8. [The evaluator](#8-the-evaluator)
9. [Testing](#9-testing)
10. [Results, cost and known limitations](#10-results-cost-and-known-limitations)
11. [Reproducibility and nondeterminism](#11-reproducibility-and-nondeterminism)
12. [Security and what stays out of version control](#12-security-and-what-stays-out-of-version-control)
13. [Submission packaging](#13-submission-packaging)
14. [Troubleshooting](#14-troubleshooting)

---

## 1. The problem and the use case

A marketing agency runs ads for 30 clients. Each client has a fixed remaining budget, **one primary metric to improve** (for example cheaper fulfilled orders, or more qualified downloads) and **one secondary metric that must stay inside a limit** (for example returns at or below 8%, or cost per download within a ceiling). Results come in at different times: one ad has the most clicks, another has more confirmed outcomes, and a third market is still reporting.

For each of the 500 requests the agent answers the question a budget owner asks on review day: *where should the next dollar go?* A plan contains:

- **Allocations**: ad, scope (market, audience, placement) and USD amount, only for ads and scopes that are eligible and whose evidence supports spending.
- **Unallocated budget**: money deliberately left unspent when evidence is missing, pending, or breaks a limit.
- **Decision metrics**: the primary and secondary numbers behind each choice, with status (confirmed or pending) and the limit check.
- **Creative recommendations**: what to keep, edit or make, tied to a specific line of copy, image detail or video timestamp.
- **Comparisons**: findings from completed A/B tests, or a proposed future test with its arms, what is held fixed, cost and timing.
- **Evidence references and a short rationale**.

Typical users are an agency's account managers and analysts. The same pipeline fits any team that has to split a budget across variants under a hard guard-rail metric and must be able to defend each number.

### The ten kinds of question

The requests fall into ten families, detected from the question text: `ALLOCATE`, `CAPACITY`, `SINGLE_BLOCK`, `CREDIT_EDIT`, `PLACEMENT_REVIEW`, `BENCHMARK`, `DECK_CHECK`, `NET_VALUE_TERMS`, `REVISE_TEST`, `TEST_PRICED`. They cover plain allocation, ad-level spend and fulfilment limits, "one complete booking block" decisions, crediting a creative edit, reviewing placements, peer benchmarks, finance terms with per-outcome value, and priced test proposals.

The full challenge contract is in [`problem_statement.md`](./problem_statement.md).

---

## 2. Why we built it this way

**Numbers must be right and explainable.** A budget plan is only useful if every figure can be traced to a record. A language model that is asked to "decide" will sometimes produce a plausible but wrong number, and nobody can see it. So the design is split:

| Python decides | The LLM only writes |
|---|---|
| Which ads and scopes are eligible | The rationale text |
| Pooled metrics, rates, gates and limits | Comparison findings and creative reasons |
| Budget split and unallocated amount | Tie-breaks between *equally scored* creatives |
| A/B pooling, credit rule, test cost and timing | |

A wrong number is then a bug in code we can unit test, not a hallucination. The LLM receives a compact **fact pack** and may only use numbers and source ids that the pack contains. A validator rejects text that credits a creative element the pack does not credit.

**The cutoff is a hard rule.** Every request has an `as_of` date. The data layer only exposes rows that were reported (and, for ad limits, effective) on or before it. No later module can leak future data.

**Missing is not zero.** A pending count is `null` and is never funded. A measured zero is `0`. Mixing them up is the most common way to fund an ad on no evidence.

**Prove it independently.** The evaluator re-derives the answer from the raw rows without using the engine's logic, so a bug cannot hide by being wrong in the same way twice.

**Keep it cheap and repeatable.** One LLM call per case at most, cached by prompt, run on a free tier. The deterministic engine runs the whole dataset in seconds.

---

## 3. How it works

```
 marketing_requests.csv ─► RUNNER (batch, resumable, cached)
                               │ per case
   1. SPEC PARSER      regex first, small LLM fallback ─► QuestionSpec
   2. EVIDENCE STORE   read-only SQLite, as_of is a hard filter
   3. DECISION ENGINE  pure Python
        candidates per (ad, scope) ► secondary-limit gate ► ad-limit resolver
        ► allocator (greedy | single block | options) ► A/B analysis ► test planner
   4. NARRATIVE LLM    fact pack in, validated text out (cannot change numbers)
   5. ASSEMBLER        8 CSV columns, compact JSON, row validation, trace JSON
                               │
                  EVALUATOR (independent re-computation) ─► evaluation.md
                  USAGE TRACKER ─► usage_report.md
```

### Decision rules (the important ones)

- **Cutoff.** Take the newest snapshot with `reported_on <= as_of`, filtered by the request's success event and secondary metric name.
- **Pooling.** When a result spans several deliveries, sum outcomes, spend and counts, then compute the rate from the sums. Never average rates.
- **Gate.** An (ad, scope) can be funded only if its scope is eligible with a cap above zero, its primary metric is confirmed with outcomes above zero, and its secondary metric is confirmed and within the limit. Limits are inclusive (`<=` / `>=`).
- **Allocation.** Rank by the client's objective (lowest cost per outcome, highest net value per dollar, or most outcomes per dollar). Fill each in order with `min(budget left, scope cap left, binding ad limit)`. Money that no gated ad can absorb stays unallocated.
- **Ad limits.** A limit row counts only if both `reported_on` and `effective_on` are on or before `as_of`. The newest visible row wins, and its reason text sets the kind: a cap, an all-or-nothing indivisible booking, finance terms (per-outcome value), test terms, or a creative rule.
- **Credit rule for creative edits.** A result is credited to one creative element only if the A/B comparison changed *only* that element and the treatment arm won. Otherwise the plan says no single element can be credited and proposes an isolating test.
- **Test planner.** A proposed test lists two arms, the one varied element, what stays fixed, a decision rule, and its cost and timing against the request. It is flagged as not affordable or too late when it does not fit. The test cost goes in the proposed comparison, never into `unallocated_budget_usd`.
- **Decision metrics** list every (ad, scope) that delivered in an eligible scope, including those with a zero cap. Values use `round(x, 2)`.

The greedy allocator and these rules reproduce all **37 of 37** worked sample plans exactly, and that check runs as a regression test.

---

## 4. Repository layout

```
.
├── README.md                    this file
├── problem_statement.md         the challenge contract
├── AGENTS.md                    challenge rules for coding agents + build guide
├── SUBMISSION.md                packaging rules for the three uploads
├── agent_trace_instructions.md  how to export coding-agent sessions
├── dataset/                     kickoff inputs (read-only, never edited)
│   ├── marketing_requests.csv   500 scored requests
│   ├── sample_marketing_requests.csv + sample_output.csv   37 worked examples
│   ├── campaign_briefs/         30 campaign briefs (markdown)
│   ├── *.sqlite                 scopes, ads, delivery, outcomes, secondary, limits, A/B, video segments
│   ├── media/                   ad images and videos
│   └── output_json.md           JSON field guide
└── code/                        the solution (this is what goes into code.zip)
    ├── main.py                  CLI entry point
    ├── README.md                solution README packaged inside code.zip
    ├── requirements.txt         pinned dependencies
    ├── .env.example             variable names for API keys (no values)
    ├── agent/                   engine, LLM layer, runner (15 modules)
    ├── evaluation/              independent evaluator + reports
    ├── tests/                   pytest suite (335 tests)
    └── traces/                  one JSON trace per case (generated, not committed)
```

### Modules in `code/agent/`

| Module | Role |
|---|---|
| `store.py` | Loads the SQLite files and request CSVs read-only into memory. Enforces `as_of`. |
| `spec.py` | Parses the question into a `QuestionSpec` (family, allocation mode, secondary limit, shared cap, minimum outcomes, test ask). |
| `metrics.py` | Candidates per (ad, scope), pooling, and the inclusive gate. |
| `limits.py` | Resolves the binding ad limit as of the cutoff. |
| `allocator.py` | Greedy, single-block and booking-option allocation, logging the binding constraint at each step. |
| `comparisons.py` | A/B analysis, isolation check, credit rule and test planner. |
| `output.py` | Builds the 8 CSV columns, compact JSON, validates each row. |
| `factpack.py`, `narrative.py`, `assist.py`, `media.py`, `llm.py` | The LLM layer: fact pack, prompt and validator, tie-breaks and field fill, media descriptions, provider client with cache and fallback. |
| `runner.py`, `tools.py` | Per-case pipeline, checkpoints and the traced evidence tools. |
| `models.py`, `config.py` | Data classes and configuration. |

Every case writes a trace (`code/traces/<case_id>.json`) with the tool calls made, the facts retrieved, the allocation steps, the narrative source and the final row. The evaluator reads these traces.

---

## 5. Installation and setup

**Requirements:** Python 3.11, and the kickoff `dataset/` directory next to `code/`. All commands below are run from the repository root.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r code/requirements.txt
```

Dependencies (pinned): `openai` (used as a generic OpenAI-compatible client), `pydantic`, `opencv-python-headless` (video frame extraction), `python-dotenv`, `pytest`.

### API keys (optional)

The deterministic engine needs **no key**. A key is needed only to get LLM-written text.

```bash
cp code/.env.example code/.env     # Windows: copy code\.env.example code\.env
```

Then fill in values for the variable names listed in `code/.env.example`. Supported providers: `GROQ_LLM_API_KEY` (used for the submitted run), `GEMINI_LLM_API_KEY`, and `MINISTRAL_LLM_API_KEY` (fallback). If one provider returns HTTP 429 the call moves to the next. `code/.env` is ignored by git; never commit it.

Check which models your keys can reach:

```bash
python code/main.py --list-models
```

---

## 6. Running it (deployment and operation)

This project is a **batch job**, not a web service. "Deploying" it means running one command in an environment that has Python 3.11, the dataset and, optionally, an API key. That works the same on a laptop, a CI runner or a scheduled job on a server.

### Quick start, no key needed

```bash
python code/main.py --no-llm
```

Writes `output.csv` at the repository root (500 rows) with template text for every rationale. Allocations, metrics and evidence are identical to a model-assisted run. Takes seconds.

### Full run with LLM text

```bash
python code/main.py --template-for ALLOCATE,CAPACITY,SINGLE_BLOCK --finalize
```

This is the command of the submitted run. It needs at least one key in `code/.env`.

- Without `--finalize`, a free-tier quota stop ends the run with `N cases are pending` and writes nothing. Run the same command again later: finished cases are kept in `code/cache/` and `code/traces/`, so it resumes.
- `--finalize` gives the template text to any case that has no finished LLM answer, then writes the CSV.
- `--template-for FAMILY,FAMILY` keeps the template text for those families to save quota.

### Options

| Option | Effect |
|---|---|
| `--cases case_01,case_02` | Run only these cases. Writes to `code/cache/`, never to the root `output.csv`. |
| `--sample` | Run the 37 sample cases. Same safe output location. |
| `--no-llm` | Template text everywhere, no model calls. |
| `--template-for ...` | Families that use template text instead of the LLM. |
| `--finalize` | Finish with template text for unfinished cases and write the CSV. |
| `--out PATH` | Write the CSV elsewhere. |
| `--traces PATH` | Write traces elsewhere. |
| `--list-models` | List models for every provider whose key is set, then exit. |

Only a full scored run may write the root `output.csv`.

### Running unattended (CI or a scheduled job)

1. Check out the repository, so `dataset/` exists.
2. `pip install -r code/requirements.txt`.
3. Provide the keys as environment variables or write `code/.env` from your secret store. Do not bake keys into an image or commit them.
4. Run `python code/main.py ...`, then `python code/evaluation/main.py` and fail the job if it reports any FAIL.
5. Keep `code/cache/` between runs if you want repeatable text and low token use.

There is no Dockerfile in this repository. The program has no network listener, no database server and no state other than `code/cache/` and `code/traces/`, so a plain Python base image with the requirements installed is enough if you want to containerize it.

---

## 7. Output format

`output.csv` has exactly 500 data rows and these columns, in this order:

```text
case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale
```

- UTF-8, LF line endings, one row per scored `case_id`.
- Each `_json` column is a JSON array of objects, compact and on a single line. `[]` means no entries.
- `null` means pending or undefined. `0` means a measured zero.
- `unallocated_budget_usd` is the budget minus rollout allocations only.

The [JSON field guide](./dataset/output_json.md) shows one example per column.

---

## 8. The evaluator

```bash
python code/evaluation/main.py          # writes code/evaluation/evaluation.md
python code/evaluation/usage_report.py  # writes code/evaluation/usage_report.md
```

The evaluator judges `output.csv` independently of the decision engine (it reuses only the data loader) and gives one verdict per case:

| Level | Question it answers |
|---|---|
| **L0 contract** | Right columns, valid JSON shapes, formatting rules. |
| **L1 evidence** | Do the cited ids exist, are they dated on or before `as_of`, and do they belong to the case? Does the trace show the tool calls that retrieved them? |
| **L2 re-computation** | Re-derive pooled metrics, numbers quoted in text, credit and comparison claims, limits and unit values from the raw rows. |
| **L3 decision** | Do allocations plus unallocated equal the budget? Are caps, ad limits, eligibility and secondary gates respected? |
| **L4 regression** | Do the 37 sample plans match exactly? |

Result on the submitted file: **500 PASS, 0 WARN, 0 FAIL**, and 37/37 on L4. The usage report lists models, calls, tokens and cost for the run that produced the file.

---

## 9. Testing

```bash
python -m pytest code -q
```

335 tests, about 16 seconds, no network and no key required. They cover the allocator, limits, metrics, comparisons, spec parsing, output validation, the LLM client (with fakes), the narrative validator, the runner and the evaluator, plus the 37/37 sample regression. Run them after every change to the engine.

---

## 10. Results, cost and known limitations

| Item | Value |
|---|---|
| Requests in the run | 500 |
| Model calls | 331 (gpt-oss-120b: 90, gpt-oss-20b: 241), 1,106 served from cache |
| Tokens | 457,186 in / 96,194 out = 553,380 (about 1,107 per request) |
| Estimated cost | $0.00 (free tier) |
| Cases with LLM-written text | 267 of 500 |

Limitations, stated plainly:

- **224 cases use template text by choice** (families `ALLOCATE`, `CAPACITY`, `SINGLE_BLOCK`), and **9 more** (7 `CREDIT_EDIT`, 2 `PLACEMENT_REVIEW`) got no accepted LLM answer before the free-tier quota and deadline cut-off. Their numbers come from the same code as every other case. Only the prose is a deterministic template.
- **Image and video descriptions were skipped.** The vision route was unavailable (Groq returned 403 for the vision model, Mistral 402). Creative text therefore relies on the copy and the video segment metrics in the fact pack, not on a model looking at the pixels.
- The free-tier daily token quota is the practical throughput limit for LLM text.

---

## 11. Reproducibility and nondeterminism

- Allocations, metrics, evidence ids and comparison numbers are **deterministic**. They are the same with or without the model.
- One exception: a creative tie-break between equally scored ads can be decided by the model. In a no-key run of the final code, 499 of 500 rows match the submitted file on allocations, metrics and evidence. The one difference is such a tie-break.
- **Model text is not reproducible** across providers or days. Replies are cached by prompt in `code/cache/llm.sqlite`, so a rerun with the same cache gives the same file. The cache is not shipped, so a clean checkout produces the same numbers but template text for the LLM families unless you provide a key and rerun.

---

## 12. Security and what stays out of version control

- No key is stored in code, traces, logs or archives. Only `code/.env.example` (names, no values) is shipped.
- `.gitignore` excludes `code/.env`, `code/cache/`, `code/traces/`, `log.txt`, `output.csv`, `*.zip`, `agent-trace/`, `submission-stage/`, `docs/`, `__pycache__/` and `.pytest_cache/`.
- `dataset/` is never edited. The submitted `output.csv` is never hand-edited or post-processed: if a check fails, the code is fixed and the run repeated.
- Data layer connections are read-only (`?mode=ro`).

---

## 13. Submission packaging

The challenge needs three files at the repository root: `code.zip`, `output.csv` and `chat_transcript.zip`. See [`SUBMISSION.md`](./SUBMISSION.md) for the exact rules. In short:

- `code.zip` is a fresh archive of the **contents** of `code/` (so `evaluation/evaluation.md` and `evaluation/usage_report.md` sit at those paths), excluding virtual environments, caches, `.env`, `.git` and the dataset, with no nested ZIP. Extract it to a clean directory and check that the README, entry point and requirements are there before uploading.
- `output.csv` is the file generated by the full run.
- `chat_transcript.zip` holds `log.txt` and `agent-trace.zip` at its root.

Upload from the [challenge page](https://www.hackerrank.com/contests/hackerrank-orchestrate-december26/challenges/are-the-campaigns-working) or with Orchestrate MCP. Review the file list and warnings before confirming final submission.

---

## 14. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `no API key set` / `Use --no-llm` | No key in `code/.env`. Add one, or run with `--no-llm`. |
| `N of 500 cases are pending ... Nothing was written` | A provider quota or network stop. Rerun the same command later (progress is kept), or add `--finalize` to finish with template text. |
| HTTP 429 | Free-tier rate limit. The client retries, then moves to the next provider. Lower `LLM_WORKERS` (default 2). |
| HTTP 403 on the vision model | Provider blocks the vision route. Image and video descriptions are skipped, and the run continues. |
| `unknown case ids` | A id passed to `--cases` is not in `marketing_requests.csv`. |
| Evaluator reports FAIL | Open `code/evaluation/evaluation.md`, find the case and the failing level, fix the engine and rerun. Do not edit the CSV. |
