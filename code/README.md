# Campaign budget agent (HackerRank Orchestrate, December 2026)

For each scored request the agent recommends how to split the budget across ads, with the metrics, evidence ids,
A/B comparison results and a short rationale. Python computes every number and decision. An LLM only writes the text
(rationale, comparison findings, creative reasons) and breaks ties between equally scored creatives.

## Setup

Python 3.11. Extract this archive into `code/` of a checkout that has the kickoff `dataset/` next to it
(`<repo>/code/main.py`, `<repo>/dataset/`). Run every command from `<repo>`.

```bash
pip install -r code/requirements.txt
cp code/.env.example code/.env      # then fill in the key values; the file lists the variable names
```

The names are `GROQ_LLM_API_KEY` (text, used for the submitted run) and `MINISTRAL_LLM_API_KEY` (optional fallback,
unused in the final run: its chat endpoint returned 402). `GEMINI_LLM_API_KEY` is also supported. No key is shipped.

## Reproduce `output.csv`

```bash
python code/main.py --template-for ALLOCATE,CAPACITY,SINGLE_BLOCK --finalize
```

This is the command of the final run, and it writes `output.csv` at the repo root (500 rows). Two things to know:

- The command needs at least one key in `code/.env`. The submitted text was produced by repeating
  `python code/main.py --cases <ids>` (resume) until the Groq free-tier quota stopped it, then this command.
  `--finalize` gives the template text to any case that has no finished LLM answer. The answers are kept in `code/cache/`
  (not shipped), so on a clean checkout this command writes the same allocations and metrics but template text for the
  LLM families.
- Without a key, `python code/main.py --no-llm` writes the template text for all cases. Checked from the extracted
  `code.zip`: 499 of 500 rows have the same allocations, metrics and evidence as the submitted file (the one difference is a
  creative tie-break that the model decided).
- To get LLM text, run `python code/main.py --template-for ALLOCATE,CAPACITY,SINGLE_BLOCK` (no `--finalize`) with a key.
  A daily quota stops it with "N cases are pending" and nothing is written. Run the same command again later:
  finished cases are kept. Add `--finalize` once to finish with the template for what is left.

Other options: `--cases case_01,case_02` and `--sample` (write to `code/cache/`, never to `output.csv`), `--out`, `--traces`,
`--list-models`. Tests: `python -m pytest code` (includes the 37/37 sample regression).

## Modules (`code/agent/`)

| Module | Role |
|---|---|
| `store.py` | Loads the 8 SQLite files and the request CSVs read-only. `as_of` is a hard filter: only rows reported and effective by it are visible. |
| `spec.py` | Parses the question into a `QuestionSpec`: family (10), allocation mode (greedy, single block, options), secondary-limit snapshot, shared cap, minimum confirmed outcomes, test ask. |
| `metrics.py` | Candidates per (ad, scope). Pools by summing outcomes, spend and counts. Never treats pending as zero. The gate (inclusive) enforces the secondary limit and minimum outcomes. |
| `limits.py` | Newest visible limit wins (`reported_on` and `effective_on` both on or before `as_of`). |
| `allocator.py` | Greedy allocator by primary metric with scope and ad caps. It also does single-block and booking-option plans, and logs the binding constraint per step. |
| `comparisons.py` | A/B analysis and test planner, described below. |
| `output.py` | Builds the 8 columns, compact JSON, validation of every row. |
| `factpack.py`, `narrative.py`, `assist.py`, `media.py`, `llm.py` | The LLM layer: compact fact pack, prompt and validator, tie-break and field fill, media descriptions, provider client. |
| `runner.py`, `tools.py` | Per-case pipeline, checkpoints and traces (`code/traces/<case>.json`: tool calls, facts, steps, narrative source, output row). |

## How comparison results are used

- **Pooling.** An arm's numbers are the sums over its deliveries (spend, outcomes, secondary numerator and denominator), then
  the rates are computed from the sums.
- **Isolation.** An arm holds only deliveries inside the control's scope (deliveries marked as refill are the out-of-scope
  ones). Two arms count as one change only if the ad catalog and the change text show a single changed element; "same master"
  comparisons are identified from the played video windows.
- **Credit rule.** A result is credited to a creative element only if the change is isolated and the treatment arm won.
  Otherwise the finding says no single element can be credited and a test is proposed. The narrative validator rejects
  text that credits an element when the pack does not.
- **Test planner.** A proposed test lists two arms, one varied element, a decision rule, and its cost and timing against the
  request (budget left after the allocation, outcomes needed per arm). It is marked as not affordable or too late when it
  does not fit.

## Evaluator (`code/evaluation/`)

```bash
python code/evaluation/main.py        # writes code/evaluation/evaluation.md, one verdict per scored case
python code/evaluation/usage_report.py  # writes code/evaluation/usage_report.md from code/cache/usage.jsonl
```

It judges `output.csv` independently of the engine (it only reuses the data loader) at five levels:
L0 contract (columns, JSON shapes, formatting), L1 evidence (cited ids exist, are dated by `as_of`, belong to the case),
L2 re-computation (pooled metrics, text numbers, credit and comparison claims, limits and unit values re-derived from the raw
rows), L3 decision (budget sums, caps, limits and gates), L4 regression on the 37 samples. The submitted file has 500 PASS, 0 WARN, 0 FAIL,
and 37/37 on L4.

## Nondeterminism, cost, limits

- The LLM writes text only. Allocations, metrics, evidence ids and comparison numbers are deterministic Python and are the
  same with or without the model (the one exception is a creative tie-break by the model, a few cases).
- Model text is not reproducible across providers or days. Replies are cached by prompt, so a rerun with the same cache gives the
  same file.
- Cost: Groq free tier, $0.00. The submitted run used about 553K tokens (gpt-oss-120b about 154K, gpt-oss-20b about 400K), see
  `evaluation/usage_report.md`. The free-tier daily token quota did not allow an LLM answer for every case before the
  deadline, so these got the deterministic template text (template v2: it answers the question first, then the rules, the
  allocation with its binding constraints, why the others were not funded, why money stays unallocated, and the comparison):
  ALLOCATE, CAPACITY and SINGLE_BLOCK (224 cases, chosen) and 9 cases without an accepted LLM answer (7 CREDIT_EDIT, 2
  PLACEMENT_REVIEW). The other 267 cases have LLM-written text that passed the validator. The report lists the split per family.
- Media: the vision route was unavailable (Groq 403 on the vision model, Mistral 402), so image and video descriptions were skipped.
  Creative text then uses the segment and copy references in the fact pack. A Groq 403 that is a network block leaves the
  case pending and retries later; it does not disable the provider.
