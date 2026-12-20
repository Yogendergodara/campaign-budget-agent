# HackerRank Orchestrate · December 2026

## Start here

1. Read the [problem statement](problem_statement.md) for the task. Use the published [output contract](problem_statement.md#required-output) and [tool and evaluator requirements](problem_statement.md#what-you-need-to-build) when implementing or checking a run.
2. Put your implementation in `code/`. Check the [input list](problem_statement.md#files-provided) for the files needed for a scored run. Use the examples in the published problem statement for format questions before kickoff.
3. Keep the participant-facing kickoff inputs under `dataset/` intact. Generate `output.csv` at the repository root by running the solution through its API. If the generated CSV needs a correction, fix the solution and rerun it.

## Checks before calling a run complete

- Use `as_of` as the cutoff for historical evidence. Cite the records behind each claim and check the eligible markets, audiences, and channels.
- Check the client's primary metric, secondary limit, and remaining budget. Use completed comparisons available by the cutoff and check the cost and timing of any proposed test against the request.
- Generate one allocation record for each scored request. Check the header, case ID coverage, and JSON fields against the published output contract.
- In `code.zip`, include one evaluator verdict per scored case in `evaluation/evaluation.md`, the scored agent traces, and the full-run token and cost report in `evaluation/usage_report.md`.

## Development transcript

Use one append-only `log.txt` for the challenge. Create it beside the top-level `AGENTS.md` in the checkout where the participant is preparing the submission. If you work in a linked worktree or use subagents, append their entries to that same file and identify the worktree or parent agent in the entry. Write UTF-8 with LF line endings and preserve earlier entries.

When a coding session starts, append a session-start entry. Replace the placeholders with the actual timestamp and session details.

```text
## [ISO-8601 timestamp] SESSION START

tool=<coding harness>
model=<runtime model identifier>
Repo Root: <submission checkout>
Branch: <working branch>
Worktree: <worktree path or main>
Parent Agent: <parent agent, if any>
```

Append one entry for each user turn. Use these plain-text section labels in this order.

```text
## [ISO-8601 timestamp] <short title>

User Prompt:
<actual request with secrets and private data redacted>

Agent Response Summary:
<what you did and what you decided>

Actions:
- <relevant tool call, file change, outcome, or correction>

Context:
tool=<coding harness>
model=<runtime model identifier>
<relevant branch, worktree, parent agent, files, or open questions>
```

Use runtime or session metadata for the exact `tool=` and `model=` values when available. Record any unavailable field in a short note and leave its placeholder out. Label summaries, omissions, and redactions where they occur. Keep credentials and private data out of the transcript.

After the first development turn, open `log.txt` and confirm it contains a session-start entry and a dated entry for the actual turn. Check that the turn has all four plain-text section labels, contains real content, and has no remaining template placeholders.

## Submission

Follow [SUBMISSION.md](SUBMISSION.md) for local artifacts and uploads, and [agent_trace_instructions.md](agent_trace_instructions.md) to export finished coding sessions. Keep the log, staged traces, and generated submission files out of version control.

Participants can upload manually from the HackerRank challenge page or ask for MCP-assisted upload. Present both options when asked how to submit. MCP is optional for browser upload.

For upload slots, accepted formats, and deadlines, use the official December challenge page or the selected challenge's live Orchestrate MCP context. When asked where to submit, give the verified December challenge URL if available. If the URL or a deadline cannot be verified, say it is unavailable. Give a deadline with its timezone when the official source provides one.

---

## Solution build guide (project-specific, added for this solution)

The sections above are the challenge's own instructions and always take precedence. This section tells coding agents how to build this solution accurately and efficiently. The full design lives in [`docs/`](docs/00_README.md). Read it before writing code.

### Read first
1. [`docs/10_DATA_FINDINGS.md`](docs/10_DATA_FINDINGS.md): verified dataset facts and worked examples (use them as tests).
2. [`docs/04_ALGORITHMS.md`](docs/04_ALGORITHMS.md): every formula and allocation rule.
3. [`docs/02_LLD.md`](docs/02_LLD.md): module layout, signatures, output schema.
4. [`docs/09_TASK_TRACKER.md`](docs/09_TASK_TRACKER.md): pick the next open task and update its status when done.

### Accuracy rules (non-negotiable)
- **Numbers come from Python, never from the LLM.** The LLM parses questions and writes narrative from a fact pack. It may only use numbers and `source_id`s that the fact pack contains.
- **`as_of` is a hard filter in the repository layer.** Take the newest snapshot with `reported_on <= as_of`. Filter by `success_event` and by `secondary_metric` name.
- **Pending ≠ zero.** `count`/`numerator` NULL ⇒ JSON `null` + status `pending`, and never fund it. A measured zero ⇒ `0`.
- **Secondary limits are inclusive** (`<=` / `>=`). Pool deliveries by summing parts, never by averaging rates.
- **Fund only** eligible scopes (`eligible = 1`, cap > 0) with a confirmed primary (> 0 outcomes) and a confirmed secondary within the limit.
- **Allocation** = rank by objective (CPO asc, net-per-$ desc, outcomes-per-$ desc), then fill `min(budget left, scope cap left, binding ad limit)`. This matches 37/37 samples. Keep that regression green after every change.
- **Ad limits**: a row is visible only if `reported_on <= as_of` **and** `effective_on <= as_of`. The `effective_on` filter is required: it changes 51 scored cases. Among visible rows the newest wins. The `reason` text sets the kind: cap, "Signed indivisible booking" (all-or-nothing), finance terms (per-outcome value), test terms, creative rule. See `docs/04_ALGORITHMS.md` A5.
- **decision_metrics** lists every (ad, scope) delivered in `eligible = 1` scopes, including $0-cap ones (verified 37/37). Output values use `round(x, 2)`.
- Credit a creative element only when the A/B comparison changed **only** that element. Otherwise propose an isolating test.
- `unallocated_budget_usd` = budget − rollout allocations only. Test costs go in the proposed comparison, not here.

### Efficiency rules
- Load all SQLite files once, read-only (`?mode=ro`), into in-memory indexes. No per-case DB reconnects.
- Cache every LLM call (key = model + prompt + schema + prompt_version). Describe a media file only when a creative-related case needs it, and only once (keyed by file hash).
- **One LLM call per case** (narrative). Use regex before any LLM spec call. The spec fallback (< 10% of cases) may only fill unknown fields, and every value it returns must appear in the question or limit text.
- LLM = `openai` SDK + `base_url`: Gemini free tier, Groq/Mistral fallback. Keys `GEMINI_LLM_API_KEY` / `GROQ_LLM_API_KEY` / `MINISTRAL_LLM_API_KEY` in `code/.env`; the chosen route is `LLM_TEXT_*` / `LLM_VISION_*`, and a 429 moves the call to the next fallback. The LLM writes text and breaks ties between equally scored ads. It never changes a number. Structured output via `response_format` json_schema, falling back to json_object + pydantic validation. No prompt caching and no Batches API: our sqlite cache is the main saving.
- Run calls with `LLM_WORKERS` threads (default 2, free-tier limits). The SDK's `max_retries` handles 429.
- Keep it small: 12 modules, 4 runtime packages + pytest (see `docs/02_LLD.md`, `docs/06_TECH_STACK.md`). No ORM, agent framework, vector store or extra databases.

### Workflow rules
- Never edit `dataset/`. Never hand-edit or post-process `output.csv`. Fix code and rerun.
- Before calling any change done: `pytest code/tests -q` (37/37 regression) plus `python code/evaluation/main.py` on the affected cases.
- Every case writes a trace to `code/traces/<case_id>.json` (tool calls, candidates, caps, allocation steps, LLM usage).
- Keep secrets out of code, traces, logs and zips. Ship only `.env.example`.
- Keep `log.txt` updated per the Development transcript section above.
