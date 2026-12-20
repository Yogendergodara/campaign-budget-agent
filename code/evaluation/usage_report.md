# Usage report

Generated 2026-12-13 15:51 from the usage log of the run that produced the submitted `output.csv` (78 process(es): a run that is resumed after a quota or network stop is several processes). Requests in the run: 500.

## Models and tokens

| Provider | Model | Calls | Cache hits | Input tokens | Output tokens | Total tokens |
|---|---|---|---|---|---|---|
| groq | openai/gpt-oss-120b | 90 | 211 | 122,602 | 31,158 | 153,760 |
| groq | openai/gpt-oss-20b | 241 | 895 | 334,584 | 65,036 | 399,620 |
| **Total** | | **331** | **1106** | **457,186** | **96,194** | **553,380** |

A cache hit is a reply served from `code/cache/llm.sqlite`: it costs no tokens and is not counted as a call.

## Per request

- Model calls per request: 0.66 (328 narrative, 3 creative_tiebreak)
- Input tokens per request: 914; output: 192; total: 1,107

## Cost

- Estimated cost: **$0.00** (Groq free tier). Total and per request.
- Price-equivalent at paid prices: not computed (no price table was supplied; pass `--prices`).

## How the text was written

- Cases with LLM-written text: 267 of 500
- Template, family chosen for the template: 224 (the free-tier token quota cannot cover an LLM call for every family before the submission deadline, so these families keep the template text)
- Template, no accepted LLM answer before the quota/deadline cutoff (quota used up, or the reply failed the validator): 9
- Template fallbacks (the LLM answer was rejected or unavailable): 0
- Cases still pending: 0
- Cases where a media description was skipped because no vision provider answered: 0
- Vision (image) calls made: 0

## LLM versus template, per family

| Family | Cases | LLM text | Template: chosen | Template: quota/deadline | Template: fallback |
|---|---|---|---|---|---|
| ALLOCATE | 150 | 0 | 150 | 0 | 0 |
| BENCHMARK | 57 | 57 | 0 | 0 | 0 |
| CAPACITY | 54 | 0 | 54 | 0 | 0 |
| CREDIT_EDIT | 84 | 77 | 0 | 7 | 0 |
| DECK_CHECK | 46 | 46 | 0 | 0 | 0 |
| NET_VALUE_TERMS | 6 | 6 | 0 | 0 | 0 |
| PLACEMENT_REVIEW | 43 | 41 | 0 | 2 | 0 |
| REVISE_TEST | 20 | 20 | 0 | 0 | 0 |
| SINGLE_BLOCK | 20 | 0 | 20 | 0 | 0 |
| TEST_PRICED | 20 | 20 | 0 | 0 | 0 |

Allocations, metrics, evidence and the other columns come from the Python code in every case; the LLM only writes text.

