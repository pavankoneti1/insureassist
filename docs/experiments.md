# Phase 5 experiments: what changed the results

All numbers come from `evals/results/` (one JSON per run, with the git SHA). The golden set has
50 questions on two policies (Bajaj Health Ensure, Mee Kosam): 30 factual, 10 tricky,
10 should-refuse. Reproduce a row with `python -m evals.run_evals --label <name> [options]`,
and print a table with `python -m evals.compare <labels>`.

## 1. Search quality (40 answerable questions, no language model involved)

| Run | Chunk size | Top-k | Reranker | Hit rate | MRR |
|---|---|---|---|---|---|
| baseline | 400 | 5 | on | 1.00 | 0.90 |
| no reranker | 400 | 5 | off | 0.97 | 0.80 |
| top-k 3 | 400 | 3 | on | 0.95 | 0.89 |
| top-k 8 | 400 | 8 | on | 1.00 | 0.90 |
| chunk 800 | 800 | 5 | on | 0.93 | 0.75 |

- **Hit rate**: share of questions where a retrieved chunk is on the page that holds the answer.
- **MRR**: average of 1 / (position of that chunk); 1.0 means it is always first.

## 2. Answer quality (full runs: answer plus judge model)

| Run | Errors | Faithfulness | Relevancy | Refusal accuracy | False refusals |
|---|---|---|---|---|---|
| baseline | 1 | 1.00 | 1.00 | 0.90 | 0.00 |
| no reranker | 0 | 1.00 | 1.00 | 1.00 | 0.05 |
| top-k 3 | 1 | 1.00 | 1.00 | 1.00 | 0.10 |
| top-k 8 | 2 | 1.00 | 1.00 | 1.00 | 0.00 |
| chunk 800 | - | - | - | - | - |

The chunk-800 answer run stopped when both providers hit their daily limit (1 question
scored), so its row is empty rather than misleading. Errors are questions whose reply was cut
off by the provider; they are left out of the averages.

## What the numbers say

- **Best configuration: chunk 400, top-k 5, reranker on** (the baseline). Top-k 8 ties it on
  search quality but sends more text to the model for no gain.
- **The reranker is the biggest lever for ranking**: MRR 0.90 with it, 0.80 without. Without
  it, the right chunk is still usually found but sits lower in the list.
- **Top-k 3 loses the right chunk** for some questions (hit rate 0.95), and it has the
  highest false-refusal rate (0.10): when the answer was not among the three, the bot said it
  could not find it.
- **Chunk 800 is clearly worse** (hit 0.93, MRR 0.75). Hypothesis, not tested: an 800-token
  chunk mixes several clauses (for example many waiting periods), which blurs both searches,
  and the reranker model reads at most 512 tokens, so the end of a long chunk is never seen.
- **Faithfulness and relevancy do not separate the runs** (all 1.00). Either the answers are
  good, or this judge is too lenient, or the 50 questions are too easy. Treat these two
  columns as a smoke test until the set has harder questions or a second judge (Ragas, v2).

## Limits to keep in mind

- Two policies and 50 questions: a difference of one question moves a rate by 2 to 3 points.
- Refusal rows move between runs (0.90 to 1.00) because the model's answers vary a little;
  10 refusal questions are too few to rank configurations.
- Answer-quality runs use the same model for answering and judging, which flatters the scores.

## CI retrieval gate

`.github/workflows/rag-eval.yml` runs on pull requests that touch search code (`app/rag/`,
`app/ingestion/`, `evals/`). It builds an invented 6-page sample policy (the real insurer PDFs
are not in git), chunks it into a throwaway Postgres, and asks 20 questions through search only.
No language model, no keys, no quota.

It fails if hit rate or MRR falls more than 0.05 below `evals/ci/baseline.json`. Baseline is 1.00
for both, so the gate catches breakage, not small improvements. After an intended change, refresh
the baseline with `python -m evals.ci_gate --update-baseline` and commit it.
Faithfulness is not gated: it needs an LLM judge, so it stays a manual run.
