# Evaluation harness

Runs the evaluation and generates the report tables from raw run files. Model files, the chat template, the
vendor guide and benchmark datasets are **never** in this repo: they are found
through environment variables and `$TERMINUS_EVAL_HOME` (default
`~/terminus-eval`, which must be outside the repo).

## What is where

| Path | Contents |
|---|---|
| `items_src/*.py` | Custom items, one module per suite (edit these, not the jsonl) |
| `items/*.jsonl`, `items/REVIEW.md` | Built items, human review file |
| `items/MANIFEST.sha256` | Frozen item hashes (+ the Bangla fixture hash). A changed item runs as draft and is never counted |
| `config/*.yaml` | Models, modes (sampling), suites (max tokens), run settings (spend cap, port) |
| `rubrics/*.md` | Rubrics for model-graded metrics |
| `scripts/serve.sh` | WSL: verify GGUF sha256, launch llama-server, write a launch manifest |
| `scripts/quant_perf.sh` | WSL: llama-bench, VRAM by context size, perplexity and Q4-vs-Q8 KLD |
| `t1eval/` | Harness (`python -m t1eval ...`) |
| `report/` | Generated `tables.md` + `data.json` (written by `python -m t1eval report`, not committed) |
| `$TERMINUS_EVAL_HOME/runs/<run_id>/` | Raw records, one JSON line per generation, plus run and server manifests |
| `$TERMINUS_EVAL_HOME/contexts/` | Production retrieval results, cached once per item |
| `$TERMINUS_EVAL_HOME/datasets/` | TruthfulQA, FLORES-200 (with `source.json`: revision, license) |
| `$TERMINUS_EVAL_HOME/grading/`, `keys/` | Blind packets, grades, and the label keys (kept apart) |

## Setup

1. WSL Ubuntu with llama.cpp at the pinned commit (`5fdfa628…`, b10829), built
   twice: `build-cuda` (`-DGGML_CUDA=ON`) and `build` (CPU).
2. `~/models/terminus.env` in WSL defines, per variant `<V>` (Q4, Q8, …):
   `TERMINUS_<V>_GGUF`, `TERMINUS_<V>_TEMPLATE`, `TERMINUS_<V>_SHA256`.
   A new build (e.g. ternary) is a new env block plus a block in
   `config/models.yaml`. No code change.
3. Python 3.12+ with the Bulletin backend's dependencies (no extra packages).
   Set `BULLETIN_REPO` to a Bulletin checkout with the integration code from
   `../integration/` applied, and `PYTHONUTF8=1` on Windows.
4. The OpenRouter key is read from the backend's existing `.env`. Requests
   carry `provider.data_collection = "deny"`.

## Run

All commands from this folder (`harness/`):

```
python -m t1eval build-items          # items/*.jsonl + REVIEW.md
python -m t1eval freeze               # only after the items are approved
python -m t1eval contexts --institution <uuid>   # production retrieval, embeddings only
python -m t1eval run --run-id <id> --models terminus_q8,terminus_q4 --modes precise,reasoning
python -m t1eval run --run-id <id> --models qwen37flash --modes precise,reasoning --allow-paid
python -m t1eval summary <id>
python -m t1eval tools-build          # items/tool_use.jsonl + REVIEW_tool_use.md
python -m t1eval tools-run --run-id <id> --models terminus_q8,terminus_q4 --modes precise,reasoning
```

`tool_use` items are multi-turn episodes (the model calls tools, gets canned results and
answers), so they run through `tools-run`, not `run`.

Runs are resumable: rerunning the same command skips finished items. A
crashed llama-server is restarted (max 3 per model/mode) and logged to
`runs/<id>/incidents.jsonl`. Paid runs stop at the spend cap in `run.yaml`.

Speed and memory (GPU otherwise idle; from WSL). `QP_Q4` / `QP_Q8` choose which variants
are measured as q4 / q8 (for example `QP_Q4=pq4 QP_Q8=pq8`):

```
bash scripts/quant_perf.sh bench <outdir>
bash scripts/quant_perf.sh vram  <outdir>
bash scripts/quant_perf.sh ppl   <outdir> <flores200_dataset/devtest>
python -m t1eval run --run-id <id> --models terminus_q4_cpu --modes precise --suites bulletin_rag --ids <20 ids>
```

Scoring and report:

```
python -m t1eval rescore <run_id> ...       # re-apply current scorers to stored answers
python -m t1eval packets <name> --runs <ids...> [--modes precise]
#   grade every (packet, label) into $TERMINUS_EVAL_HOME/grading/grades/<name>.jsonl
python -m t1eval unblind <name>
python -m t1eval human-csv <name> --runs <ids...>
python -m t1eval report --runs <ids...> --graded <name> --perf <perf dir>
python -m t1eval redact-check <files meant for the vendor>
```

## Rules the harness enforces

- Same messages for every model: retrieval runs once per item and is replayed.
  `rag` items use Bulletin's production answer prompt byte for byte (a test
  pins this).
- Items whose retrieval hits the production floor or clarification gate make no
  LLM call for any model. They are reported as gated, never credited.
- Temperature 0 in precise mode. Reasoning mode uses the vendor's sampling for
  both models.
- Only frozen items count. Model-graded verdicts are reported apart from
  programmatic scores. Latency excludes cache hits.
- Stats are stdlib only with fixed seeds: bootstrap 95% CI (10,000 resamples,
  seed 20261211), paired win/tie/loss, exact McNemar.

Tests: `python -m pytest tests` (no network, no GPU; needs `BULLETIN_REPO`).
