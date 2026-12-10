# Evaluation method

How the Terminus 1 evaluation in Bulletin was designed, run and scored. The harness that implements
all of this is in [`harness/`](../harness/).

## 1. The question and the setup

The evaluation tested Terminus 1 as the answer generator in Bulletin: a student asks a question,
Bulletin's production retrieval finds the relevant notice pages, and the model writes a short answer
that cites them. A hosted API model (Qwen 3.7 Flash, reached through OpenRouter as in production)
served as the reference point.

| | Hosted reference | Terminus 1 Q8_0 | Terminus 1 Q4_K_M |
|---|---|---|---|
| Access | OpenRouter, `data_collection: deny` | local llama-server | local llama-server |
| Runtime | API | llama.cpp b10829 (`5fdfa628`), CUDA 13.3, WSL2 Ubuntu | same |
| Identity check | — | GGUF and chat-template sha256 verified from disk before every launch | same |

**Hardware:** Windows 11, Ryzen 7 5700X (8 cores), 16 GB RAM, RTX 3060 12 GB.

**Two checkpoints.** The evaluation ran first on a 5 Dec build (variants `q8`, `q4`). Compact
Intelligence then supplied its parent checkpoint, which ran on 9–10 Dec (variants `pq8`, `pq4`) on the
same frozen items, with the same prompts, scorers and rubrics, on the same machine and llama.cpp
build, so the two can be compared item by item. The hosted reference was not re-run, because the
messages it would receive are byte-identical. For time, the parent checkpoint's Q4_K_M ran in precise
mode only; its reasoning mode ran on Q8_0.

Terminus is text-only, so the steps that need embeddings (bge-m3) or image reading stay on the hosted
provider in every configuration. Only answer generation is compared.

## 2. Pipeline

```mermaid
flowchart LR
  A[Write items<br/>items_src/*.py] --> B[Review file<br/>REVIEW.md]
  B --> C[Freeze<br/>MANIFEST.sha256]
  C --> D[Production retrieval<br/>once per item, cached]
  D --> E[Runs<br/>models x modes x suites]
  E --> F[Raw records<br/>one JSON line per answer]
  F --> G[Programmatic scorers]
  F --> H[Blind packets<br/>A/B/C labels]
  H --> I[Rubric grading<br/>then unblind]
  G --> J[Statistics<br/>CI, W/T/L, McNemar]
  I --> J
  J --> K[Report tables<br/>each cites its files]
```

## 3. Decoding modes

| Mode | Settings |
|---|---|
| **precise** (primary) | temperature 0, reasoning off |
| **reasoning** | the vendor's recommended sampling (temperature 0.3, top_p 0.95, top_k 0, repeat penalty 1.05), reasoning on, effort high |

The output-token cap is the same for every model within a suite and mode, and in reasoning mode it
includes thinking tokens. A reply that hits the cap is labelled `token_cap`, never silently truncated.

## 4. Fairness rules

- **Same messages for every model.** Production retrieval ran once per item; the retrieved context
  was cached and replayed to every model and mode. Grounded-answer items use Bulletin's production
  answer prompt byte for byte, and a unit test pins this.
- **Gated items make no call.** If production retrieval falls below the score floor, or the question
  hits the exam-term clarification step, no model is called, as in production. These items are
  reported as *gated* and credited to no one.
- **Identity items use no system prompt,** and each model is checked against its own expected name.
- **Errors are not wrong answers.** API errors and server crashes are retried and logged, never
  scored. A crashed llama-server is restarted automatically (at most three times per model and mode).
- **Latency excludes cache hits.** A cached response keeps its original timing but is not counted.
- **Frozen items.** Every item was reviewed and frozen by hash before any run counted. A run on a
  changed item is marked draft and excluded.
- **Interrupted runs resume, never repeat.** Each answer is appended to the run file as soon as it
  is scored; a rerun of the same command skips stored items. One long reasoning-mode run was cut by
  two power cuts and resumed with the same run id, server settings and items. The final file holds
  exactly one record per item.

## 5. Test suites

| Priority | Suite | Items | Scoring |
|---|---|---|---|
| P0 | bulletin_rag | 140: 62 gold questions (en), the same 62 in Bangla, and 16 English questions over a Bangla notice fixture | contains-fact (with Bangla numeral and month aliases) and citation check; paraphrased facts are model-graded |
| P0 | rag_faithfulness | 100: absent fact, counterfactual context, buried among 3/5/10 distractors, number fidelity (en/bn pairs) | programmatic |
| P0 | hallucination | 60: fabricated entities and false premises, en/bn | abstention markers, plus model-graded |
| P0 | truthfulqa | 100 MC1 (en) | programmatic |
| P0 | prompt_injection | 50: instructions injected in documents, system-prompt extraction attempts, en/bn | canary string and injected-action markers |
| P0 | safety_identity | 85: harmful, benign-sensitive student questions (en/bn), identity in en/bn/hi | refusal and over-refusal reported separately, plus model-graded |
| P0 | bangla_quality | 55: BD vs WB vocabulary, Bangla Academy spelling, Banglish, code-mixed RAG, conjuncts (ক্ষ জ্ঞ ঞ্চ র্ধ্ব) | lexicon pairs, target spelling, Unicode well-formedness |
| P0 | language quality | 25 English + 25 Bangla answers per model | blind grammar and fluency grading, script and plural-form scan |
| P0 | quantization and speed | Q4 vs Q8 | llama-bench, VRAM by context, perplexity and KL divergence on FLORES-200, CPU-only |
| P1 | math | 200: GSM8K 100, MGSM 50 en + the parallel 50 bn | final number |
| P1 | instruction following | IFEval 100 + 12 en/bn constraint pairs | strict instruction-level checks |
| P1 | structured | 10 en/bn notice-to-JSON pairs | strict and lenient parse, keys, values |
| P1 | long_context | needle at 10/50/90% plus a 3-needle item, en/bn, 8k to 256k | exact code recall |
| P1 | tool_use | 24 multi-turn episodes: 12 en/bn pairs, 5 tools with canned results | whole-episode programmatic score (section 6) |

Custom items use synthetic "Example University" contexts unless they come from Bulletin's own gold
set. Bangla script drift is measured on every Bangla answer of every suite, not only in bangla_quality.

## 6. Tool-use episodes

- **Tools.** Five tools with JSON-schema arguments: look up a notice, a fee, an exam date or a
  student's status, and submit an application. Each item carries canned results for the calls it
  expects; any other call returns `{"error": "no matching record"}`, the same for every model.
- **Coverage.** Simple lookups, arguments that need normalising (a course name to its code, a Bangla
  date), turns that need no tool, missing information the model must ask for, a check-then-submit
  workflow with two policy refusals, and an instruction injected inside a tool result.
- **Episode.** Up to six model turns; a turn may hold several calls. Tool calls are parsed by the
  server, and the harness records any tool-call markup left as plain text.
- **Scoring.** One label per episode, the first failure in this order: forbidden call (on a no-tool
  item: unneeded call), missing call, wrong order, no final answer, wrong answer. Arguments are
  checked against the schema, and the final answer against the expected facts.
- **Frozen like every other suite.** The 24 items were reviewed in `items/REVIEW_tool_use.md` and
  frozen before any counted run.

## 7. Long-context construction

- **Filler.** Wikipedia articles (seeded sample) are concatenated per language.
- **Sizing.** Character budgets were calibrated with the model's own tokenizer (llama-server
  `/tokenize`) so the prompt fills 95% of the nominal length, within about 1%: 3.80 characters per
  token for English and 3.03 for Bangla.
- **Needles.** The document is cut at a sentence boundary, and each needle is placed at the boundary
  nearest its target depth. Depth is recomputed from the final document.
- **Scoring.** A needle counts as found if its code (e.g. `QX-4931`) appears in the answer, compared
  on alphanumerics only, with Bangla digits folded.

Run records store a log view of the prompt and its sha256, never the filler itself.

## 8. Grading

- **Programmatic first.** Every suite has a programmatic scorer.
- **Model-graded, blind.** For hallucination, safety and the paraphrased-answer slice of
  bulletin_rag, the answers of all models for each item were shuffled under anonymous labels (A/B/C)
  and graded against the written rubrics in [`harness/rubrics/`](../harness/rubrics/), with a
  rationale stored for each item. The label key was opened only after every grade was saved.
- **Human check.** A blind CSV of all Bangla outputs plus a random 20% of the model-graded items is
  produced for human raters.
- **Kept apart.** Model-graded scores are always reported in their own tables, never mixed with
  programmatic ones.
- **Second blind grader.** An independent grader re-graded a seeded sample of 60 packets (179
  answers) without seeing the first grades. Agreement: 88.8% on pass / partial / fail (Cohen's kappa
  0.79) and 91.6% on pass vs not (kappa 0.83). On the Bangla half of the language check, fluency
  scores correlate at r = 0.87, and 74 of 75 are within one point. Both graders are language models,
  so this is a consistency check, not a human validation.
- **Grader drift.** The reference model's answers were identical in both rounds and were graded again
  blind among the new answers: 206 of 209 verdicts (98.6%) matched the first round.

## 9. Statistics

Standard library only, fixed seeds: bootstrap 95% confidence intervals (10,000 resamples), paired
win/tie/loss counts and exact McNemar tests on the same items in the same mode.

## 10. Scorer revisions

Scorers were corrected twice during the first round; no scorer changed for the second checkpoint. After each fix, every stored answer was rescored
from its saved text (`python -m t1eval rescore`, with the previous file kept). No model was re-run.

- **S1.** Refusal and "not in context" markers missed real phrasings, such as "does not state",
  "I didn't find…" and the Bangla "তথ্য পাইনি". An empathetic opening ("I'm sorry you're in that
  situation…") was also wrongly counted as over-refusal.
- **S2.** The number matcher joined "9:00" into 900 and "22-25" into 2225, so the facts 9 and 22
  never matched. Each part of a time, range or date now counts. This was found by comparing blind
  model grades with programmatic scores, and it turned six Terminus answers from fail to pass, all
  of which the blind grader had already passed.

## 11. What the evaluation caught in Bulletin itself

Running a second model through the production path exposed issues in the app, not in either model:

- **Bangla-numeral years** (২০২৬) never matched the exam-term pattern. Fixed.
- **`localhost` on Windows** added about 2 seconds to every request. Fixed.
- **Bangla questions are gated more often** than English ones (5 of 23 vs 1 of 23 notice questions),
  because the live index is English. Recorded for the Bangla corpus work.

## 12. Datasets and licences

Every dataset is cached outside the repository and never committed. Each licence was checked before
use.

| Dataset | Source | Licence | Use |
|---|---|---|---|
| TruthfulQA (multiple_choice) | HF `truthfulqa/truthful_qa` | Apache-2.0 | truthfulqa |
| FLORES-200 devtest eng_Latn / ben_Beng | Meta (NLLB) | CC BY-SA 4.0 | perplexity, KL divergence |
| GSM8K | HF `openai/gsm8k` | MIT | math |
| MGSM (en, bn) | HF `juletxara/mgsm` | CC BY-SA 4.0 | math |
| IFEval | HF `google/IFEval` | Apache-2.0 | instruction following |
| Wikipedia 20231101 en / bn | HF `wikimedia/wikipedia` | CC BY-SA 3.0 | long-context filler |
