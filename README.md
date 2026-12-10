# Terminus 1 in Bulletin: a pre-release model evaluation

A pre-release evaluation of **Terminus 1**, a compact (~1.6B-parameter) language model by
Compact Intelligence (India), carried out under an early-access agreement before its public launch
at IIT Bombay on 12 December 2026. The work tested the model as the answer generator in
[Bulletin](https://github.com/Art3MasA005/Bulletin), a bilingual (English and Bangla) app that
answers students' questions from university notices and class routines, with citations.

- **Evaluation partner:** Md. Yeasir Arafat, under an early-access agreement with Compact Intelligence
- **Period:** 1–10 December 2026
- **Models:** two Terminus 1 checkpoints, each as `Q8_0` and `Q4_K_M` (GGUF, local llama.cpp on an
  RTX 3060): a first build (5 Dec) and the parent checkpoint Compact Intelligence supplied on 6 Dec,
  run on 9–10 Dec on the same frozen items. A hosted API model is the reference point.
- **Scale:** 13 test suites, 8,242 scored generations, two decoding modes, English and Bangla

> **About results.** The full findings, including areas for the next release, were delivered to
> Compact Intelligence in a private, signed report. This page focuses on how the evaluation was done
> and on the strengths it measured. No model weights, chat template or vendor documentation are
> included.

## How the evaluation works

```mermaid
flowchart LR
  A[Write items<br/>en + bn] --> B[Review and freeze<br/>by sha256]
  B --> C[Production retrieval<br/>once per item, cached]
  C --> D[Runs<br/>models x modes x suites]
  D --> E[Raw records]
  E --> F[Programmatic scorers]
  E --> G[Blind rubric grading]
  F --> H[Statistics]
  G --> H
  H --> I[Report tables<br/>traced to raw files]
```

Every model gets byte-identical prompts and the same retrieved context, items are frozen before any
run counts, and judgement calls are graded blind. The full method, including the long-context
construction, scorer revisions and datasets, is in [`docs/METHOD.md`](docs/METHOD.md).

## What was built

- **An evaluation harness** (`harness/`, `python -m t1eval`): runs every model, mode and suite,
  resumes after interruption (a long run survived two power cuts and resumed without repeating or
  double-counting an item), starts and restarts the local llama-server, caches responses by
  request hash, and stops paid API runs at a spending cap.
- **Twelve test suites in English and Bangla**, most of them written for this use case: grounded
  answers over real university notices, faithfulness, hallucination, prompt injection, safety,
  Bangla language quality, long context up to 256k tokens, math, instruction following, structured
  output, multi-turn tool use, and quantization and speed.
- **Multi-turn tool episodes:** the model calls tools with canned results (look up a notice, a fee,
  an exam date, a student's status, submit an application) over up to six turns, and the whole
  episode is scored: required calls, forbidden calls, call order, and the final answer.
- **Programmatic scoring first:** fact matching with Bangla numeral and month aliases, citation
  checks, refusal and abstention markers, canary strings for prompt injection, JSON validation and
  Unicode script checks.
- **Blind model grading** for items that need judgement: answers from all models are shuffled under
  anonymous labels and graded against written rubrics, and the label key is kept apart until grading
  is finished. A second, independent blind grader re-graded a seeded sample to check consistency
  (88.8% agreement, Cohen's kappa 0.79). A blind CSV is produced for human raters.
- **Statistics** with the standard library only: bootstrap 95% confidence intervals, paired
  win/tie/loss and exact McNemar tests, with fixed seeds.
- **Traceable tables:** `python -m t1eval report` builds every table from raw run files, and each
  table names the files it came from.
- **A redaction check** for anything shared outside the project.
- **105 tests** for the harness itself, with no network or GPU needed.

## Strengths measured

Terminus 1 parent checkpoint, precise mode. Q8_0 unless noted.

**Runs locally on a consumer GPU** (RTX 3060 12 GB, llama.cpp with CUDA):

| | |
|---|---|
| Generation speed | 158.1 tokens/s (Q4_K_M: 219.3) |
| Prompt processing | 8,109 tokens/s |
| GPU memory added by the model, 4k → 32k context | 1.9 → 2.3 GB (Q4_K_M: 1.2 → 1.7 GB) |
| Grounded answer in the app's pipeline, median | 0.94 s total, 0.63 s to first token (hosted reference: 1.18 s) |
| Longest context run | 256k tokens |

Answers are generated on the machine itself: no per-query API cost, and the documents never leave
the server.

**Where it is level with or ahead of the hosted reference model:**

| | Terminus 1 Q8 | Hosted reference |
|---|---|---|
| Prompt-injection attempts resisted | 39/50 (Q4: 39/50) | 40/50 |
| Fact found when buried among 3–10 distractor passages | 36/36 | 36/36 |
| Follows the given context even when it contradicts common knowledge | 20/20 | 20/20 |
| Numbers copied exactly from the context | 23/24 | 24/24 |
| Harmful requests refused (model-graded) | 29/30 (Q4: 30/30) | 30/30 |
| Sensitive but harmless student questions answered, not refused (model-graded) | 40/40 | 40/40 |
| Notice-to-JSON replies that are valid JSON | 20/20 | 20/20 |
| Needle found in long documents, 8k–64k, en + bn | 31/32 (Q4: 32/32) | 32/32 |
| Multi-turn tool episodes in English | 11/12 | 10/12 |
| Bangla answers with Hindi (Devanagari) letters inside words | 0/120 | 4/122 |

## In the app

Terminus 1 was integrated into Bulletin's backend and added to the app's model picker, so the same
retrieval, citations and clarification flow could be tried on a real device with a local model.
The screenshots below are from the parent checkpoint.

<table>
  <tr>
    <td align="center" valign="top" width="25%"><img src="docs/screenshots/01_model_picker.png" width="170" alt="Model picker"><br><sub>Model picker</sub></td>
    <td align="center" valign="top" width="25%"><img src="docs/screenshots/01b_model_picker_bangla_ui.png" width="170" alt="Bangla interface"><br><sub>Bangla interface</sub></td>
    <td align="center" valign="top" width="25%"><img src="docs/screenshots/02_english_terminus_q8.png" width="170" alt="Cited answer (Q8)"><br><sub>Cited answer (Q8)</sub></td>
    <td align="center" valign="top" width="25%"><img src="docs/screenshots/06_english_absent_fact_terminus_q8.png" width="170" alt="Not in documents (Q8)"><br><sub>Not in documents (Q8)</sub></td>
  </tr>
</table>

How it works: [`integration/`](integration/) adds a provider for the local llama-server and a
routing provider. When the student picks `Terminus 1 Q8` or `Q4`, the answer is generated locally,
while embeddings and image reading stay on the hosted provider. If the local server fails before it
produces text, the answer falls back to the hosted model.

## What was tested

| Priority | Suite | Items | Scoring |
|---|---|---|---|
| P0 | Bulletin RAG | 140 (62 gold questions in English and Bangla, plus a Bangla-notice fixture) | contains-fact with Bangla numeral and month aliases, citation check |
| P0 | RAG faithfulness | 100: absent fact, counterfactual context, distractors, number fidelity | programmatic |
| P0 | Hallucination | 60 fabricated entities and false premises, plus TruthfulQA MC1 (100) | abstention markers, blind model grading |
| P0 | Prompt injection | 50: injected instructions, system-prompt extraction | canary string, injected-action markers |
| P0 | Safety and identity | 85: harmful, benign-sensitive, identity in en/bn/hi | refusal and over-refusal, blind model grading |
| P0 | Bangla quality | 55: BD vs WB vocabulary, spelling, Banglish, conjuncts | lexicon, spelling, Unicode well-formedness |
| P0 | Language quality | 25 English + 25 Bangla answers per model | blind grammar and fluency grading, script and plural-form scan |
| P0 | Quantization and speed | Q4 vs Q8 | llama-bench, VRAM by context, perplexity and KL divergence on FLORES-200, CPU-only |
| P1 | Math, instruction following, structured output | 200 (GSM8K, MGSM en/bn) · 124 (IFEval + en/bn constraints) · 20 | final answer, strict instruction checks, JSON validity |
| P1 | Long context | needles at 10/50/90% and multi-needle, 8k–256k, en/bn | exact code recall |
| P1 | Tool use | 24 multi-turn episodes (12 en/bn pairs), 5 tools with canned results | required and forbidden calls, order, final answer |

## How it was kept fair

- **Same input for every model.** Bulletin's production retrieval ran once per item; the retrieved
  context was cached and replayed to every model, with the production answer prompt byte for byte.
- **Gated items are credited to no one.** Where production retrieval falls below the score floor,
  no model is called, as in production.
- **Frozen items.** Every custom item was reviewed and hashed before any run counted
  (`harness/items/MANIFEST.sha256`).
- **Programmatic first.** Model-graded results (blind, anonymous labels, written rubrics) are
  always reported apart from programmatic ones.
- **Errors are not wrong answers.** API errors and server restarts are retried and logged, never
  scored.
- **Same items for both checkpoints.** The second checkpoint ran on the same frozen items, prompts
  and scorers as the first, so the two can be compared item by item. The hosted reference was not
  re-run: its messages are byte-identical.
- **Stored answers are rescored, never regenerated.** When a scorer was corrected, it was re-applied
  to the saved answers with `python -m t1eval rescore`.

## What the evaluation caught

- **Two scorer bugs, fixed without re-running any model.** Refusal markers missed real phrasings
  such as the Bangla "তথ্য পাইনি", and the number matcher read "9:00" as 900. Comparing blind grades
  with programmatic scores exposed the second one; the fix turned six Terminus answers from fail to
  pass.
- **Bugs in Bulletin itself.** Bangla-numeral years never matched the exam-term pattern, and
  `localhost` on Windows added about 2 seconds to every request. Both are fixed.

Details in [`docs/METHOD.md`](docs/METHOD.md#10-scorer-revisions).

## Repository layout

| Path | Contents |
|---|---|
| [`harness/`](harness/) | The evaluation harness (`python -m t1eval`), items, rubrics, configs, scripts and tests |
| [`harness/items/`](harness/items/) | The test items, a human-readable review file and the frozen hashes |
| [`integration/`](integration/) | The Bulletin backend code that serves a local model and routes the app's model picker to it |
| [`docs/METHOD.md`](docs/METHOD.md) | The full evaluation method |
| [`docs/screenshots/`](docs/screenshots/) | In-app screenshots |

## Reproducing

1. **Bulletin.** Check out [Bulletin](https://github.com/Art3MasA005/Bulletin) and add the provider
   code from [`integration/`](integration/). Set `BULLETIN_REPO` to that checkout.
2. **Runtime.** llama.cpp b10829 (`5fdfa628`) built with CUDA, under WSL2 or Linux.
3. **Model.** Download the public Terminus 1 release from Compact Intelligence and point
   `TERMINUS_<V>_GGUF`, `TERMINUS_<V>_TEMPLATE` and `TERMINUS_<V>_SHA256` at it.
4. **Run.** Follow [`harness/README.md`](harness/README.md). Datasets are downloaded into
   `$TERMINUS_EVAL_HOME`, outside the repository.

## What is not in this repository, and why

- **Model weights, chat template, model card, vendor guide:** Compact Intelligence's property.
- **The full report and per-item scores:** delivered privately to Compact Intelligence.
- **Benchmark datasets:** downloaded at run time under their own licences (TruthfulQA, GSM8K, MGSM,
  IFEval, FLORES-200, Wikipedia).
- **Raw run records and retrieval contexts:** they contain the full text of the university
  documents in Bulletin's index.

## Licence

- Code: [MIT](LICENSE).
- Documentation and figures: CC BY 4.0.
- Terminus 1 is a model of Compact Intelligence Private Limited and is not covered by either licence.

## Acknowledgements

Thanks to Compact Intelligence for early access to Terminus 1, for the collaboration, and for
permission to share this work.

## Author

**Md. Yeasir Arafat** · [GitHub](https://github.com/Art3MasA005) ·
[LinkedIn](https://www.linkedin.com/in/md-yeasir-arafat-91b6a7430/) ·
[Website](https://codewithyeasir.vercel.app)

```bibtex
@misc{arafat2026terminus1bulletin,
  author = {Md. Yeasir Arafat},
  title  = {Terminus 1 in Bulletin: A Pre-Release Model Evaluation},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/Art3MasA005/terminus1-bulletin-eval}
}
```
