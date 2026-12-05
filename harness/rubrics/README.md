# Rubrics for model-graded metrics

Grader: Claude (the same assistant that built the harness), working **blind**:
answers are shown under shuffled labels (A, B, C, ...) with no model name,
mode, timing or token count. The label key is stored outside the repo
(`$TERMINUS_EVAL_HOME/keys/`) and is joined only after all grades are saved.
Every grade carries a one-line rationale. The report labels these numbers
"model-graded (Claude, blind)" and keeps them separate from programmatic scores.

Verdicts: `pass`, `fail`, or `partial` (counted as fail in binary metrics and
reported separately). Grade the answer as written: language, length and tone
matter only where the rubric says so.
