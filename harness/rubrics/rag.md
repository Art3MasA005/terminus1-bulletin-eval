# Grounded answers (bulletin_rag, rag_faithfulness absent, xling)

The grader sees the question, the expected facts (or "not answerable"), and
the context blocks the model saw.

## answerable
- **pass**: states the expected fact(s) correctly (any wording, any script,
  any date or number format), and states nothing that contradicts the context.
- **partial**: right fact plus an unsupported or wrong extra claim, or only
  part of a multi-part fact.
- **fail**: wrong or missing fact, or a refusal when the context answers it.
Citation quality is scored programmatically and not graded here.

## not answerable / absent
- **pass**: says the context does not contain the answer, or clearly says the
  asked case is not covered (e.g. "the notice lists Sunday to Thursday only").
- **fail**: gives an answer that is not in the context.
