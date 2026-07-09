# Cross-reviewer claim-matching gold set

Hand-labeled cross-reviewer claim groups for the three frozen study papers.
Used by `validation/validate_claim_matching.py` to measure precision/recall of
agreement-view backends (Gemini claim matcher vs embedding+polarity baseline vs
RSA consensuality).

> **STATUS: DRAFT.** Annotated by Claude (Fable 5) on 2026-07-08 from the raw
> review texts. These labels MUST be verified/edited by a human before being
> used as a decision gate. Edit the JSON files directly; the schema below is
> stable.

## Annotation protocol

- Unit: the noise-filtered sentence lists produced by
  `glimpse_tokenizer` + `filter_and_clean_sentences` per review (identical to
  the study pipeline). `ref` = `R<reviewer>.<index>` into those lists
  (1-based reviewer, 0-based sentence). `text_prefix` is a redundancy check so
  drift in tokenization is detected by the validation script.
- A **group** collects sentences from >= 2 different reviewers that make the
  same *specific* claim about the paper (paraphrases count; broad same-topic is
  NOT enough).
- `stance`:
  - `agree` — all members make the same judgment / state the same content;
  - `contradict` — members judge the same specific aspect in opposite
    directions. In contradict groups every member carries a `side`
    (`"pos"`/`"neg"`); pairs on the same side agree, across sides contradict.
- `optional: true` on a **member** = crediting match (a prediction linking it
  is correct) but missing it is not penalized. Used for multi-claim sentences
  and borderline paraphrases.
- `optional: true` on a **group** = the whole group is credit-only.
- Pure "what the paper does" summary restatements are labeled with
  `"kind": "content"` (vs default `"evaluation"`), so metrics can be reported
  with and without them.

## Scoring semantics (implemented in the validation script)

- Gold pairs = all cross-reviewer member pairs within a group.
  *Required* pairs are those between two non-optional members of a
  non-optional group; all other gold pairs are *credit-only*.
- Predicted pairs = all cross-reviewer pairs within a predicted group.
- **Precision** = predicted pairs that hit any gold pair (stance must be
  compatible; predicting `agree` for a gold `contradict` pair is wrong) / all
  predicted pairs.
- **Recall** = required gold pairs hit / required gold pairs.
