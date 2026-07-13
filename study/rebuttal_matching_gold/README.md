# Concern ↔ author-response matching gold set

Hand-labeled reviewer concerns and their author responses, used by
`validation/validate_rebuttal_matching.py` to measure precision/recall of the
Gemini concern matcher (`interface/rebuttal_matcher.py`, the "Responses" view).

> **STATUS: SCAFFOLD — no gold papers frozen yet.** The frozen study tasks
> (`study/papers_raw/*`) have no rebuttals, so gold papers for this feature must
> be frozen separately (see "Inputs" below). Until then the validator has
> nothing to score. Labels, once added, MUST be verified by a human before being
> treated as a decision gate.

## Inputs

Because the study tasks carry no rebuttals, freeze 2–3 OpenReview papers that DO
have author responses under:

    study/rebuttal_matching_gold/inputs/<Paper>/
        review_1.txt, review_2.txt, ...   frozen review texts (reviewer order)
        rebuttal.json                     [{"text": str, "reply_to": <#|null>}, ...]

The review texts are tokenized + noise-filtered exactly like the pipeline
(`glimpse_tokenizer` + `filter_and_clean_sentences`); the rebuttal is tokenized
with `rebuttal_matcher.tokenize_rebuttal` (NOT noise-filtered).

## Gold schema (`<Paper>.json`)

```json
{
  "concerns": [
    {
      "concern": "short neutral description",
      "review_refs":  ["R2.5"],          // R<reviewer1-based>.<sentence0-based> into filtered lists
      "response_refs": ["A.3", "A.4"],   // A.<index0-based> into tokenize_rebuttal output; [] = unaddressed
      "text_prefix": "first ~30 chars of the review sentence",  // drift check
      "optional": false                   // credit-only concern (missing it is not penalized)
    }
  ]
}
```

- A **concern** is a specific criticism / weakness / question / change request in
  a review. Praise, paper summaries, and score statements are NOT concerns.
- `response_refs: []` marks an **unaddressed** concern — the most important label
  to get right (a false "unaddressed" is the trust-destroying failure).
- `optional: true` = crediting a prediction that links it is correct, but missing
  it is not penalized (multi-claim sentences, borderline concerns).

## Metrics (implemented in the validation script)

- **Link-pair P/R**: a predicted `(review_sentence, response_sentence)` pair is
  correct if it appears under the same gold concern.
- **Concern-detection P/R**: is a review sentence correctly flagged as a concern?
- **Unaddressed-detection P/R**: among concerns, are the ones with no response
  correctly identified? Reported separately because it is the highest-stakes call.

Conservative gate (mirrors `validate_claim_matching.py`): adopt only if link-pair
precision ≥ `--min-precision` (default 0.90) on every gold paper.
