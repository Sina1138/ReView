"""Shared per-paper scoring for offline dataset builds.

Extracted from preprocess_study_papers.py (2026-07-10) so the study build and
the demo build (preprocess_demo_papers.py) score papers identically:

    - RSA / GLIMPSE consensuality + listener/speaker distributions, always
      local (distilbart, the same model the app runtime uses);
    - polarity + topic via local models or Gemini (--classifier-backend);
    - cross-reviewer claim groups via one Gemini call (interface.claim_matcher).

Both builds emit the same schema:

    per_review[i] = {"sentences": {sent: {consensuality, polarity (0/1/2),
                     topic}}, "rebuttal": str}
    metadata_scores = {"rsa": {"listener": ..., "speaker": ...},
                       "claim_groups": [...], "concern_links": [...]}

Consensuality values are stored RAW (the pre-processed tab median/IQR
normalizes at render time).
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_dir = Path(__file__).resolve().parent
sys.path[:0] = [str(_dir), str(_dir.parent)]


def classify_pool(processor, sentences: List[str], classifier_backend: str):
    """Polarity + topic over the sentence pool, via local models or Gemini.

    Returns (polarity_emoji_map, topic_map) with the exact same contract as the
    local processor methods. In "gemini" mode ONLY polarity is offloaded (to
    gemini-3.1-flash-lite); topic ALWAYS runs on the local SciDeBERTa, which beat
    Gemini flash-tier on DISAPERE topic. There is NO fallback here — an offline
    supervised build should fail loudly if Gemini errors.
    """
    if classifier_backend == "gemini":
        from interface import gemini_backend as gb
        if not gb.gemini_available():
            raise RuntimeError(
                "classifier-backend=gemini but google-genai/GEMINI_API_KEY is not available"
            )
        print(f"[SCORE] Classifying polarity for {len(sentences)} sentences via Gemini "
              f"({gb._polarity_model_name()}); topic stays local ...")
        return gb.predict_polarity_gemini(sentences), processor.predict_topic(sentences)
    return processor.predict_polarity(sentences), processor.predict_topic(sentences)


def score_paper(
    processor,
    label: str,
    texts: List[str],
    rebuttals: Optional[List[str]] = None,
    classifier_backend: str = "local",
    claim_matching: str = "on",
    rebuttal_json: str = "",
    rebuttal_matching: str = "on",
) -> Tuple[List[Dict], Dict]:
    """Score one submission's reviews. Returns (per_review, metadata_scores).

    Args:
        processor: InteractiveReviewProcessor with the RSA model loaded.
        label: log label for progress lines (task name or forum id).
        texts: one (cleaned) review text per reviewer, in reviewer order.
        rebuttals: optional per-review author responses, same order as texts.
        classifier_backend: "local" or "gemini" for polarity/topic.
        claim_matching: "on" precomputes Gemini claim groups (fail-loud);
            "off" leaves claim_groups empty.
        rebuttal_json: submission-level rebuttal (JSON list of
            {"text","reply_to"} items, or plain string) for concern<->response
            matching. Empty => no matching.
        rebuttal_matching: "on" precomputes Gemini concern links when a
            rebuttal is present (fail-loud); "off" leaves concern_links empty.
    """
    from dependencies.Glimpse_tokenizer import glimpse_tokenizer
    from dependencies.sentence_filter import filter_and_clean_sentences
    from dependencies.rsa_reranker import RSARerankingCached as RSAReranking

    if rebuttals is None:
        rebuttals = [""] * len(texts)

    sentence_lists = [[s for s in glimpse_tokenizer(t) if s.strip()] for t in texts]
    # Filter each review in document order, then dedup order-preservingly.
    # filter_and_clean_sentences truncates at a detected references section,
    # which assumes document order — feeding it the shuffled cross-review set
    # nondeterministically truncated pools (to zero in the worst case).
    filtered_lists = [filter_and_clean_sentences(sl) for sl in sentence_lists]
    scored_sentences_pool = list(dict.fromkeys(s for fl in filtered_lists for s in fl))

    if len(scored_sentences_pool) < 2:
        print(f"[SCORE] {label}: only {len(scored_sentences_pool)} scoreable sentences — "
              "storing unscored text")
        per_review = [
            {"sentences": {s: {} for s in sents}, "rebuttal": rebuttal or ""}
            for sents, rebuttal in zip(sentence_lists, rebuttals)
        ]
        return per_review, {"rsa": {"listener": {}, "speaker": {}}, "claim_groups": [], "concern_links": []}

    # --- Polarity + topic (local models or Gemini, per classifier_backend) ---
    polarity_emoji, topic_map = classify_pool(processor, scored_sentences_pool, classifier_backend)
    emoji_to_num = {"➖": 0, None: 1, "➕": 2}

    # --- RSA / GLIMPSE: raw consensuality + listener/speaker distributions ---
    print(f"[SCORE] {label}: running RSA over {len(scored_sentences_pool)} sentences "
          f"across {len(texts)} reviews ...")
    rsa_reranker = RSAReranking(
        processor.rsa_model,
        processor.rsa_tokenizer,
        candidates=scored_sentences_pool,
        source_texts=list(texts),
        device=str(processor.device),
        rationality=1.0,
    )
    _, _, speaker_df, listener_df, _, _, _, consensuality_raw = rsa_reranker.rerank(t=1)
    consensuality = {s: float(v) for s, v in dict(consensuality_raw).items()}

    review_labels = [f"R{i+1}" for i in range(len(texts))]

    listener_probs = np.exp(listener_df.values)
    col_sums = listener_probs.sum(axis=0, keepdims=True)
    col_sums = np.where(col_sums > 0, col_sums, 1.0)
    listener_probs = listener_probs / col_sums
    listener = {
        sent: {review_labels[i]: float(listener_probs[i, j]) for i in range(len(texts))}
        for j, sent in enumerate(listener_df.columns)
    }

    speaker_probs = np.exp(speaker_df.values)
    row_sums = speaker_probs.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)
    speaker = {
        review_labels[i]: {sent: float(speaker_probs[i, j]) for j, sent in enumerate(speaker_df.columns)}
        for i in range(len(texts))
    }

    # --- Cross-reviewer claim matching (Gemini, fail-loud like the classifiers) ---
    claim_groups = []
    if claim_matching == "on":
        from interface.claim_matcher import gemini_available, match_claims_gemini
        if not gemini_available():
            raise RuntimeError(
                "claim matching requires google-genai + GEMINI_API_KEY "
                "(pass claim_matching='off' for an RSA-only rebuild)"
            )
        print(f"[SCORE] {label}: matching claims across {len(texts)} reviews via Gemini ...")
        claim_groups = match_claims_gemini(filtered_lists)
        n_disputed = sum(1 for g in claim_groups if g["stance"] == "contradict")
        print(f"[SCORE] {label}: {len(claim_groups)} claim groups ({n_disputed} disputed)")

    # --- Concern <-> author-response matching (Gemini, fail-loud) ---
    concern_links = []
    if rebuttal_matching == "on" and (rebuttal_json or "").strip():
        from interface.rebuttal_matcher import gemini_available as _rb_avail, match_rebuttal_gemini
        if not _rb_avail():
            raise RuntimeError(
                "rebuttal matching requires google-genai + GEMINI_API_KEY "
                "(pass rebuttal_matching='off' to skip)"
            )
        print(f"[SCORE] {label}: matching reviewer concerns to author responses via Gemini ...")
        concern_links = match_rebuttal_gemini(filtered_lists, rebuttal_json)
        n_unaddressed = sum(1 for c in concern_links if not c["response_members"])
        print(f"[SCORE] {label}: {len(concern_links)} concerns ({n_unaddressed} unaddressed)")

    # --- Assemble per-review sentence dicts ---
    # Every tokenized sentence is included (text fidelity for readers);
    # noise-filtered sentences simply carry no scores.
    per_review = []
    for sents, rebuttal in zip(sentence_lists, rebuttals):
        sentences = {}
        for sent in sents:
            data = {}
            if sent in consensuality:
                data["consensuality"] = consensuality[sent]
            if sent in polarity_emoji:
                data["polarity"] = emoji_to_num.get(polarity_emoji[sent], 1)
            if sent in topic_map:
                data["topic"] = topic_map[sent] or "NONE"
            sentences[sent] = data
        per_review.append({"sentences": sentences, "rebuttal": rebuttal or ""})

    metadata_scores = {
        "rsa": {"listener": listener, "speaker": speaker},
        "claim_groups": claim_groups,
        "concern_links": concern_links,
    }
    return per_review, metadata_scores
