"""Gemini-based cross-reviewer claim matching for the Agreement view.

Motivation (pilot study, July 2026): RSA consensuality is a lexical/likelihood
signal — two reviewers making the same point in different words ("the methodology
is sound" vs "the experimental design is rigorous") are scored as *unique*, which
made participants distrust the agreement view. This module redefines agreement as
verifiable cross-reviewer claim matching:

    a sentence is "shared" iff at least one OTHER reviewer expresses the same
    specific claim (paraphrases count), and "contradicted" iff another reviewer
    makes an opposing judgment about the same specific aspect.

One structured-output Gemini call per paper takes every reviewer's sentences and
returns claim groups spanning >= 2 distinct reviewers. The output carries the
matched sentences themselves so the UI can show evidence ("R2 also says: ...")
instead of an unexplainable score.

Unlike the polarity/topic classifiers in `gemini_backend.py` (per-sentence
labeling, thinking disabled, 20s timeout), matching is a cross-sentence reasoning
task over a whole paper, so it keeps a modest thinking budget and a longer
timeout. It is intended for (a) offline study preprocessing and (b) the demo's
Gemini path, mirroring how `gemini_backend` is consumed.

Requires the `google-genai` package and a `GEMINI_API_KEY` (or `GOOGLE_API_KEY`)
env var — reuses the helpers in `gemini_backend`.
"""

import os
from typing import Dict, List, Optional

try:  # package-style import (pipeline scripts) vs flat import (interface/ scripts)
    from interface.gemini_backend import _api_key, _model_name, _parse_response, gemini_available  # noqa: F401
except ImportError:
    from gemini_backend import _api_key, _model_name, _parse_response, gemini_available  # noqa: F401

STANCE_AGREE = "agree"
STANCE_CONTRADICT = "contradict"
_STANCE_ENUM = [STANCE_AGREE, STANCE_CONTRADICT]

# Whole-paper reasoning call: latency is dominated by offline preprocessing and a
# single per-paper demo request, so we trade time for match quality.
_TIMEOUT_MS = 120_000
_DEFAULT_THINKING_BUDGET = 2048


def _thinking_budget() -> int:
    try:
        return int(os.environ.get("GEMINI_MATCH_THINKING_BUDGET", _DEFAULT_THINKING_BUDGET))
    except ValueError:
        return _DEFAULT_THINKING_BUDGET


_MATCH_PROMPT = (
    "You are analyzing peer reviews of one scientific paper. Each numbered sentence "
    "below comes from one reviewer (reviewers are labeled R1, R2, ...).\n\n"
    "Find groups of sentences from DIFFERENT reviewers that make the same specific "
    "claim or judgment about the paper, even when worded very differently "
    "(paraphrases, different levels of detail). For each group report:\n"
    '  - "claim": a short neutral description of the shared claim (max 12 words);\n'
    '  - "stance": "agree" if the grouped reviewers make the same judgment, or '
    '"contradict" if they judge the SAME specific aspect in opposite ways '
    "(e.g. one praises the evaluation, another criticizes it). NEVER label a group "
    '"agree" if any member opposes the others — check every member\'s judgment '
    'direction, and use "contradict" for mixed groups;\n'
    '  - "indices": the sentence numbers in the group.\n\n'
    "Rules:\n"
    "  - Every group MUST contain sentences from at least 2 different reviewers.\n"
    "  - Be conservative: only group sentences whose claims clearly match. It is "
    "better to return fewer, precise groups than loose thematic ones.\n"
    "  - Do NOT group sentences merely because they discuss the same broad topic "
    "(e.g. both mention experiments) — the specific point must match or directly clash.\n"
    "  - Ignore generic/boilerplate sentences (paper summaries, greetings, thanks, "
    "score statements) — never group those.\n"
    "  - Actively look for disagreements: when reviewers judge the same specific "
    'aspect in opposite directions, return that as a "contradict" group — do not '
    "silently drop the dissenting sentence. Disagreements are as important to "
    "surface as agreements.\n"
    "  - Assign each sentence to at most one group.\n"
    "  - If there are no valid groups, return an empty array.\n\n"
    "Stance examples (wording differs, judgments matter):\n"
    '  - R1 "The evaluation is extensive and convincing." + R2 "The experimental '
    'validation is thorough." -> one group, stance "agree" (same praise, different words).\n'
    '  - R1 "The writing is clear and easy to follow." + R3 "The paper is poorly '
    'organized and hard to read." -> one group, stance "contradict" (same aspect — '
    "presentation — opposite judgments; do NOT drop either sentence).\n"
    '  - R2 "The novelty is limited given prior work." + R3 "The approach is highly '
    'original." -> one group, stance "contradict".'
)


def _build_match_schema():
    from google.genai import types

    return types.Schema(
        type=types.Type.ARRAY,
        items=types.Schema(
            type=types.Type.OBJECT,
            required=["claim", "stance", "indices"],
            properties={
                "claim": types.Schema(type=types.Type.STRING),
                "stance": types.Schema(type=types.Type.STRING, enum=_STANCE_ENUM),
                "indices": types.Schema(
                    type=types.Type.ARRAY,
                    items=types.Schema(type=types.Type.INTEGER),
                ),
            },
        ),
    )


def _numbered_reviews(reviewer_sentences: List[List[str]]) -> str:
    """Render all sentences with global indices, grouped under reviewer headers."""
    blocks = []
    counter = 0
    for r_idx, sents in enumerate(reviewer_sentences):
        lines = [f"Reviewer R{r_idx + 1}:"]
        for s in sents:
            lines.append(f"{counter}: {s}")
            counter += 1
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _global_index_table(reviewer_sentences: List[List[str]]):
    """[(reviewer_idx, sentence_idx, sentence)] in global-index order."""
    table = []
    for r_idx, sents in enumerate(reviewer_sentences):
        for s_idx, s in enumerate(sents):
            table.append((r_idx, s_idx, s))
    return table


def match_claims_gemini(reviewer_sentences: List[List[str]]) -> List[Dict]:
    """Match claims across reviewers with one Gemini structured-output call.

    Args:
        reviewer_sentences: one (already noise-filtered) sentence list per reviewer,
            in reviewer order (R1, R2, ...).

    Returns:
        List of claim groups:
            {"claim": str,
             "stance": "agree" | "contradict",
             "members": [{"reviewer": int, "index": int, "sentence": str}, ...]}
        Each group spans >= 2 distinct reviewers; each sentence belongs to at most
        one group (agree groups win ties). Raises on API errors/timeouts so callers
        decide between fallback (demo) and fail-loud (offline build).
    """
    table = _global_index_table(reviewer_sentences)
    if len([1 for sents in reviewer_sentences if sents]) < 2:
        return []

    from google import genai
    from google.genai import types

    key = _api_key()
    if not key:
        raise RuntimeError("No GEMINI_API_KEY / GOOGLE_API_KEY set")

    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=_TIMEOUT_MS))
    contents = f"{_MATCH_PROMPT}\n\n{_numbered_reviews(reviewer_sentences)}"
    response = client.models.generate_content(
        model=_model_name(),
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=_build_match_schema(),
            thinking_config=types.ThinkingConfig(thinking_budget=_thinking_budget()),
        ),
    )
    return _postprocess_groups(_parse_match_response(response), table)


def _parse_match_response(response) -> List[dict]:
    """Extract [{claim, stance, indices}] tolerant of dict vs pydantic shapes."""
    entries = _parse_response(response)  # tolerant list-of-dicts extractor
    out = []
    for e in entries:
        claim = e.get("claim") if isinstance(e, dict) else getattr(e, "claim", None)
        stance = e.get("stance") if isinstance(e, dict) else getattr(e, "stance", None)
        indices = e.get("indices") if isinstance(e, dict) else getattr(e, "indices", None)
        if isinstance(claim, str) and stance in _STANCE_ENUM and isinstance(indices, list):
            out.append({"claim": claim.strip(), "stance": stance, "indices": indices})
    return out


def _postprocess_groups(raw_groups: List[dict], table) -> List[Dict]:
    """Validate indices, enforce cross-reviewer + one-group-per-sentence invariants."""
    n = len(table)
    # Agree groups first so a sentence claimed by both keeps its agreement.
    ordered = sorted(raw_groups, key=lambda g: g["stance"] != STANCE_AGREE)
    seen_global: set = set()
    groups: List[Dict] = []
    for g in ordered:
        members = []
        for gi in g["indices"]:
            if isinstance(gi, int) and 0 <= gi < n and gi not in seen_global:
                r_idx, s_idx, sent = table[gi]
                members.append({"reviewer": r_idx, "index": s_idx, "sentence": sent, "_global": gi})
        if len({m["reviewer"] for m in members}) < 2:
            continue
        for m in members:
            seen_global.add(m.pop("_global"))
        groups.append({"claim": g["claim"], "stance": g["stance"], "members": members})
    return groups


def sentence_agreement_map(groups: List[Dict]) -> Dict[str, Dict]:
    """Flatten claim groups into a per-sentence lookup for rendering/storage.

    Returns {sentence_text: {"stance": "agree"|"contradict", "claim": str,
                             "evidence": [{"reviewer": "R2", "sentence": str}, ...]}}
    where evidence lists the group's sentences from OTHER reviewers.
    Sentence text is the key because all score dicts in this codebase
    (consensuality, polarity, topic) are keyed the same way.
    """
    out: Dict[str, Dict] = {}
    for g in groups:
        for m in g["members"]:
            evidence = [
                {"reviewer": f"R{o['reviewer'] + 1}", "sentence": o["sentence"]}
                for o in g["members"]
                if o["reviewer"] != m["reviewer"]
            ]
            out[m["sentence"]] = {
                "stance": g["stance"],
                "claim": g["claim"],
                "evidence": evidence,
            }
    return out
