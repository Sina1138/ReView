"""Gemini-based reviewer-concern -> author-response matching for the Responses view.

Motivation (July 2026): rebuttals are shown as plain collapsible text with no
link to the reviews they answer. A meta-reviewer scanning a discussion wants to
know two things fast: which author response answers which reviewer concern, and
— most usefully — which concerns the rebuttal never addresses at all. This module
links them:

    a "concern" is a specific criticism, weakness, question, or change request in
    a review; it is "addressed" iff the rebuttal contains sentences that directly
    answer it, and "unaddressed" iff no rebuttal sentence does.

One structured-output Gemini call per paper takes every reviewer's sentences plus
the tokenized rebuttal and returns concern links carrying the matched sentences
themselves, so the UI can highlight both sides and quote the counterpart as
evidence (review side: "Author responds: ..."; rebuttal side: "Addresses R2: ...").

This mirrors `claim_matcher.py` exactly — the cross-reviewer claim matcher — in
structure, cost profile (one whole-paper reasoning call, modest thinking budget,
long timeout), and consumption (offline study preprocessing + the demo's Gemini
path). It reuses that module's helpers where possible.

Requires the `google-genai` package and a `GEMINI_API_KEY` (or `GOOGLE_API_KEY`)
env var — reuses the helpers in `gemini_backend`.
"""

import json
import os
from typing import Dict, List, Optional, Tuple

try:  # package-style import (pipeline scripts) vs flat import (interface/ scripts)
    from interface.gemini_backend import _api_key, _model_name, _parse_response, gemini_available  # noqa: F401
    from interface.claim_matcher import _global_index_table, _numbered_reviews
except ImportError:
    from gemini_backend import _api_key, _model_name, _parse_response, gemini_available  # noqa: F401
    from claim_matcher import _global_index_table, _numbered_reviews

try:
    from dependencies.Glimpse_tokenizer import glimpse_tokenizer
except ImportError:  # flat import when running from interface/
    from Glimpse_tokenizer import glimpse_tokenizer

# Whole-paper reasoning call: latency is dominated by offline preprocessing and a
# single per-paper demo request, so we trade time for match quality (same profile
# as claim_matcher).
_TIMEOUT_MS = 120_000
_DEFAULT_THINKING_BUDGET = 2048


def _thinking_budget() -> int:
    try:
        return int(os.environ.get("GEMINI_REBUTTAL_THINKING_BUDGET", _DEFAULT_THINKING_BUDGET))
    except ValueError:
        return _DEFAULT_THINKING_BUDGET


_LINK_PROMPT = (
    "You are analyzing the peer-review discussion of one scientific paper.\n"
    "PART 1 lists numbered sentences from the REVIEWS (reviewers R1, R2, ...).\n"
    "PART 2 lists numbered sentences (A0, A1, ...) from the AUTHORS' responses.\n"
    "Response blocks may declare which review they reply to — treat that as a "
    "hint, not a constraint (a general response can address any reviewer).\n"
    "Sentences starting with '>' in PART 2 are quoted reviewer text the authors "
    "are about to answer — use them to locate which concern a block addresses, "
    "and include the quote line in that concern's response span.\n\n"
    "Task: identify every genuine CONCERN in the review sentences — a specific "
    "criticism, weakness, question, or request for changes/clarification about "
    "the paper. Praise, paper summaries, score statements, and boilerplate are "
    "NOT concerns. For each concern report:\n"
    '  - "concern": a short neutral description of the concern (max 12 words);\n'
    '  - "review_indices": the PART-1 sentence number(s) raising this concern '
    "(usually one; use several only if they raise the SAME specific concern);\n"
    '  - "response_indices": the PART-2 sentence number(s) where the authors '
    "directly answer THIS concern; use an empty array [] if the rebuttal never "
    "addresses it.\n\n"
    "Rules:\n"
    "  - Report ALL identified concerns, including unaddressed ones (empty "
    '"response_indices").\n'
    "  - Be conservative on links: only link responses that clearly answer the "
    "specific concern — sharing a broad topic is NOT enough. It is better to "
    "leave a concern unaddressed than to link a wrong response.\n"
    "  - A response span should cover the sentences that answer the concern "
    "(the quote line, if any, plus the substantive answer); exclude greetings "
    "and thanks.\n"
    "  - A response sentence MAY answer multiple concerns; a review sentence "
    "belongs to AT MOST ONE concern.\n"
    "  - If there are no concerns, return an empty array."
)


def _build_link_schema():
    from google.genai import types

    return types.Schema(
        type=types.Type.ARRAY,
        items=types.Schema(
            type=types.Type.OBJECT,
            required=["concern", "review_indices", "response_indices"],
            properties={
                "concern": types.Schema(type=types.Type.STRING),
                "review_indices": types.Schema(
                    type=types.Type.ARRAY,
                    items=types.Schema(type=types.Type.INTEGER),
                ),
                "response_indices": types.Schema(
                    type=types.Type.ARRAY,
                    items=types.Schema(type=types.Type.INTEGER),
                ),
            },
        ),
    )


def _parse_rebuttal_items(rebuttal: str) -> List[Dict]:
    """Normalize a rebuttal into a list of {"text", "reply_to"} items.

    Accepts the JSON list shape produced on the interactive path
    (``[{"text": str, "reply_to": int|None}, ...]``) or a plain string
    (one general item). Returns [] for empty/blank input.
    """
    if not rebuttal or not rebuttal.strip():
        return []
    try:
        parsed = json.loads(rebuttal)
    except (json.JSONDecodeError, TypeError):
        parsed = None
    if isinstance(parsed, list):
        items = []
        for it in parsed:
            if isinstance(it, dict) and str(it.get("text", "")).strip():
                items.append({"text": str(it["text"]), "reply_to": it.get("reply_to")})
        return items
    return [{"text": rebuttal, "reply_to": None}]


def tokenize_rebuttal(rebuttal: str) -> List[Dict]:
    """Tokenize a rebuttal into per-sentence records for matching and rendering.

    Reuses the review tokenizer (``glimpse_tokenizer``) so rebuttal sentences are
    split the same way review sentences are. Unlike the review side, the rebuttal
    is NOT noise-filtered — rendering must preserve every sentence, and the
    sentence text is the key that links matcher output to the renderer.

    Returns:
        [{"sentence": str, "item": int, "reply_to": int|None, "is_quote": bool}]
        in global order (A0, A1, ...). ``is_quote`` marks OpenReview markdown
        quote lines ('> ...') — quoted reviewer text the authors are answering.
    """
    records: List[Dict] = []
    for item_idx, item in enumerate(_parse_rebuttal_items(rebuttal)):
        for sent in glimpse_tokenizer(item["text"]):
            sent = sent.strip()
            if not sent:
                continue
            records.append({
                "sentence": sent,
                "item": item_idx,
                "reply_to": item["reply_to"],
                "is_quote": sent.lstrip().startswith(">"),
            })
    return records


def _numbered_responses(rebuttal_sents: List[Dict]) -> str:
    """Render rebuttal sentences with global A-indices, grouped by response block."""
    blocks: List[str] = []
    current_item: Optional[int] = None
    lines: List[str] = []
    for gi, rec in enumerate(rebuttal_sents):
        if rec["item"] != current_item:
            if lines:
                blocks.append("\n".join(lines))
            current_item = rec["item"]
            reply_to = rec["reply_to"]
            header = (
                f"Response block {current_item} (replies to Review R{reply_to}):"
                if isinstance(reply_to, int)
                else f"Response block {current_item} (general response):"
            )
            lines = [header]
        lines.append(f"A{gi}: {rec['sentence']}")
    if lines:
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def match_rebuttal_gemini(reviewer_sentences: List[List[str]], rebuttal: str) -> List[Dict]:
    """Link reviewer concerns to author responses with one Gemini call.

    Args:
        reviewer_sentences: one (already noise-filtered) sentence list per
            reviewer, in reviewer order (R1, R2, ...) — the SAME lists fed to
            ``match_claims_gemini``.
        rebuttal: the raw rebuttal (JSON list of {"text","reply_to"} items, or a
            plain string).

    Returns:
        List of concern links:
            {"concern": str,
             "link_id": "cl{k}",
             "review_members":   [{"reviewer": int, "index": int, "sentence": str}, ...],
             "response_members": [{"item": int, "reply_to": int|None, "sentence": str}, ...]}
        Each link has >= 1 review member; ``response_members`` is empty for an
        unaddressed concern. A review sentence belongs to at most one concern;
        a rebuttal sentence may serve several. Returns [] (no API call) when the
        rebuttal tokenizes to nothing. Raises on API errors/timeouts so callers
        decide between fallback (demo) and fail-loud (offline build).
    """
    review_table = _global_index_table(reviewer_sentences)
    rebuttal_sents = tokenize_rebuttal(rebuttal)
    if not rebuttal_sents or not review_table:
        return []

    from google import genai
    from google.genai import types

    key = _api_key()
    if not key:
        raise RuntimeError("No GEMINI_API_KEY / GOOGLE_API_KEY set")

    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=_TIMEOUT_MS))
    contents = (
        f"{_LINK_PROMPT}\n\n"
        f"PART 1 — REVIEWS:\n{_numbered_reviews(reviewer_sentences)}\n\n"
        f"PART 2 — AUTHOR RESPONSES:\n{_numbered_responses(rebuttal_sents)}"
    )
    response = client.models.generate_content(
        model=_model_name(),
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=_build_link_schema(),
            thinking_config=types.ThinkingConfig(thinking_budget=_thinking_budget()),
        ),
    )
    return _postprocess_links(_parse_link_response(response), review_table, rebuttal_sents)


def _parse_link_response(response) -> List[dict]:
    """Extract [{concern, review_indices, response_indices}] tolerant of shapes."""
    entries = _parse_response(response)  # tolerant list-of-dicts extractor
    out = []
    for e in entries:
        if isinstance(e, dict):
            concern = e.get("concern")
            r_idx = e.get("review_indices")
            a_idx = e.get("response_indices")
        else:
            concern = getattr(e, "concern", None)
            r_idx = getattr(e, "review_indices", None)
            a_idx = getattr(e, "response_indices", None)
        if isinstance(concern, str) and isinstance(r_idx, list):
            out.append({
                "concern": concern.strip(),
                "review_indices": r_idx,
                "response_indices": a_idx if isinstance(a_idx, list) else [],
            })
    return out


def _postprocess_links(raw_links: List[dict], review_table, rebuttal_sents: List[Dict]) -> List[Dict]:
    """Validate indices and enforce the one-concern-per-review-sentence invariant.

    - Drop out-of-range / non-int indices on each side independently.
    - Drop concerns left with zero valid review members.
    - A review sentence belongs to at most one concern (first concern wins, in
      model order — mirrors ``claim_matcher._postprocess_groups``).
    - A rebuttal sentence MAY belong to several concerns (authors answer multiple
      concerns in one sentence) — no dedup on the response side.
    - Assign a stable ``link_id`` after filtering.
    """
    n_reviews = len(review_table)
    n_resp = len(rebuttal_sents)
    seen_review: set = set()
    links: List[Dict] = []
    for raw in raw_links:
        review_members = []
        for gi in raw["review_indices"]:
            if isinstance(gi, int) and 0 <= gi < n_reviews and gi not in seen_review:
                r_idx, s_idx, sent = review_table[gi]
                review_members.append({"reviewer": r_idx, "index": s_idx, "sentence": sent, "_global": gi})
        if not review_members:
            continue
        response_members = []
        seen_resp_local: set = set()
        for ai in raw["response_indices"]:
            if isinstance(ai, int) and 0 <= ai < n_resp and ai not in seen_resp_local:
                seen_resp_local.add(ai)
                rec = rebuttal_sents[ai]
                response_members.append({
                    "item": rec["item"],
                    "reply_to": rec["reply_to"],
                    "sentence": rec["sentence"],
                })
        for m in review_members:
            seen_review.add(m.pop("_global"))
        links.append({
            "concern": raw["concern"],
            "link_id": f"cl{len(links)}",
            "review_members": review_members,
            "response_members": response_members,
        })
    return links


def concern_link_maps(links: List[Dict]) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
    """Flatten concern links into per-sentence lookups for both rendering sides.

    Returns ``(review_map, rebuttal_map)``, both keyed by sentence text (the
    universal key used by every score dict in this codebase):

        review_map[review_sent] = {
            "concern": str, "link_id": "cl3", "addressed": bool,
            "responses": [str, ...],          # the linked rebuttal sentences
        }
        rebuttal_map[rebuttal_sent] = {
            "link_ids": ["cl3", "cl7"],       # a response may serve many concerns
            "concerns": [{"concern": str, "reviewer": "R2", "sentences": [str, ...]}],
        }
    """
    review_map: Dict[str, Dict] = {}
    rebuttal_map: Dict[str, Dict] = {}
    for link in links:
        responses = [m["sentence"] for m in link["response_members"]]
        addressed = bool(responses)
        for m in link["review_members"]:
            review_map[m["sentence"]] = {
                "concern": link["concern"],
                "link_id": link["link_id"],
                "addressed": addressed,
                "responses": responses,
            }
        reviewer_label = (
            f"R{link['review_members'][0]['reviewer'] + 1}" if link["review_members"] else "?"
        )
        review_sents = [m["sentence"] for m in link["review_members"]]
        for m in link["response_members"]:
            entry = rebuttal_map.setdefault(m["sentence"], {"link_ids": [], "concerns": []})
            if link["link_id"] not in entry["link_ids"]:
                entry["link_ids"].append(link["link_id"])
            entry["concerns"].append({
                "concern": link["concern"],
                "reviewer": reviewer_label,
                "sentences": review_sents,
            })
    return review_map, rebuttal_map
