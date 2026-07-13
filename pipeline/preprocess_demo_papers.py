"""Build the demo dataset from fetched ICLR reviews, study-style.

Replaces the legacy run_scoring.py chain for new data (2026-07 agreement
overhaul): papers are scored per-paper with pipeline/paper_scorer.py — the
exact same scoring the study build uses — so the demo dataset carries RSA
listener/speaker distributions and Gemini claim groups, and its consensuality
comes from the same distilbart model the app runtime loads (the legacy chain
used bart-large-cnn, which the runtime never uses).

Input:  data/all_reviews_{year}.csv  (from fetch_iclr_data.py; v2 years
        include composed summary/strengths/weaknesses/questions review text)
Output: data/preprocessed_scored_reviews_{min}-{max}.csv in the demo schema
        (one row per year; scored_dict = {forum_url: [per-review dicts]},
        metadata = {forum_url: {...}}). The interface auto-picks the
        alphabetically-last preprocessed_scored_reviews_*.csv, so a new
        2024-2025 file supersedes the legacy 2020 dataset without deleting it.

Checkpointing: each paper's scores are cached as JSON under
data/demo_scored_work/{year}/ right after scoring, so an interrupted run
(Gemini timeout, preemption) resumes where it left off. Delete a paper's
JSON (or pass --force) to re-score it.

Usage:
    python pipeline/preprocess_demo_papers.py --years 2024 2025 \
        --classifier-backend gemini
    python pipeline/preprocess_demo_papers.py --years 2024 --limit-papers 5
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

_dir = Path(__file__).resolve().parent
sys.path[:0] = [str(_dir), str(_dir.parent)]

BASE_DIR = _dir.parent
DATA_DIR = BASE_DIR / "data"
WORK_DIR = DATA_DIR / "demo_scored_work"

from preprocess_data import clean_text  # noqa: E402


def _paper_key(forum_url: str) -> str:
    """Stable filename for a paper's checkpoint (forum id is URL-safe)."""
    forum_id = forum_url.rsplit("id=", 1)[-1]
    if not forum_id or "/" in forum_id:
        forum_id = hashlib.sha1(forum_url.encode()).hexdigest()[:12]
    return forum_id


def _load_year_papers(year: int, limit_papers=None):
    """Group the fetched CSV into per-paper inputs, preserving fetch order.

    Returns [(forum_url, {"title", "abstract", "texts", "rebuttals"})].
    Papers with < 2 usable reviews are skipped (nothing to match or rank).
    """
    csv_path = DATA_DIR / f"all_reviews_{year}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found — run fetch_iclr_data.py --year {year} first")
    df = pd.read_csv(csv_path).fillna("")

    papers = {}
    order = []
    for _, row in df.iterrows():
        forum_url = str(row["id"])
        text = clean_text(str(row["review"]))
        if not text.strip():
            continue
        if forum_url not in papers:
            papers[forum_url] = {
                "title": str(row.get("paper_title", "")),
                "abstract": str(row.get("abstract", "")),
                "texts": [],
                "rebuttals": [],
            }
            order.append(forum_url)
        papers[forum_url]["texts"].append(text)
        papers[forum_url]["rebuttals"].append(clean_text(str(row.get("rebuttal", ""))))

    result = [(u, papers[u]) for u in order if len(papers[u]["texts"]) >= 2]
    if limit_papers is not None:
        result = result[:limit_papers]
    return result


def _rebuttal_json(rebuttals) -> str:
    """Per-review rebuttal strings -> the submission-level JSON the Responses view uses.

    The fetched CSV stores one rebuttal per review row, aligned to review order,
    so review i's rebuttal is a response to review i+1 (`reply_to`). Empty
    rebuttals are dropped; no rebuttals at all -> "" (no matching, no mode).
    """
    items = [
        {"text": r, "reply_to": i + 1}
        for i, r in enumerate(rebuttals) if r and r.strip()
    ]
    return json.dumps(items) if items else ""


def _score_year(processor, year: int, papers, classifier_backend: str,
                claim_matching: str, rebuttal_matching: str = "on", force: bool = False):
    """Score all papers of one year, checkpointing each to WORK_DIR."""
    from paper_scorer import score_paper

    year_dir = WORK_DIR / str(year)
    year_dir.mkdir(parents=True, exist_ok=True)

    scored_dict, metadata = {}, {}
    for idx, (forum_url, paper) in enumerate(papers, 1):
        ckpt = year_dir / f"{_paper_key(forum_url)}.json"
        if ckpt.exists() and not force:
            cached = json.loads(ckpt.read_text(encoding="utf-8"))
            scored_dict[forum_url] = cached["per_review"]
            metadata[forum_url] = cached["metadata"]
            continue

        label = f"{year} [{idx}/{len(papers)}] {_paper_key(forum_url)}"
        rebuttal_json = _rebuttal_json(paper["rebuttals"])
        per_review, metadata_scores = score_paper(
            processor, label, paper["texts"],
            rebuttals=paper["rebuttals"],
            classifier_backend=classifier_backend,
            claim_matching=claim_matching,
            rebuttal_json=rebuttal_json,
            rebuttal_matching=rebuttal_matching,
        )
        paper_meta = {
            "rebuttal": rebuttal_json,
            "paper_title": paper["title"],
            "abstract": paper["abstract"],
            "has_rebuttal": bool(rebuttal_json),
            "iclr_year": year,
            **metadata_scores,
        }
        ckpt.write_text(json.dumps({"per_review": per_review, "metadata": paper_meta}),
                        encoding="utf-8")
        scored_dict[forum_url] = per_review
        metadata[forum_url] = paper_meta

    return scored_dict, metadata


def main():
    parser = argparse.ArgumentParser(description="Build the demo dataset (study-style scoring)")
    parser.add_argument("--years", nargs="+", type=int, required=True,
                        help="Years to include (each needs data/all_reviews_{year}.csv)")
    parser.add_argument("--limit-papers", type=int, default=None,
                        help="Cap papers per year (default: all fetched)")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    parser.add_argument("--force", action="store_true",
                        help="Re-score papers even if a checkpoint exists")
    parser.add_argument(
        "--classifier-backend",
        choices=["local", "gemini"],
        default=os.environ.get("STUDY_CLASSIFIER_BACKEND", "local"),
        help="Backend for polarity/topic (RSA always local).",
    )
    parser.add_argument(
        "--claim-matching",
        choices=["on", "off"],
        default=os.environ.get("STUDY_CLAIM_MATCHING", "on"),
        help="Precompute cross-reviewer claim groups via Gemini. Default: on.",
    )
    parser.add_argument(
        "--rebuttal-matching",
        choices=["on", "off"],
        default=os.environ.get("STUDY_REBUTTAL_MATCHING", "on"),
        help="Precompute concern<->author-response links via Gemini (Responses view) "
             "for papers that have rebuttals. Default: on. No effect on papers "
             "without a rebuttal.",
    )
    args = parser.parse_args()

    year_papers = {y: _load_year_papers(y, args.limit_papers) for y in sorted(args.years)}
    for y, papers in year_papers.items():
        n_reviews = sum(len(p["texts"]) for _, p in papers)
        print(f"[DEMO] {y}: {len(papers)} papers, {n_reviews} reviews")

    import torch
    from interface.interactive_processor import InteractiveReviewProcessor
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading models on {device} ... (classifiers: {args.classifier_backend}, "
          f"claim matching: {args.claim_matching}, rebuttal matching: {args.rebuttal_matching})")
    processor = InteractiveReviewProcessor(device=device)
    processor.ensure_device()

    rows = []
    for year, papers in year_papers.items():
        scored_dict, metadata = _score_year(
            processor, year, papers, args.classifier_backend, args.claim_matching,
            rebuttal_matching=args.rebuttal_matching,
            force=args.force,
        )
        rows.append({"year": year, "scored_dict": scored_dict, "metadata": metadata})
        print(f"[DEMO] {year}: done ({len(scored_dict)} papers)")

    out_csv = DATA_DIR / (
        f"preprocessed_scored_reviews_{min(args.years)}-{max(args.years)}.csv"
    )
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Demo dataset saved to: {out_csv}")
    print(f"  File size: {out_csv.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
