"""Score the frozen study papers into a standalone study dataset.

Reads frozen review texts from study/papers_raw/ and writes
study/study_data/study_scored_reviews.csv in the same schema as the demo
preprocessed CSV, except the `year` column holds the TASK LABEL (directory
name, e.g. "Practice", "Paper A", "Paper B") and each row contains exactly
one submission. The study interface builds (Demo_study_full.py /
Demo_study_no_highlight.py) read from this file only — the demo dataset in
data/ is never shown to participants.

Input layout (one directory per task):

    study/papers_raw/
        Practice/
            meta.json        {"forum_url": "https://openreview.net/forum?id=...",
                              "paper_title": "...", "iclr_year": 2025,
                              "abstract": "..."}  # abstract optional but
                                                  # expected (shown in the UI)
            review_1.txt     frozen review texts, one file per review,
            review_2.txt     in reviewer order (R1, R2, ...)
            ...
            rebuttal.json    OPTIONAL author responses for the Responses view:
                             [{"text": str, "reply_to": <review# or null>}, ...]

Rebuttals are omitted by default (the frozen study tasks show the review state
that matches the reviewer-aspect reference). When a task provides rebuttal.json,
concern<->response links are precomputed and the "Responses" mode lights up for
that paper.

Usage:
    python pipeline/preprocess_study_papers.py                # all tasks
    python pipeline/preprocess_study_papers.py --tasks Practice "Paper A"
    python pipeline/preprocess_study_papers.py --list          # show inputs, no scoring
"""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

_dir = Path(__file__).resolve().parent
sys.path[:0] = [str(_dir), str(_dir.parent)]

BASE_DIR = _dir.parent
RAW_DIR = BASE_DIR / "study" / "papers_raw"
OUT_DIR = BASE_DIR / "study" / "study_data"
OUT_CSV = OUT_DIR / "study_scored_reviews.csv"


def _discover_tasks(selected=None):
    """Return [(task_label, task_dir)] for every papers_raw subdir with meta.json."""
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Input directory not found: {RAW_DIR}")
    tasks = []
    for d in sorted(RAW_DIR.iterdir()):
        if d.is_dir() and (d / "meta.json").exists():
            if selected and d.name not in selected:
                continue
            tasks.append((d.name, d))
    return tasks


def _read_task_inputs(task_dir: Path):
    """Read meta.json + ordered review texts (+ optional rebuttal.json) for one task."""
    meta = json.loads((task_dir / "meta.json").read_text(encoding="utf-8"))
    for key in ("forum_url", "paper_title", "iclr_year"):
        if key not in meta:
            raise ValueError(f"{task_dir / 'meta.json'} is missing required key: {key}")
    if not str(meta.get("abstract", "")).strip():
        print(f"[STUDY] WARNING: {task_dir / 'meta.json'} has no 'abstract' — "
              "the UI will show the reviews without one.")
    review_files = sorted(task_dir.glob("review_*.txt"))
    texts = []
    for f in review_files:
        t = f.read_text(encoding="utf-8").strip()
        if t:
            texts.append(t)
    if len(texts) < 2:
        raise ValueError(f"{task_dir}: need >= 2 non-empty review_*.txt files, found {len(texts)}")

    # Optional rebuttal.json → JSON string for concern<->response matching.
    rebuttal_json = ""
    reb_path = task_dir / "rebuttal.json"
    if reb_path.exists():
        items = json.loads(reb_path.read_text(encoding="utf-8"))
        rebuttal_json = json.dumps(items)
    return meta, texts, rebuttal_json


def _score_task(processor, task_label: str, meta: dict, texts: list,
                rebuttal_json: str = "",
                classifier_backend: str = "local",
                claim_matching: str = "on",
                rebuttal_matching: str = "on") -> dict:
    """Score one submission. Returns a row dict for the output CSV.

    Scoring lives in pipeline/paper_scorer.py (shared with the demo build,
    preprocess_demo_papers.py); this wrapper only assembles the study row:
      scored_dict[forum_url] = [per review: {"sentences": {sent: {consensuality,
          polarity (0/1/2), topic}}, "rebuttal": ""}]
      metadata[forum_url] = {rebuttal, paper_title, abstract, has_rebuttal,
          iclr_year, rsa: {listener, speaker}, claim_groups: [...],
          concern_links: [...]}

    Rebuttals are empty unless the task supplies rebuttal.json, in which case the
    submission-level rebuttal JSON is stored in metadata["rebuttal"] and the
    concern<->response links drive the Responses view.
    """
    from paper_scorer import score_paper

    forum_url = meta["forum_url"]
    per_review, metadata_scores = score_paper(
        processor, task_label, texts,
        classifier_backend=classifier_backend,
        claim_matching=claim_matching,
        rebuttal_json=rebuttal_json,
        rebuttal_matching=rebuttal_matching,
    )

    return {
        "year": task_label,
        "scored_dict": {forum_url: per_review},
        "metadata": {
            forum_url: {
                "rebuttal": rebuttal_json or "",
                "paper_title": meta["paper_title"],
                "abstract": str(meta.get("abstract", "")).strip(),
                "has_rebuttal": bool((rebuttal_json or "").strip()),
                "iclr_year": meta["iclr_year"],
                **metadata_scores,
            }
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Build the study-papers dataset")
    parser.add_argument("--tasks", nargs="+", help="Task labels to include (default: all)")
    parser.add_argument("--list", action="store_true", help="List discovered inputs and exit")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    parser.add_argument(
        "--classifier-backend",
        choices=["local", "gemini"],
        default=os.environ.get("STUDY_CLASSIFIER_BACKEND", "local"),
        help="Backend for polarity/topic (RSA always local). Default: local, "
             "or $STUDY_CLASSIFIER_BACKEND. Use 'gemini' only if the validation gate "
             "(validation/validate_gemini_classifiers.py) selected it.",
    )
    parser.add_argument(
        "--claim-matching",
        choices=["on", "off"],
        default=os.environ.get("STUDY_CLAIM_MATCHING", "on"),
        help="Precompute cross-reviewer claim groups via Gemini (agreement view). "
             "Default: on (needs GEMINI_API_KEY; gated by "
             "validation/validate_claim_matching.py). 'off' leaves claim_groups empty "
             "and the study UI falls back to the legacy RSA agreement view.",
    )
    parser.add_argument(
        "--rebuttal-matching",
        choices=["on", "off"],
        default=os.environ.get("STUDY_REBUTTAL_MATCHING", "on"),
        help="Precompute concern<->author-response links via Gemini (Responses view) "
             "for tasks that provide rebuttal.json. Default: on (needs GEMINI_API_KEY; "
             "gated by validation/validate_rebuttal_matching.py). 'off' leaves "
             "concern_links empty. No effect on tasks without a rebuttal.json.",
    )
    args = parser.parse_args()

    tasks = _discover_tasks(args.tasks)
    if not tasks:
        print(f"No task directories with meta.json found under {RAW_DIR}")
        sys.exit(1)

    print(f"Discovered {len(tasks)} task(s):")
    for label, d in tasks:
        n = len(list(d.glob("review_*.txt")))
        print(f"  {label}: {n} review files  ({d})")
    if args.list:
        return

    import torch
    from interface.interactive_processor import InteractiveReviewProcessor
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading models on {device} ...")
    processor = InteractiveReviewProcessor(device=device)
    processor.ensure_device()

    print(f"Classifier backend: {args.classifier_backend} (RSA always local)")
    rows = []
    for label, d in tasks:
        meta, texts, rebuttal_json = _read_task_inputs(d)
        rows.append(_score_task(processor, label, meta, texts,
                                rebuttal_json=rebuttal_json,
                                classifier_backend=args.classifier_backend,
                                claim_matching=args.claim_matching,
                                rebuttal_matching=args.rebuttal_matching))
        reb_note = " +rebuttal" if rebuttal_json.strip() else ""
        print(f"[STUDY] {label}: done ({len(texts)} reviews{reb_note})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"\n✓ Study dataset saved to: {OUT_CSV}")
    print(f"  Tasks: {', '.join(label for label, _ in tasks)}")
    print(f"  File size: {OUT_CSV.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
