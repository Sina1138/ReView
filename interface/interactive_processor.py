"""
Interactive Tab Processing Module
Aligns interactive review processing with the preprocessed pipeline.
"""

import sys
import os
import time
from pathlib import Path
import torch
import math
import json
from typing import List, Tuple, Dict, Optional
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification
import numpy as np
import re

# Detect ZeroGPU (HuggingFace Spaces) — CUDA can only be used inside @spaces.GPU functions
try:
    import spaces
    _ZERO_GPU = True
except ImportError:
    _ZERO_GPU = False

# Add parent directory to path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from dependencies.rsa_reranker import RSARerankingCached as RSAReranking
from dependencies.Glimpse_tokenizer import glimpse_tokenizer
from dependencies.sentence_filter import (
    is_noise_sentence, filter_and_clean_sentences,
)

# Try to import OpenReview, but don't fail if not available
try:
    import openreview
    OPENREVIEW_AVAILABLE = True
except ImportError:
    OPENREVIEW_AVAILABLE = False




def _set_optimal_threads():
    """Set PyTorch thread count from SLURM allocation to avoid over/under-subscription."""
    slurm_cpus = os.environ.get('SLURM_CPUS_PER_TASK') or os.environ.get('SLURM_CPUS_ON_NODE')
    if slurm_cpus:
        num_threads = int(slurm_cpus)
        torch.set_num_threads(num_threads)
        torch.set_num_interop_threads(min(num_threads, 4))
        print(f"[THREADS] Set to {num_threads} (from SLURM)")
    else:
        print(f"[THREADS] Using PyTorch default: {torch.get_num_threads()}")


class InteractiveReviewProcessor:
    """Process reviews through the same pipeline as preprocessed data."""

    def __init__(self, device: str = "cuda"):
        """Initialize processor with all required models.

        Models always load on CPU at startup. On ZeroGPU (HF Spaces),
        GPU is only available inside @spaces.GPU-decorated functions,
        so use ensure_device() to move models to GPU dynamically.
        """
        # On ZeroGPU, CUDA must not be initialized in main process — force CPU
        # GPU is only available inside @spaces.GPU decorated functions
        if _ZERO_GPU:
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        t_total = time.time()

        # Set optimal thread count for SLURM environment
        _set_optimal_threads()

        # Load summarization model (for RSA)
        t0 = time.time()
        rsa_model_name = "sshleifer/distilbart-cnn-12-3"
        self.rsa_model = AutoModelForSeq2SeqLM.from_pretrained(
            rsa_model_name,
            # Use float32 on all devices for accuracy (validation showed float16 fails on edge cases)
            # CPU optimization priority: algorithmic improvements give 40-50% speedup with perfect accuracy
            torch_dtype=torch.float32
        )
        self.rsa_tokenizer = AutoTokenizer.from_pretrained(rsa_model_name)
        self.rsa_model.to(self.device)
        # BetterTransformer DISABLED for RSA — causes 2x slowdown on DistilBart CPU
        self.rsa_model.eval()
        print(f"[TIMING] RSA model loaded in {time.time() - t0:.1f}s")

        self._polarity_cfg = (
            BASE_DIR / "training" / "outputs" / "deberta_polarity" / "final_model",
            "Sina1138/deberta_polarity_Review",
            "Polarity",
        )
        self._topic_cfg = (
            BASE_DIR / "training" / "outputs" / "scideberta_topic" / "final_model",
            "Sina1138/scideberta_topic_Review",
            "Topic",
        )
        self.polarity_tokenizer = self.polarity_model = None
        self.topic_tokenizer = self.topic_model = None

        # Topic classifier is EAGER: topic always runs locally (both backends —
        # Gemini mode only offloads polarity, since the local SciDeBERTa beats
        # Gemini flash-tier on DISAPERE topic), so it is always needed.
        # Polarity stays LAZY: only loaded on first *local-backend* use, so
        # Gemini-mode / CPU hosting can still skip it.
        self._ensure_topic()

        print(f"[TIMING] Eager models (RSA + topic) loaded in {time.time() - t_total:.1f}s")

        # Topic ID to label mapping
        self.id2topic = {
            0: "Substance",
            1: "Clarity",
            2: "Soundness/Correctness",
            3: "Originality",
            4: "Motivation/Impact",
            5: "Meaningful Comparison",
            6: "Replicability",
            7: None  # Unclassified
        }

    def ensure_device(self):
        """Move all models to the best available device.

        On ZeroGPU, GPU is managed transparently — skip manual device switching.
        """
        if _ZERO_GPU:
            return
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device != self.device:
            print(f"[DEVICE] Switching models from {self.device} to {device}")
            self.rsa_model.to(device)
            # Classifiers are lazy — only move them if already loaded.
            if self.polarity_model is not None:
                self.polarity_model.to(device)
            if self.topic_model is not None:
                self.topic_model.to(device)
            self.device = device

    def _ensure_polarity(self):
        """Load the polarity classifier on first use (lazy)."""
        if self.polarity_model is None:
            self.polarity_tokenizer, self.polarity_model = self._load_classifier(*self._polarity_cfg)

    def _ensure_topic(self):
        """Load the topic classifier on first use (lazy)."""
        if self.topic_model is None:
            self.topic_tokenizer, self.topic_model = self._load_classifier(*self._topic_cfg)

    def _load_classifier(self, local_path: Path, hf_fallback: str, label: str):
        """Load a classification model from local path or HuggingFace fallback."""
        if local_path.exists() and (local_path / "config.json").exists():
            model_name = str(local_path)
            print(f"Loading {label} model from local path: {model_name}")
        else:
            model_name = hf_fallback
            print(f"Local {label} model not found, using HuggingFace: {model_name}")
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.to(self.device)
        model.eval()
        print(f"[TIMING] {label} model loaded in {time.time() - t0:.1f}s")
        return tokenizer, model

    def _predict_batch(self, tokenizer, model, sentences: List[str], batch_size: int, label: str) -> List[int]:
        """Sorted-batch inference with dynamic padding. Returns integer predictions in original order."""
        encoded = tokenizer(sentences, truncation=True, max_length=256, add_special_tokens=True)
        lengths = [len(ids) for ids in encoded["input_ids"]]
        sorted_indices = sorted(range(len(sentences)), key=lambda i: lengths[i])
        n_batches = math.ceil(len(sentences) / batch_size)
        print(f"[TIMING] {label}: {len(sentences)} sentences, {n_batches} batches (dynpad)")
        sorted_preds = []
        for i in range(0, len(sorted_indices), batch_size):
            batch_indices = sorted_indices[i:i + batch_size]
            batch = [sentences[j] for j in batch_indices]
            inputs = tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=256,
            ).to(self.device)
            with torch.no_grad():
                logits = model(**inputs).logits
                sorted_preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
        all_preds = [0] * len(sentences)
        for rank, orig_idx in enumerate(sorted_indices):
            all_preds[orig_idx] = sorted_preds[rank]
        return all_preds

    @staticmethod
    def _normalize_uniqueness_scores(consensuality_scores):
        """IQR-based normalization: median-centered, clipped to [-1, 1]."""
        scores = consensuality_scores.copy()
        vals = scores.values
        median = np.median(vals)
        q25, q75 = np.percentile(vals, 25), np.percentile(vals, 75)
        iqr = q75 - q25
        if iqr > 0:
            scores = ((scores - median) / (iqr * 2)).clip(-1, 1)
        else:
            scores = scores * 0
        return scores

    def predict_polarity(self, sentences: List[str], batch_size: int = 32) -> Dict[str, Optional[str]]:
        """Predict polarity. Returns {sentence: "➕" | "➖" | None}."""
        if not sentences:
            return {}
        self._ensure_polarity()
        self.ensure_device()
        t0 = time.time()
        preds = self._predict_batch(self.polarity_tokenizer, self.polarity_model, sentences, batch_size, "Polarity")
        print(f"[TIMING] Polarity done in {time.time() - t0:.1f}s")
        emoji_map = {0: "➖", 1: None, 2: "➕"}
        return dict(zip(sentences, [emoji_map.get(p) for p in preds]))

    def predict_topic(self, sentences: List[str], batch_size: int = 32) -> Dict[str, Optional[str]]:
        """Predict topic. Returns {sentence: topic_label | None}."""
        if not sentences:
            return {}
        self._ensure_topic()
        self.ensure_device()
        t0 = time.time()
        preds = self._predict_batch(self.topic_tokenizer, self.topic_model, sentences, batch_size, "Topic")
        print(f"[TIMING] Topic done in {time.time() - t0:.1f}s")
        return dict(zip(sentences, [self.id2topic.get(p) for p in preds]))

    def predict_consensuality(
        self,
        *texts: str,
        rationality: float = 1.0,
        iterations: int = 1
    ) -> Dict[str, float]:
        """
        Predict consensuality using RSA reranking.
        Accepts 2+ review texts.
        Returns: {sentence: consensuality_score}
        """
        texts = [t for t in texts if t and t.strip()]
        if len(texts) < 2:
            return {}

        self.ensure_device()

        # Tokenize all reviews
        all_sentence_lists = [[s for s in glimpse_tokenizer(t) if s.strip()] for t in texts]

        # Filter noise per review IN DOCUMENT ORDER (the references-section
        # truncation inside the filter assumes it), then dedup order-preservingly.
        filtered_lists = [filter_and_clean_sentences(lst) for lst in all_sentence_lists]
        sentences = list(dict.fromkeys(s for fl in filtered_lists for s in fl))

        if not sentences:
            return {}

        # Run RSA reranking
        rsa_reranker = RSAReranking(
            self.rsa_model,
            self.rsa_tokenizer,
            candidates=sentences,
            source_texts=list(texts),
            device=str(self.device),
            rationality=rationality,
        )

        _, _, _, _, _, _, _, consensuality_scores = rsa_reranker.rerank(t=iterations)

        # Robust normalization: median-centered, IQR-scaled, clipped to [-1, 1]
        # This avoids outliers dominating the color scale
        scores = self._normalize_uniqueness_scores(consensuality_scores)
        return dict(scores)

    def predict_rsa_full(
        self,
        *texts: str,
        rationality: float = 1.0,
        iterations: int = 1,
        progress_callback=None,
    ) -> Dict:
        """
        Full RSA computation exposing all GLIMPSE math variables.

        Returns a dict with:
          uniqueness  — {sentence: normalized_score in [-1,1]}  (same as predict_consensuality)
          listener    — {sentence: {R1: prob, R2: prob, ...}}    L_t(d|s) distribution
          speaker     — {R1: {sentence: prob}, ...}              S_t(s|d) distribution
          best_rsa    — {R1: sentence, R2: sentence, ...}        most characteristic sentence per review
        """
        texts = [t for t in texts if t and t.strip()]
        if len(texts) < 2:
            return {}

        self.ensure_device()

        all_sentence_lists = [[s for s in glimpse_tokenizer(t) if s.strip()] for t in texts]
        # Same ordered-filter pattern as predict_consensuality (references
        # truncation in the filter must never see the shuffled pool).
        filtered_lists = [filter_and_clean_sentences(lst) for lst in all_sentence_lists]
        sentences = list(dict.fromkeys(s for fl in filtered_lists for s in fl))

        if not sentences:
            return {}

        rsa_reranker = RSAReranking(
            self.rsa_model,
            self.rsa_tokenizer,
            candidates=sentences,
            source_texts=list(texts),
            device=str(self.device),
            rationality=rationality,
            progress_callback=progress_callback,
        )

        best_rsa_arr, _, speaker_df, listener_df, _, _, _, consensuality_scores = \
            rsa_reranker.rerank(t=iterations)

        # --- Normalize uniqueness scores ---
        scores = self._normalize_uniqueness_scores(consensuality_scores)
        uniqueness = {s: float(v) for s, v in scores.items()}

        # --- Listener distribution L_t(d|s): exponentiate log-probs, normalize per column ---
        # listener_df shape: (N_reviews, K_sentences), values are log-probs
        listener_probs = np.exp(listener_df.values)  # (N, K)
        # Normalize columns so they sum to 1 per sentence
        col_sums = listener_probs.sum(axis=0, keepdims=True)
        col_sums = np.where(col_sums > 0, col_sums, 1.0)
        listener_probs = listener_probs / col_sums
        review_labels = [f"R{i+1}" for i in range(len(texts))]
        listener = {
            sent: {review_labels[i]: float(listener_probs[i, j]) for i in range(len(texts))}
            for j, sent in enumerate(listener_df.columns)
        }

        # --- Speaker distribution S_t(s|d): exponentiate log-probs, normalize per row ---
        # speaker_df shape: (N_reviews, K_sentences), values are log-probs
        speaker_probs = np.exp(speaker_df.values)  # (N, K)
        # Normalize rows so they sum to 1 per review
        row_sums = speaker_probs.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        speaker_probs = speaker_probs / row_sums
        speaker = {
            review_labels[i]: {sent: float(speaker_probs[i, j]) for j, sent in enumerate(speaker_df.columns)}
            for i in range(len(texts))
        }

        # --- best_rsa: most characteristic sentence per review ---
        best_rsa = {review_labels[i]: str(best_rsa_arr[i]) for i in range(len(best_rsa_arr))}

        return {
            "uniqueness": uniqueness,
            "listener": listener,
            "speaker": speaker,
            "best_rsa": best_rsa,
        }


def fetch_reviews_from_openreview_link(link: str) -> Tuple[List[str], str, str, str, str]:
    """
    Fetch reviews from an OpenReview link.

    Args:
        link: OpenReview forum link (e.g., https://openreview.net/forum?id=XXX)

    Returns:
        Tuple of (list of review texts, paper title, rebuttal JSON, AC guide URL,
        paper abstract). The abstract is "" when the venue doesn't expose one.

    Raises:
        ValueError: If link is invalid or no OpenReview access
        Exception: If fetching fails
    """
    print(f"[FETCH] Starting fetch for link: {link}")

    if not OPENREVIEW_AVAILABLE:
        print("[FETCH] ERROR: OpenReview library not available")
        raise ValueError(
            "OpenReview library not available. Install with: pip install openreview-py"
        )

    print("[FETCH] Step 1: Extracting forum ID from link...")
    # Extract forum ID from link (more permissive regex)
    match = re.search(r'id=([^&\s]+)', link)
    if not match:
        print("[FETCH] ERROR: Invalid link format")
        raise ValueError(f"Invalid OpenReview link format. Expected: https://openreview.net/forum?id=XXX")

    forum_id = match.group(1).strip()
    print(f"[FETCH] Forum ID extracted: {forum_id}")

    def _get_field(content, *field_names):
        """Extract a field from v1 (plain str) or v2 ({"value": str}) content dicts."""
        for field in field_names:
            val = content.get(field, None) if isinstance(content, dict) else None
            if val is None:
                continue
            if isinstance(val, dict):
                val = val.get('value', '')
            if val and isinstance(val, str):
                return val
        return None

    def _get_invitations(note):
        """Return all invitation strings for a note (v1: str, v2: list)."""
        inv = getattr(note, 'invitation', None) or ''
        invs = getattr(note, 'invitations', None) or []
        result = []
        if isinstance(inv, str) and inv:
            result.append(inv)
        if isinstance(invs, list):
            result.extend(invs)
        return result

    def _infer_iclr_ac_guide_url(notes):
        """Infer the ICLR AC guide URL from OpenReview invitation paths."""
        for note in notes:
            for invitation in _get_invitations(note):
                match = re.search(r'\bICLR\.cc/(\d{4})/Conference\b', invitation)
                if match:
                    year = match.group(1)
                    return f"https://iclr.cc/Conferences/{year}/ACGuide"
        return ""

    def _fetch_with_client(client, forum_id):
        """Fetch and parse notes. Returns (reviews, title, rebuttal_json, ac_guide_url, abstract)."""
        try:
            # v2 clients have get_all_notes; v1 has get_notes
            if hasattr(client, 'get_all_notes'):
                forum_notes = list(client.get_all_notes(forum=forum_id))
            else:
                forum_notes = client.get_notes(forum=forum_id)
        except Exception as api_error:
            print(f"[FETCH]   API call failed: {type(api_error).__name__}: {str(api_error)}")
            return None

        if not forum_notes:
            print(f"[FETCH]   No notes returned")
            return None

        print(f"[FETCH]   Got {len(forum_notes)} notes")
        ac_guide_url = _infer_iclr_ac_guide_url(forum_notes)
        if ac_guide_url:
            print(f"[FETCH]   ICLR AC guide inferred: {ac_guide_url}")

        # Extract title + abstract: prefer the root note (id == forum, the actual
        # submission). Invitation-pattern matching alone is unsafe on v2:
        # every reply lives under a ".../SubmissionNNNN/-/..." path, so e.g.
        # the Decision note ("Paper Decision") can match first.
        title = ""
        abstract = ""
        for note in forum_notes:
            note_id = getattr(note, 'id', None)
            note_forum = getattr(note, 'forum', None)
            if note_id and note_forum and note_id == note_forum:
                content = getattr(note, 'content', {})
                t = _get_field(content, 'title')
                abstract = _get_field(content, 'abstract') or ""
                if abstract:
                    print(f"[FETCH]   Abstract (root note): {len(abstract)} chars")
                if t:
                    title = t
                    print(f"[FETCH]   Title (root note): {title[:80]}")
                    break
        if not title:
            submission_patterns = ['Blind_Submission', '/Submission', 'submission', 'paper']
            all_invitations = []
            for note in forum_notes:
                invitations = _get_invitations(note)
                all_invitations.extend(invitations)
                inv_lower = [inv.lower() for inv in invitations]
                if any(p.lower() in inv for inv in inv_lower for p in submission_patterns):
                    content = getattr(note, 'content', {})
                    t = _get_field(content, 'title')
                    if t:
                        title = t
                        if not abstract:
                            abstract = _get_field(content, 'abstract') or ""
                        print(f"[FETCH]   Title: {title[:80]}")
                        break
            if not title:
                print(f"[FETCH]   No title found. Invitations seen: {all_invitations[:10]}")

        # Extract reviews. Older venues (v1) have a single flat "review"
        # field; modern venues (e.g. ICLR 2024+, v2) use structured fields.
        # Assemble the structured ones as "Label:\n<text>" sections — the
        # same format as the frozen study review files.
        structured_review_fields = [
            ('summary', 'Summary'),
            ('strengths', 'Strengths'),
            ('weaknesses', 'Weaknesses'),
            ('questions', 'Questions'),
            ('limitations', 'Limitations'),
        ]

        def _assemble_structured_review(content):
            parts = []
            for key, label in structured_review_fields:
                val = _get_field(content, key)
                if val and val.strip():
                    parts.append(f"{label}:\n{val.strip()}")
            return "\n\n".join(parts)

        reviews = []
        review_id_to_num = {}
        for note in forum_notes:
            invitations = _get_invitations(note)
            # Meta_Review/Decision also contain "Review"/"paper" — not reviews.
            if any(p in inv for inv in invitations for p in ['Meta_Review', 'Decision']):
                continue
            if any(p in inv for inv in invitations for p in ['Official_Review', 'Review', 'review']):
                content = getattr(note, 'content', {})
                text = _get_field(content, 'review', 'Review', 'text', 'content')
                if not (text and text.strip()):
                    text = _assemble_structured_review(content)
                if text and text.strip():
                    reviews.append(text.strip())
                    review_id_to_num[note.id] = len(reviews)
                    print(f"[FETCH]   Review {len(reviews)} found ({len(text)} chars)")

        if not reviews:
            print(f"[FETCH]   No reviews found — invitations present:")
            seen = {}
            for note in forum_notes:
                for inv in _get_invitations(note):
                    seen[inv] = seen.get(inv, 0) + 1
            for inv, count in seen.items():
                print(f"[FETCH]     {inv}: {count}")
            return None

        # Extract rebuttals
        rebuttals_structured = []
        for note in forum_notes:
            invitations = _get_invitations(note)
            if any(p in inv for inv in invitations for p in ['Official_Comment', 'Author_Comment', 'Comment']):
                sigs = getattr(note, 'signatures', []) or []
                if any('Authors' in sig for sig in sigs):
                    content = getattr(note, 'content', {})
                    text = _get_field(content, 'comment', 'rebuttal', 'title')
                    if text and text.strip():
                        replyto = getattr(note, 'replyto', None)
                        reply_num = review_id_to_num.get(replyto, None)
                        rebuttals_structured.append({"text": text.strip(), "reply_to": reply_num})

        rebuttal_text = json.dumps(rebuttals_structured) if rebuttals_structured else ""
        print(f"[FETCH]   {len(rebuttals_structured)} rebuttal(s) found")
        return reviews, title, rebuttal_text, ac_guide_url, abstract

    _browser_headers = {
        'Origin': 'https://openreview.net',
        'Referer': 'https://openreview.net/',
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
    }
    # Mutable box so _make_clients (a generator) can report the auth failure
    # reason back to the caller for a more accurate final error message.
    _auth_error = [None]

    def _make_clients():
        """Yield (label, client) pairs to try, with browser headers injected.

        Authenticated clients are tried first when credentials are available:
        some hosts (e.g. the Mila cluster) are bot-challenged by OpenReview
        for anonymous API access, and login bypasses the challenge. v2 covers
        modern venues (ICLR 2024+); v1 covers older papers, which were never
        migrated to v2 and return 0 notes there. Guest clients remain as
        fallback so a bad password never breaks fetching outright.
        """
        try:
            from dotenv import load_dotenv
            # override=True: a stale credential already exported in the shell
            # must not shadow a corrected value in .env (matches
            # fetch_iclr_data.py's load_dotenv call).
            load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
        except ImportError:
            pass
        username = (os.environ.get('OPENREVIEW_USERNAME') or '').strip()
        password = (os.environ.get('OPENREVIEW_PASSWORD') or '').strip()
        if username and password:
            try:
                client = openreview.api.OpenReviewClient(
                    baseurl='https://api2.openreview.net',
                    username=username, password=password)
                client.headers.update(_browser_headers)
                yield "v2 authenticated", client
            except Exception as e:
                print(f"[FETCH] v2 authenticated client init failed "
                      f"({type(e).__name__}: {e}); falling back to guest")
                _auth_error[0] = str(e)
            try:
                client = openreview.Client(
                    baseurl='https://api.openreview.net',
                    username=username, password=password)
                client.headers.update(_browser_headers)
                yield "v1 authenticated", client
            except Exception as e:
                print(f"[FETCH] v1 authenticated client init failed "
                      f"({type(e).__name__}: {e}); falling back to guest")
                _auth_error[0] = str(e)
        # Clear env vars for the guest attempts so openreview.Client doesn't
        # auto-read them and re-try the same (possibly bad) credentials.
        _saved = {k: os.environ.pop(k) for k in ('OPENREVIEW_USERNAME', 'OPENREVIEW_PASSWORD') if k in os.environ}
        try:
            for label, baseurl, cls in [
                ("v2 guest", 'https://api2.openreview.net', openreview.api.OpenReviewClient),
                ("v1 guest", 'https://api.openreview.net', openreview.Client),
            ]:
                try:
                    client = cls(baseurl=baseurl)
                    client.headers.update(_browser_headers)
                    yield label, client
                except Exception as e:
                    print(f"[FETCH] {label} client init failed: {e}")
        finally:
            os.environ.update(_saved)

    result = None
    for label, client in _make_clients():
        print(f"[FETCH] Trying {label}...")
        result = _fetch_with_client(client, forum_id)
        if result:
            print(f"[FETCH] {label} succeeded")
            break

    if result is None:
        if _auth_error[0]:
            raise ValueError(
                f"Could not fetch reviews for '{forum_id}'. "
                f"OpenReview rejected the configured credentials "
                f"(OPENREVIEW_USERNAME/OPENREVIEW_PASSWORD): {_auth_error[0]} "
                f"Check your .env values, and make sure no stale OPENREVIEW_* "
                f"variables are already exported in the shell (those take "
                f"precedence)."
            )
        raise ValueError(
            f"Could not fetch reviews for '{forum_id}'. "
            f"This paper's reviews may require an OpenReview account. "
            f"Set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD in your environment and restart the app."
        )

    reviews, title, rebuttal_text, ac_guide_url, abstract = result
    print(f"[FETCH] SUCCESS: {len(reviews)} reviews, title: {title[:50]}")
    return reviews, title, rebuttal_text, ac_guide_url, abstract
