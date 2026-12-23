"""
Shared app builder for ReView interface.

Extracts the Gradio Blocks construction from Demo.py into a configurable
factory function. Supports both full-highlight and no-highlight study
conditions, with optional JSONL interaction logging.
"""

import sys
import os.path
import threading
import time
import uuid
import json as _json
import html as _html
from pathlib import Path
from typing import Tuple, Dict, List, Optional

import torch
import numpy as np
import gradio as gr
import pandas as pd
import ast
from tqdm import tqdm

# ZeroGPU support for HuggingFace Spaces
try:
    import spaces
    _gpu = spaces.GPU
except ImportError:
    _gpu = lambda f: f  # no-op when not on HF Spaces

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

BASE_DIR = Path(__file__).resolve().parent.parent

from interface.constants import (
    MAX_PREPROCESSED_REVIEWS, MAX_INTERACTIVE_REVIEWS,
    DISPLAY_MODES, TOPIC_COLOR_MAP, TOPIC_HTML_COLORS,
    CUSTOM_CSS, EXAMPLES,
    FETCHING_HTML, POLARITY_PROGRESS_HTML, AGREEMENT_PROGRESS_HTML,
    POLARITY_LEGEND, TOPIC_LEGEND,
)
from interface.renderers import (
    build_review_card, format_common_themes, format_divergent_cards,
    format_rebuttal_plain, format_rebuttal_for_review, format_general_rebuttals,
    format_rebuttal_for_review_highlighted, format_general_rebuttals_highlighted,
    render_status, render_agreement_progress,
    review_toggle_html, rebuttal_toggle_html, jump_buttons_html,
    is_review_header,
)
from interface.study_config import StudyConfig
from interface.interaction_logger import InteractionLogger, JS_EVENT_BRIDGE

# Module-level storage for background thread state (avoids pickling issues with ZeroGPU)
_thread_states: Dict = {}

# Mirror of the in-progress study task, for the tab-close (`demo.unload`) handler,
# which cannot read the per-session gr.State. One study build == one participant
# at a time, so a single module-level record is sufficient.
_active_study_task: Dict = {}


# ---------------------------------------------------------------------------
# Dataset loading (shared across all conditions)
# ---------------------------------------------------------------------------

def _find_preprocessed_csv() -> Path:
    """Find the most recent preprocessed_scored_reviews_*.csv in the data dir."""
    data_dir = BASE_DIR / "data"
    candidates = sorted(data_dir.glob("preprocessed_scored_reviews_*.csv"))
    if candidates:
        return candidates[-1]
    return data_dir / "preprocessed_scored_reviews.csv"


def load_scored_reviews_with_rebuttals(csv_path: Path = None):
    """Load dataset with rebuttal metadata. Auto-detects CSV if no path given."""
    if csv_path is None:
        csv_path = _find_preprocessed_csv()

    if not csv_path.exists():
        return [], pd.DataFrame()

    df = pd.read_csv(csv_path)
    required_cols = {"year", "scored_dict"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        columns = list(df.columns)
        if len(columns) == 1 and str(columns[0]).startswith("version https://git-lfs.github.com/spec/v1"):
            raise RuntimeError(
                f"{csv_path} is a Git LFS pointer file, not the real scored-review CSV. "
                "Run `git lfs pull --include=study/study_data/study_scored_reviews.csv` "
                "from the repository root, or copy the real CSV into that path."
            )
        raise RuntimeError(
            f"{csv_path} is missing required column(s): {sorted(missing_cols)}. "
            f"Found columns: {columns}"
        )

    tqdm.pandas(desc="Parsing scored_dict")
    df["scored_dict"] = df["scored_dict"].progress_apply(ast.literal_eval)

    if "metadata" in df.columns:
        df["metadata"] = df["metadata"].progress_apply(
            lambda x: ast.literal_eval(x) if pd.notna(x) and x != '{}' else {}
        )
    else:
        df["metadata"] = [{}] * len(df)

    years = df["year"].tolist()
    return years, df


def _load_paper_info() -> Tuple[dict, dict]:
    """Load paper titles and abstracts from the raw data CSVs, keyed by id."""
    titles, abstracts = {}, {}
    for csv in sorted((BASE_DIR / "data").glob("all_reviews_*.csv")):
        try:
            header = pd.read_csv(csv, nrows=0).columns
            cols = [c for c in ("id", "paper_title", "abstract") if c in header]
            if "id" not in cols:
                continue
            df_raw = pd.read_csv(csv, usecols=cols)
            for _, row in df_raw.iterrows():
                rid = row["id"]
                if "paper_title" in cols and rid not in titles and pd.notna(row["paper_title"]):
                    titles[rid] = str(row["paper_title"])
                if "abstract" in cols and rid not in abstracts and pd.notna(row["abstract"]):
                    abstracts[rid] = str(row["abstract"])
        except Exception:
            pass
    return titles, abstracts


# Load demo dataset once at module level. Study builds override this in
# build_review_app via config.data_csv, so an empty demo dataset is only an
# error once the config is resolved (checked in build_review_app).
_years_new, _df_new = load_scored_reviews_with_rebuttals()
years, all_scored_reviews_df = _years_new, _df_new
_paper_titles, _paper_abstracts = _load_paper_info()


# ---------------------------------------------------------------------------
# Pre-processed tab helpers
# ---------------------------------------------------------------------------

def get_preprocessed_scores(year):
    scored_reviews = all_scored_reviews_df[all_scored_reviews_df["year"] == year]["scored_dict"].iloc[0]
    return scored_reviews


def get_preprocessed_metadata(year):
    row = all_scored_reviews_df[all_scored_reviews_df["year"] == year]
    if "metadata" in row.columns and not row.empty:
        meta = row["metadata"].iloc[0]
        return meta if isinstance(meta, dict) else {}
    return {}


# ---------------------------------------------------------------------------
# Interactive tab: model initialization (lazy)
# ---------------------------------------------------------------------------

from interface.interactive_processor import InteractiveReviewProcessor
from dependencies.sentence_filter import (
    is_noise_sentence, filter_and_clean_sentences,
    HIGHLIGHT_THRESHOLD,
)

_interactive_processor = None


def get_interactive_processor():
    """Lazy-load the processor to avoid duplicate model loading."""
    global _interactive_processor
    if _interactive_processor is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _interactive_processor = InteractiveReviewProcessor(device=device)
    return _interactive_processor


@_gpu
def _gpu_predict_polarity_topic(sentences: List[str]) -> Tuple[Dict, Dict]:
    """Run polarity + topic inference on GPU. Decorated with @spaces.GPU for ZeroGPU."""
    processor = get_interactive_processor()
    processor.ensure_device()
    polarity_map = processor.predict_polarity(sentences)
    topic_map = processor.predict_topic(sentences)
    return polarity_map, topic_map


@_gpu
def _gpu_predict_topic(sentences: List[str]) -> Dict:
    """Local topic inference only (Gemini mode keeps topic local — see _classify_dispatch)."""
    processor = get_interactive_processor()
    processor.ensure_device()
    return processor.predict_topic(sentences)


# --- Backend dispatch for polarity/topic (public demo only) ---------------
# In "Gemini" mode ONLY polarity is offloaded to the API (gemini-3.1-flash-lite);
# topic ALWAYS runs on the local fine-tuned SciDeBERTa, which beat Gemini
# flash-tier on DISAPERE topic (local macro F1 0.357 vs 0.31/0.29 on the 300-row
# check; the full-test local figure is 0.478). RSA never goes through here. Study
# variants never select "gemini", so gemini_backend is never imported there.
_GEMINI_FALLBACK_NOTICE = (
    "⚠ Gemini was unavailable, so polarity was computed locally."
)
_GEMINI_KEY_MISSING_NOTICE = (
    "⚠ No Gemini API key configured — polarity was computed locally."
)

# --- Agreement view notices (claim-matching overhaul) ----------------------
# The verified agreement view needs the Gemini claim matcher; on the local
# backend (or Gemini failure) we show the legacy RSA approximation and say so.
_AGREEMENT_LOCAL_NOTICE_HTML = (
    '<div style="background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;'
    'padding:8px 12px;margin-bottom:8px;font-size:0.85em;color:#1e40af;">'
    'ℹ️ Local mode: Agreement shows the RSA <b>approximation</b> (may miss agreements '
    'phrased differently). Switch the backend to "Gemini (cloud)" for verified '
    'cross-reviewer claim matching.</div>'
)
_AGREEMENT_FALLBACK_NOTICE_HTML = (
    '<div style="background:#fffbeb;border:1px solid #fde68a;border-radius:8px;'
    'padding:8px 12px;margin-bottom:8px;font-size:0.85em;color:#92400e;">'
    '⚠ Gemini was unavailable — Agreement fell back to the local RSA approximation.</div>'
)
# The Responses view needs the Gemini concern<->response matcher; when it fails
# we show the reviews/rebuttal plain and say so.
_RESPONSES_FALLBACK_NOTICE_HTML = (
    '<div style="background:#fffbeb;border:1px solid #fde68a;border-radius:8px;'
    'padding:8px 12px;margin-bottom:8px;font-size:0.85em;color:#92400e;">'
    '⚠ Gemini was unavailable — concern/response matching could not be computed; '
    'showing the reviews and rebuttal without links.</div>'
)


def _backend_key(radio_value) -> str:
    """Map the toggle's display string to a backend key."""
    return "gemini" if radio_value == "Gemini (cloud)" else "local"


def _classify_dispatch(sentences, backend, local_fn, local_topic_fn=None):
    """Return (polarity_map, topic_map, notice).

    `local_fn(sentences) -> (polarity_map, topic_map)` is the caller's full local
    path; `local_topic_fn(sentences) -> topic_map` is its topic-only local path
    (both kept distinct so the ZeroGPU-decorated sync path and the plain
    background-thread path each use their own).

    Topic is ALWAYS computed locally (fine-tuned SciDeBERTa beats Gemini flash-tier
    on DISAPERE topic). In "gemini" mode only POLARITY is offloaded, and it runs
    concurrently with the local topic pass. A Gemini polarity failure/missing key
    falls back to the full local path and surfaces a notice.
    """
    if backend == "gemini":
        topic_fn = local_topic_fn or (lambda s: local_fn(s)[1])
        try:
            from concurrent.futures import ThreadPoolExecutor
            from interface import gemini_backend as gb
            if gb.gemini_available():
                # Gemini polarity and local topic are independent — run them
                # concurrently so the user waits one round-trip, not two. A
                # polarity failure falls through to the all-local path below.
                with ThreadPoolExecutor(max_workers=2) as ex:
                    pol_future = ex.submit(gb.predict_polarity_gemini, sentences)
                    top_future = ex.submit(topic_fn, sentences)
                    pol, top = pol_future.result(), top_future.result()
                return pol, top, ""
            notice = _GEMINI_KEY_MISSING_NOTICE
        except Exception as e:  # import error, API error, timeout — degrade gracefully
            print(f"[GEMINI] polarity classification failed, falling back to local: {e}")
            notice = _GEMINI_FALLBACK_NOTICE
        pol, top = local_fn(sentences)
        return pol, top, notice
    pol, top = local_fn(sentences)
    return pol, top, ""


# Full-screen session gate for study builds: moderator enters the participant
# ID and starts/ends tasks. Overlay CSS keeps the underlying review UI intact
# (no re-layout) while making it unreachable until a task is started.
_STUDY_GATE_CSS = """
#study-gate {position:fixed; inset:0; background:#f3f4f6; z-index:20000; overflow:auto; padding:6vh 16px;}
#study-gate .study-gate-inner {max-width:540px; margin:0 auto; background:white;
    border:1px solid #e5e7eb; border-radius:12px; padding:28px !important; position:relative; z-index:1;}
#study-settings-panel {max-width:640px; margin:0 auto; background:#fffbeb; border:1px solid #fde68a;
    border-radius:8px; padding:18px !important;}
#study-settings-panel .study-settings-label {font-size:0.86em; color:#6b7280; font-weight:600;
    text-transform:uppercase; letter-spacing:0;}
#study-settings-panel .study-settings-value {font-size:1.35em; color:#111827; font-weight:700; margin-top:4px;}
#study-settings-panel .study-elapsed-value {font-variant-numeric:tabular-nums;}
"""


def _render_ac_guide_link(ac_guide_url: str) -> str:
    """Render a compact external link to the inferred ICLR Area Chair guide."""
    if not ac_guide_url or not ac_guide_url.strip():
        return ""

    safe_url = _html.escape(ac_guide_url.strip(), quote=True)
    parts = ac_guide_url.strip("/").split("/")
    year = parts[-2] if len(parts) >= 2 and parts[-1] == "ACGuide" else ""
    payload = {"conference": "ICLR"}
    if year:
        payload["year"] = year
    payload_attr = _html.escape(_json.dumps(payload), quote=True)

    return (
        f'<a class="ac-guide-link" href="{safe_url}" target="_blank" rel="noopener noreferrer" '
        f'data-log-event="ac_guide_click" data-log-payload="{payload_attr}" '
        'style="display:inline-flex;align-items:center;justify-content:center;'
        'min-height:42px;box-sizing:border-box;width:100%;padding:0 14px;'
        'border:1px solid #d1d5db;border-radius:8px;background:#f9fafb;'
        'color:#374151;text-decoration:none;font-weight:600;font-size:0.95em;'
        'white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">'
        'Area Chair Guide</a>'
    )


def _render_review_bottom_nav(active_count: int, prefix: str, include_rebuttal_toggle: bool) -> str:
    """Render the fixed bottom review navigation bar shared by both review tabs."""
    right_buttons = [review_toggle_html()]
    if include_rebuttal_toggle:
        right_buttons.append(rebuttal_toggle_html())

    return (
        '<div class="review-bottom-nav">'
        '<div class="review-bottom-nav-inner">'
        '<span style="font-size:0.78em;color:#6b7280;white-space:nowrap;">Jump to:</span>'
        + jump_buttons_html(active_count, prefix=prefix)
        + '<span style="flex:1;"></span>'
        + "".join(right_buttons)
        + '</div></div>'
    )


def _render_preprocessed_summary(current_id: str, paper_title: str, current_index: int, total: int) -> str:
    """Render the pre-processed paper title and navigation metadata with tight spacing."""
    safe_id = _html.escape(current_id, quote=True)
    safe_title = _html.escape(paper_title.strip() if paper_title else "Submission")
    submission_count = _html.escape(f"{current_index + 1} of {total} submissions")
    return (
        '<div class="prep-paper-summary">'
        f'<div class="prep-paper-summary-title">{safe_title}</div>'
        '<div class="prep-paper-summary-meta">'
        f'<a href="{safe_id}" target="_blank" rel="noopener noreferrer">View on OpenReview</a>'
        '<span>&middot;</span>'
        f'<span>({submission_count})</span>'
        '</div>'
        '</div>'
    )


def _review_html(**kwargs):
    """Full-bleed HTML host for review / abstract / rebuttal cards.

    container=False + padding=False removes Gradio's block wrapper padding,
    which otherwise insets the card ~10px and makes review boxes narrower than
    the Abstract. Routing every card host through here keeps all boxes on the
    exact same left/right edges in both tabs.
    """
    return gr.HTML(container=False, padding=False, **kwargs)


def _render_paper_abstract(abstract: str) -> str:
    """Render the collapsible paper abstract shown above the reviews.

    The <summary> carries data-log-event so expand/collapse clicks reach the
    JS event bridge in study builds (logged as 'abstract_toggle').
    """
    text = (abstract or "").strip()
    if not text:
        return ""
    return (
        '<details class="prep-paper-abstract" open>'
        '<summary data-log-event="abstract_toggle">Abstract</summary>'
        f'<div class="prep-paper-abstract-body">{_html.escape(text)}</div>'
        '</details>'
    )


def _format_elapsed_seconds(elapsed_seconds: float) -> str:
    """Format task elapsed time as MM:SS, or HH:MM:SS after one hour."""
    total_seconds = max(0, int(elapsed_seconds))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _render_study_elapsed_html(start_time: Optional[float] = None) -> str:
    """Render the study elapsed-time counter target updated by client-side JS."""
    if start_time:
        start_ms = int(start_time * 1000)
        elapsed = _format_elapsed_seconds(time.time() - start_time)
        data_attr = f' data-study-start-ms="{start_ms}"'
    else:
        elapsed = "00:00"
        data_attr = ""

    return (
        '<div class="study-settings-block">'
        '<div class="study-settings-label">Elapsed Time</div>'
        f'<div class="study-settings-value study-elapsed-value"{data_attr}>{elapsed}</div>'
        '</div>'
    )


def fetch_openreview_reviews(link: str):
    """Fetch reviews from OpenReview link and populate the textboxes."""
    print(f"\n[DEMO] fetch_openreview_reviews called with link: {link}")

    if not link.strip():
        raise gr.Error("Please paste a valid OpenReview link before fetching.")

    try:
        from interface.interactive_processor import fetch_reviews_from_openreview_link
        reviews, title, rebuttal, ac_guide_url, abstract = fetch_reviews_from_openreview_link(link)
        print(f"[DEMO] Got {len(reviews)} reviews from fetch function")

        while len(reviews) < MAX_INTERACTIVE_REVIEWS:
            reviews.append("")
        reviews = reviews[:MAX_INTERACTIVE_REVIEWS]

        num_reviews = len([r for r in reviews if r.strip()])
        status = render_status(f"Fetched {num_reviews} reviews for: {title}", "success")
        return (*reviews, title, rebuttal, ac_guide_url, abstract, status)

    except gr.Error:
        raise
    except ValueError as e:
        raise gr.Error(str(e))
    except Exception as e:
        error_msg = str(e)
        print(f"[DEMO] Exception caught: {type(e).__name__}: {error_msg}")

        if "openreview" in error_msg.lower():
            suggestion = " Try: pip install openreview-py"
        elif "connection" in error_msg.lower() or "timeout" in error_msg.lower():
            suggestion = " Check your internet connection."
        else:
            suggestion = ""

        raise gr.Error(f"{error_msg}{suggestion}")


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_review_app(config: StudyConfig) -> gr.Blocks:
    """Build the ReView Gradio app for the given study configuration.

    Returns a gr.Blocks instance ready to .launch().
    """
    highlights = config.highlights_enabled
    study_mode = getattr(config, "study_mode", False)
    logger = InteractionLogger(config)

    # --- Dataset resolution (study builds read from a separate location) ---
    global years, all_scored_reviews_df
    data_csv = getattr(config, "data_csv", None)
    if data_csv is not None:
        _y_override, _df_override = load_scored_reviews_with_rebuttals(Path(data_csv))
        if _df_override.empty:
            raise FileNotFoundError(
                f"Study dataset not found or empty: {data_csv}\n"
                "Run: python pipeline/preprocess_study_papers.py"
            )
        years, all_scored_reviews_df = _y_override, _df_override
    if all_scored_reviews_df.empty:
        raise FileNotFoundError(
            "No preprocessed dataset found. Run the pipeline first (./pipeline/process_new_data.sh)."
        )

    # --- Theme (force light-mode colors in dark mode) ---
    _theme = gr.themes.Default()
    _dark_overrides = {}
    for _attr in dir(_theme):
        if _attr.endswith('_dark') and not _attr.startswith('_'):
            _light_attr = _attr[:-5]
            _light_val = getattr(_theme, _light_attr, None)
            if _light_val is not None:
                _dark_overrides[_attr] = _light_val
    _theme.set(**_dark_overrides)

    # --- JS: back-to-top button + radio grey-out + event bridge ---
    app_js = r"""() => {
        var btn = document.createElement('button');
        btn.id = 'back-to-top-btn';
        btn.textContent = '\u2191 Top';
        btn.onclick = function() {
            window.scrollTo({top: 0, behavior: 'smooth'});
            document.documentElement.scrollTop = 0;
            document.body.scrollTop = 0;
            var els = document.querySelectorAll('.gradio-container, main, .contain, .main');
            for (var i = 0; i < els.length; i++) els[i].scrollTop = 0;
        };
        document.body.appendChild(btn);
        function getMaxScroll() {
            var y = window.pageYOffset || document.documentElement.scrollTop || document.body.scrollTop || 0;
            var els = document.querySelectorAll('.gradio-container, main, .contain, .main');
            for (var i = 0; i < els.length; i++) {
                if (els[i].scrollTop > y) y = els[i].scrollTop;
            }
            return y;
        }
        document.addEventListener('scroll', function() {
            btn.style.display = getMaxScroll() > 400 ? '' : 'none';
        }, true);
        setInterval(function() {
            btn.style.display = getMaxScroll() > 400 ? '' : 'none';
        }, 500);
"""

    if highlights:
        # Gray-out radio choices containing hourglass while processing
        app_js += r"""
        var _prevRadio = 'No Highlighting';
        setInterval(function() {
            var labels = document.querySelectorAll('.no-border-row label input[type=radio]');
            labels.forEach(function(inp) {
                var lbl = inp.closest('label') || inp.parentElement;
                var txt = (lbl && lbl.textContent) || '';
                if (txt.indexOf('\u23f3') !== -1) {
                    lbl.style.opacity = '0.4';
                    lbl.style.pointerEvents = 'none';
                    lbl.title = 'Still computing\u2026';
                } else {
                    lbl.style.opacity = '';
                    lbl.style.pointerEvents = '';
                    lbl.title = '';
                }
            });
        }, 300);

        // Pin the topic/polarity legend to the top once scrolled past it.
        // CSS position:sticky does not stick through Gradio's scroll-container
        // ancestors, so we toggle position:fixed via JS instead, using a
        // zero-height sentinel inserted just before each legend host as a
        // stable in-flow reference point (immune to the legend leaving flow).
        function setupLegendPin() {
            document.querySelectorAll('.sticky-legend-host').forEach(function(el) {
                var p = el.previousElementSibling;
                if (p && p.classList.contains('legend-sentinel')) return;
                var s = document.createElement('div');
                s.className = 'legend-sentinel';
                el.parentNode.insertBefore(s, el);
            });
        }
        function updateLegendPin() {
            document.querySelectorAll('.sticky-legend-host').forEach(function(el) {
                var s = el.previousElementSibling;
                if (!s || !s.classList.contains('legend-sentinel')) return;
                var pinned = el.classList.contains('legend-pinned');
                if (el.offsetParent === null && !pinned) return;
                var pin = s.getBoundingClientRect().top <= 0;
                if (pin && !pinned) {
                    s.style.height = el.offsetHeight + 'px';
                    el.classList.add('legend-pinned');
                } else if (!pin && pinned) {
                    s.style.height = '0px';
                    el.classList.remove('legend-pinned');
                }
            });
        }
        document.addEventListener('scroll', updateLegendPin, true);
        setInterval(function() { setupLegendPin(); updateLegendPin(); }, 300);

        // Responses view: cross-highlight a concern and its response(s).
        // Delegated on document so it survives Gradio re-renders; matches by
        // data-link-ids token (~=) so it works symmetrically across the review
        // card and the Author Response <details>, and tolerates duplicate
        // sentence ids across hidden mode components.
        document.addEventListener('mouseover', function(e) {
            var el = e.target.closest && e.target.closest('[data-link-ids]');
            if (!el) return;
            var ids = (el.getAttribute('data-link-ids') || '').split(' ');
            ids.forEach(function(id) {
                if (!id) return;
                document.querySelectorAll('[data-link-ids~="' + id + '"]').forEach(function(n) {
                    n.classList.add('concern-hover');
                });
            });
        });
        document.addEventListener('mouseout', function(e) {
            if (e.target.closest && e.target.closest('[data-link-ids]')) {
                document.querySelectorAll('.concern-hover').forEach(function(n) {
                    n.classList.remove('concern-hover');
                });
            }
        });
"""

    if study_mode:
        app_js += r"""
        function formatStudyElapsed(totalSeconds) {
            totalSeconds = Math.max(0, Math.floor(totalSeconds));
            var hours = Math.floor(totalSeconds / 3600);
            var minutes = Math.floor((totalSeconds % 3600) / 60);
            var seconds = totalSeconds % 60;
            var two = function(n) { return String(n).padStart(2, '0'); };
            if (hours > 0) return two(hours) + ':' + two(minutes) + ':' + two(seconds);
            return two(minutes) + ':' + two(seconds);
        }
        function updateStudyElapsed() {
            var el = document.querySelector('#study-elapsed-time [data-study-start-ms]');
            if (!el) return;
            var startMs = parseInt(el.getAttribute('data-study-start-ms') || '0', 10);
            if (!startMs) {
                el.textContent = '00:00';
                return;
            }
            el.textContent = formatStudyElapsed((Date.now() - startMs) / 1000);
        }
        setInterval(updateStudyElapsed, 1000);
        updateStudyElapsed();
        window.addEventListener('beforeunload', function (e) {
            var gate = document.querySelector('#study-gate');
            var taskActive = gate && (gate.offsetParent === null); // gate hidden => task running
            if (taskActive) { e.preventDefault(); e.returnValue = ''; }
        });
"""

    # JS event bridge for logging HTML-only controls
    if config.logging_enabled:
        app_js += "\n" + JS_EVENT_BRIDGE + "\n"

    app_js += "}"  # close the outer () => { ... }

    # ------------------------------------------------------------------
    # BUILD THE BLOCKS
    # ------------------------------------------------------------------

    with gr.Blocks(
        title="Human Evaluation Study",
        css=CUSTOM_CSS + (_STUDY_GATE_CSS if study_mode else ""),
        theme=_theme,
        js=app_js,
    ) as demo:

        # Hidden textbox sink for JS event bridge (logging)
        if config.logging_enabled:
            js_event_sink = gr.Textbox(visible=False, elem_id="js-event-sink")

        # ==============================================================
        # STUDY SESSION GATE (study builds only)
        # ==============================================================
        if study_mode:
            with gr.Column(elem_id="study-gate", visible=True) as study_gate:
                with gr.Column(elem_classes=["study-gate-inner"]):
                    gr.Markdown("## Study Session Control")
                    _cond_label = "Highlighted" if highlights else "No Highlighting"
                    gr.Markdown(f"**Condition:** {_cond_label} &nbsp;·&nbsp; *moderator use only*")
                    gate_pid = gr.Textbox(label="Participant ID", placeholder="e.g., P01", max_lines=1)
                    gate_task = gr.Radio(choices=list(years), label="Task / Submission")
                    gate_start_btn = gr.Button("Start Task", variant="primary")
                    gate_status = gr.HTML("", visible=False)

        # ==============================================================
        # PRE-PROCESSED TAB
        # ==============================================================
        with gr.Tab("Reviews" if study_mode else "Pre-processed Reviews", elem_classes=["results-compact"]):
            if not years:
                raise ValueError("No years available in new dataset")
            initial_year = years[0]
            initial_scored_reviews = get_preprocessed_scores(initial_year)
            initial_review_ids = list(initial_scored_reviews.keys())
            initial_review = initial_scored_reviews[initial_review_ids[0]]
            number_of_displayed_reviews = len(initial_scored_reviews[initial_review_ids[0]])
            initial_metadata = get_preprocessed_metadata(initial_year)
            initial_state = {
                "year_choice": initial_year,
                "scored_reviews_for_year": initial_scored_reviews,
                "review_ids": initial_review_ids,
                "current_review_index": 0,
                "current_review": initial_review,
                "number_of_displayed_reviews": number_of_displayed_reviews,
                "metadata_for_year": initial_metadata,
                "study_participant_id": "",
                "study_task_start_time": None,
            }
            state = gr.State(initial_state)

            def update_review_display(state, score_type):
                # In no-highlight mode, force plain display
                if not highlights:
                    score_type = "No Highlighting"

                review_ids = state["review_ids"]
                current_index = state["current_review_index"]
                current_review = state["scored_reviews_for_year"][review_ids[current_index]]

                show_polarity = score_type == "Polarity"
                show_consensuality = score_type == "Agreement"
                show_topic = score_type == "Topic"
                show_responses = score_type == "Responses"

                if show_polarity:
                    color_map = {"➕": "#d4fcd6", "➖": "#fcd6d6"}
                elif show_topic:
                    color_map = TOPIC_COLOR_MAP
                elif show_consensuality:
                    color_map = None
                else:
                    color_map = {}

                current_id = review_ids[current_index]
                paper_meta = state.get("metadata_for_year", {}).get(current_id, {})
                if not isinstance(paper_meta, dict):
                    paper_meta = {}
                paper_title = _paper_titles.get(current_id, "") or paper_meta.get("paper_title", "")
                paper_summary_html = _render_preprocessed_summary(
                    current_id, paper_title, current_index, len(state["review_ids"])
                )
                paper_abstract_html = _render_paper_abstract(
                    _paper_abstracts.get(current_id, "") or paper_meta.get("abstract", "")
                )
                # AC guide year: prefer per-submission metadata (study datasets
                # key rows by task label, not year), fall back to the row key.
                _guide_year = state["year_choice"]
                _meta_for_guide = state.get("metadata_for_year", {}).get(current_id, {})
                if isinstance(_meta_for_guide, dict) and _meta_for_guide.get("iclr_year"):
                    _guide_year = _meta_for_guide["iclr_year"]
                prep_ac_guide_url = f"https://iclr.cc/Conferences/{_guide_year}/ACGuide"
                prep_ac_guide_html = _render_ac_guide_link(prep_ac_guide_url)

                number_of_displayed_reviews = len(current_review)
                review_updates = []
                rebuttal_updates = []
                consensuality_dict = {}

                _kl_median, _kl_iqr = 0.0, 0.0
                if show_consensuality:
                    all_raw_scores = []
                    for review_data in current_review:
                        if isinstance(review_data, dict) and "sentences" in review_data:
                            items = review_data["sentences"].items()
                        else:
                            items = review_data.items() if isinstance(review_data, dict) else []
                        for _, metadata in items:
                            all_raw_scores.append(metadata.get("consensuality", 0.0))
                    if all_raw_scores:
                        arr = np.array(all_raw_scores)
                        _kl_median = float(np.median(arr))
                        q25, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
                        _kl_iqr = q75 - q25

                review_sentence_lists = []
                review_items_cache = []
                prep_polarity_map = {}
                prep_topic_map = {}
                for idx in range(number_of_displayed_reviews):
                    review_data = current_review[idx]
                    rebuttal_html = ""
                    if isinstance(review_data, dict) and "sentences" in review_data:
                        review_item = list(review_data["sentences"].items())
                        rebuttal_html = format_rebuttal_plain(review_data.get("rebuttal", ""))
                    else:
                        review_item = list(review_data.items())
                    review_sentence_lists.append([s for s, _ in review_item])
                    review_items_cache.append((review_item, rebuttal_html))

                    for sent, meta in review_item:
                        if not isinstance(meta, dict):
                            continue
                        pol_val = meta.get("polarity")
                        if pol_val == 0:
                            prep_polarity_map[sent] = "➖"
                        elif pol_val == 2:
                            prep_polarity_map[sent] = "➕"
                        topic = meta.get("topic")
                        if topic and topic != "NONE":
                            prep_topic_map[sent] = topic

                prep_listener = None
                prep_speaker = None
                prep_agreement = None  # claim-matching map; None => legacy RSA view
                if show_consensuality:
                    for idx in range(number_of_displayed_reviews):
                        review_item, _ = review_items_cache[idx]
                        for sentence, metadata in review_item:
                            raw = metadata.get("consensuality", 0.0)
                            if _kl_iqr > 0:
                                score = max(-1.0, min(1.0, (raw - _kl_median) / (_kl_iqr * 2)))
                            else:
                                score = 0.0
                            if not is_noise_sentence(sentence) and abs(score) >= HIGHLIGHT_THRESHOLD:
                                consensuality_dict[sentence] = score

                    meta_for_year = state.get("metadata_for_year", {})
                    submission_meta = meta_for_year.get(current_id, {})
                    if isinstance(submission_meta, dict):
                        rsa_data = submission_meta.get("rsa", {})
                        if rsa_data:
                            prep_listener = rsa_data.get("listener")
                            prep_speaker = rsa_data.get("speaker")
                        # Precomputed claim groups (study CSV / future demo CSVs)
                        # select the evidence-based renderer; datasets without
                        # them (older demo CSVs) keep the legacy RSA view.
                        claim_groups = submission_meta.get("claim_groups")
                        if claim_groups:
                            from interface.claim_matcher import sentence_agreement_map
                            prep_agreement = sentence_agreement_map(claim_groups)

                # Responses view: precomputed concern<->response links (study CSV).
                # Both maps key on sentence text; the submission-level rebuttal is the
                # source the links were computed from, so highlight that (not the
                # per-review plain strings used by the other modes).
                prep_review_cmap = None
                prep_rebuttal_cmap = None
                prep_rebuttal_src = ""
                prep_responses_notice = ""
                if show_responses and isinstance(paper_meta, dict):
                    prep_rebuttal_src = paper_meta.get("rebuttal", "") or ""
                    concern_links = paper_meta.get("concern_links")
                    if concern_links:
                        from interface.rebuttal_matcher import concern_link_maps
                        prep_review_cmap, prep_rebuttal_cmap = concern_link_maps(concern_links)
                    else:
                        prep_responses_notice = (
                            '<div style="background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;'
                            'padding:8px 12px;margin-bottom:8px;font-size:0.85em;color:#1e40af;">'
                            'ℹ️ No linked author responses for this paper.</div>'
                        )

                agreement_updates = []
                divergent_per_review = {}
                if show_consensuality and prep_listener and prep_speaker and consensuality_dict:
                    divergent_per_review = format_divergent_cards(
                        consensuality_dict, review_sentence_lists, prep_listener, prep_speaker,
                        polarity_map=prep_polarity_map, topic_map=prep_topic_map,
                    )

                for i in range(MAX_PREPROCESSED_REVIEWS):
                    if i < number_of_displayed_reviews:
                        review_item, rebuttal_html = review_items_cache[i]

                        review_updates.append(
                            gr.update(
                                visible=False,
                                value=[],
                                show_legend=False,
                                color_map=color_map,
                                key=f"updated_{score_type}_{i}"
                            )
                        )

                        review_label = f"Review {i + 1}"
                        if show_consensuality:
                            html_content = build_review_card(
                                review_label,
                                sentences=[s for s, _ in review_item],
                                uniqueness=consensuality_dict,
                                listener=prep_listener, speaker=prep_speaker,
                                num_reviews=number_of_displayed_reviews,
                                agreement=prep_agreement,
                                divergent_html=divergent_per_review.get(i, ""),
                                rebuttal_html=rebuttal_html,
                            )
                        elif show_responses:
                            reb_hl = format_rebuttal_for_review_highlighted(
                                prep_rebuttal_src, i + 1, prep_rebuttal_cmap
                            )
                            if prep_review_cmap is not None:
                                html_content = build_review_card(
                                    review_label,
                                    sentences=[s for s, _ in review_item],
                                    concern_map=prep_review_cmap,
                                    rebuttal_html=reb_hl or rebuttal_html,
                                )
                            else:  # no links for this paper — plain cards + info note
                                html_content = build_review_card(
                                    review_label, review_items=review_item, mode="plain",
                                    rebuttal_html=reb_hl or rebuttal_html,
                                )
                            if i == 0 and prep_responses_notice:
                                html_content = prep_responses_notice + html_content
                        else:
                            m = "polarity" if show_polarity else ("topic" if show_topic else "plain")
                            html_content = build_review_card(
                                review_label, review_items=review_item, mode=m,
                                rebuttal_html=rebuttal_html,
                            )

                        agreement_updates.append(gr.update(visible=True, value=html_content))
                        rebuttal_updates.append(gr.update(visible=False, value=""))
                    else:
                        review_updates.append(
                            gr.update(
                                visible=False,
                                value=[],
                                show_legend=False,
                                color_map=color_map,
                                key=f"updated_{score_type}_{i}"
                            )
                        )
                        agreement_updates.append(gr.update(visible=False, value=""))
                        rebuttal_updates.append(gr.update(visible=False, value=""))

                general_rebuttal_update = gr.update(visible=False, value="")
                if show_responses and prep_rebuttal_cmap is not None:
                    gen_hl = format_general_rebuttals_highlighted(prep_rebuttal_src, prep_rebuttal_cmap)
                    if gen_hl:
                        general_rebuttal_update = gr.update(visible=True, value=gen_hl)

                if show_consensuality:
                    most_common_html = format_common_themes(
                        review_sentence_lists, prep_polarity_map, prep_topic_map,
                        speaker=prep_speaker, uniqueness=consensuality_dict if consensuality_dict else None,
                        listener=prep_listener,
                    )
                    most_common_visibility = gr.update(visible=True, value=most_common_html)
                    most_unique_visibility = gr.update(visible=False, value="")
                    opinions_row_visibility = gr.update(visible=True)
                else:
                    most_common_visibility = gr.update(visible=False, value="")
                    most_unique_visibility = gr.update(visible=False, value="")
                    opinions_row_visibility = gr.update(visible=False)

                if show_polarity:
                    topic_color_map_visibility = gr.update(visible=True, value=POLARITY_LEGEND)
                elif show_topic:
                    topic_color_map_visibility = gr.update(visible=True, value=TOPIC_LEGEND)
                else:
                    topic_color_map_visibility = gr.update(visible=False, value="")

                has_any_rebuttal = any(
                    rebuttal_html
                    for _, rebuttal_html in review_items_cache
                )
                toggle_bar_html = _render_review_bottom_nav(
                    number_of_displayed_reviews,
                    prefix="pre",
                    include_rebuttal_toggle=has_any_rebuttal,
                )
                toggle_bar_update = gr.update(visible=True, value=toggle_bar_html)

                return (
                    paper_summary_html,
                    prep_ac_guide_html,
                    paper_abstract_html,
                    *review_updates,
                    *agreement_updates,
                    opinions_row_visibility,
                    most_common_visibility,
                    most_unique_visibility,
                    topic_color_map_visibility,
                    toggle_bar_update,
                    *rebuttal_updates,
                    general_rebuttal_update,
                    state
                )

            init_display = update_review_display(initial_state, score_type="Original")

            with gr.Row(elem_classes=["prep-header-row"]):
                with gr.Column(scale=1, elem_classes=["prep-left-column"]):
                    review_id = gr.HTML(value=init_display[0], container=False, padding=False)
                    # Study mode: one submission per task — no paper navigation.
                    with gr.Row(visible=not study_mode):
                        previous_button = gr.Button("Previous", variant="secondary", interactive=True)
                        next_button = gr.Button("Next", variant="primary", interactive=True)
                    prep_ac_guide = gr.HTML(value=init_display[1], container=False, padding=False)

                with gr.Column(scale=1, elem_classes=["prep-right-column"]):
                    # Study mode: task selection happens on the session gate, not here.
                    year = gr.Dropdown(choices=years, label="Select Year", interactive=True,
                                       value=initial_year, visible=not study_mode)
                    if highlights:
                        # "Responses" (concern<->rebuttal matching) is offered only
                        # when the dataset carries precomputed concern_links, so it
                        # never appears as an empty mode on rebuttal-less study data.
                        _prep_modes = ["No Highlighting", "Polarity", "Topic", "Agreement"]
                        _dataset_has_concern_links = False
                        for _y in years:
                            _meta = get_preprocessed_metadata(_y)
                            if isinstance(_meta, dict) and any(
                                isinstance(v, dict) and v.get("concern_links") for v in _meta.values()
                            ):
                                _dataset_has_concern_links = True
                                break
                        if _dataset_has_concern_links:
                            _prep_modes.append("Responses")
                        score_type = gr.Radio(
                            choices=_prep_modes,
                            label="Display Mode:",
                            value="No Highlighting",
                            interactive=True
                        )
                    else:
                        # No Highlighting condition: hidden radio fixed to plain
                        score_type = gr.Radio(
                            choices=["No Highlighting"],
                            label="Display Mode:",
                            value="No Highlighting",
                            visible=False,
                            interactive=False
                        )

            # Paper abstract: full width, above the reviews (as on OpenReview).
            prep_abstract = _review_html(value=init_display[2])

            with gr.Row(visible=False) as prep_opinions_row:
                most_common_sentences = gr.HTML(visible=False, value="", label="Most Common Opinions", padding=False)
                most_unique_sentences = gr.HTML(visible=False, value="", label="Most Divergent Opinions", padding=False)

            topic_text_box = gr.HTML(
                visible=False, value="", container=False, padding=False,
                elem_classes=["sticky-legend-host"],
            )
            prep_reviews = []
            prep_agreements = []
            prep_rebuttals = []
            for _i in range(MAX_PREPROCESSED_REVIEWS):
                gr.HTML(value=f'<div id="pre-review-anchor-{_i+1}"></div>', elem_classes=["review-anchor"])
                prep_reviews.append(gr.HighlightedText(show_legend=False, label=f"📝 Review {_i+1}", visible=number_of_displayed_reviews >= _i+1, key=f"initial_review{_i+1}"))
                prep_agreements.append(_review_html(visible=False, value=""))
                prep_rebuttals.append(_review_html(visible=False, value=""))
            prep_general_rebuttal = _review_html(visible=False, value="")
            prep_toggle_bar = gr.HTML(
                visible=False,
                value="",
                container=False,
                padding=False,
                elem_classes=["review-bottom-nav-host"]
            )

            # --- Pre-processed callbacks ---

            def year_change(year_val, st, st_type):
                st["year_choice"] = year_val
                st["scored_reviews_for_year"] = get_preprocessed_scores(year_val)
                st["metadata_for_year"] = get_preprocessed_metadata(year_val)
                st["review_ids"] = list(st["scored_reviews_for_year"].keys())
                st["current_review_index"] = 0
                st["current_review"] = st["scored_reviews_for_year"][st["review_ids"][0]]
                logger.log("year_change", tab="pre", source="user",
                           payload={"year": year_val})
                return update_review_display(st, st_type)

            def next_review(st, st_type):
                st["current_review_index"] = (st["current_review_index"] + 1) % len(st["review_ids"])
                st["current_review"] = st["scored_reviews_for_year"][st["review_ids"][st["current_review_index"]]]
                logger.log("next_review", tab="pre", source="user",
                           paper_id=st["review_ids"][st["current_review_index"]])
                return update_review_display(st, st_type)

            def previous_review(st, st_type):
                st["current_review_index"] = (st["current_review_index"] - 1) % len(st["review_ids"])
                st["current_review"] = st["scored_reviews_for_year"][st["review_ids"][st["current_review_index"]]]
                logger.log("previous_review", tab="pre", source="user",
                           paper_id=st["review_ids"][st["current_review_index"]])
                return update_review_display(st, st_type)

            _review_outputs = [review_id, prep_ac_guide, prep_abstract, *prep_reviews, *prep_agreements, prep_opinions_row, most_common_sentences, most_unique_sentences, topic_text_box, prep_toggle_bar, *prep_rebuttals, prep_general_rebuttal, state]
            year.change(fn=year_change, inputs=[year, state, score_type], outputs=_review_outputs)

            if highlights:
                def _log_pre_mode_change(st, st_type):
                    logger.log("mode_change", tab="pre", source="user",
                               visible_mode=st_type)
                    return update_review_display(st, st_type)
                score_type.change(fn=_log_pre_mode_change, inputs=[state, score_type], outputs=_review_outputs)
            else:
                score_type.change(fn=update_review_display, inputs=[state, score_type], outputs=_review_outputs)

            next_button.click(fn=next_review, inputs=[state, score_type], outputs=_review_outputs)
            previous_button.click(fn=previous_review, inputs=[state, score_type], outputs=_review_outputs)

        # ==============================================================
        # STUDY SETTINGS TAB
        # ==============================================================
        if study_mode:
            with gr.Tab("Study Settings", elem_classes=["results-compact"]):
                with gr.Column(elem_id="study-settings-panel"):
                    study_task_label = gr.HTML(
                        value=(
                            '<div class="study-settings-block">'
                            '<div class="study-settings-label">Active Task</div>'
                            '<div class="study-settings-value">Not started</div>'
                            '</div>'
                        ),
                        container=False,
                        padding=False,
                    )
                    study_elapsed_time = gr.HTML(
                        value=_render_study_elapsed_html(),
                        elem_id="study-elapsed-time",
                        container=False,
                        padding=False,
                    )
                    study_end_btn = gr.Button("End Task", variant="stop")

            # --- Study session gate wiring (study builds only) ---
            def _emit_task_end(paper_id, task, start_time, source, reason=""):
                elapsed_seconds = int(max(0, time.time() - start_time)) if start_time else 0
                payload = {
                    "task": task,
                    "elapsed_seconds": elapsed_seconds,
                    "elapsed_display": _format_elapsed_seconds(elapsed_seconds),
                }
                if reason:
                    payload["reason"] = reason
                logger.log("task_end", tab="pre", source=source,
                           paper_id=paper_id, payload=payload)

            def _study_start(pid, task, st, st_type):
                pid = (pid or "").strip()
                if not pid or not task:
                    msg = render_status(
                        "Enter a participant ID and select a task before starting.", "warning")
                    return (
                        *[gr.update() for _ in range(len(_review_outputs) - 1)], st,
                        gr.update(visible=True),              # study_gate stays
                        gr.update(),                          # study_task_label
                        gr.update(),                          # study_elapsed_time
                        gr.update(visible=True, value=msg),   # gate_status
                    )
                logger.set_participant(pid)
                start_time = time.time()
                st["year_choice"] = task
                st["scored_reviews_for_year"] = get_preprocessed_scores(task)
                st["metadata_for_year"] = get_preprocessed_metadata(task)
                st["review_ids"] = list(st["scored_reviews_for_year"].keys())
                st["current_review_index"] = 0
                st["current_review"] = st["scored_reviews_for_year"][st["review_ids"][0]]
                st["study_participant_id"] = pid
                st["study_task_start_time"] = start_time
                _active_study_task.clear()
                _active_study_task.update({
                    "start_time": start_time,
                    "paper_id": st["review_ids"][0],
                    "task": task,
                    "participant_id": pid,
                })
                logger.log("task_start", tab="pre", source="moderator",
                           paper_id=st["review_ids"][0],
                           payload={"task": task, "participant_id": pid})
                disp = update_review_display(st, st_type)
                task_html = (
                    '<div class="study-settings-block">'
                    '<div class="study-settings-label">Active Task</div>'
                    f'<div class="study-settings-value">{_html.escape(pid)} &middot; {_html.escape(str(task))}</div>'
                    '</div>'
                )
                return (
                    *disp,
                    gr.update(visible=False),  # study_gate
                    gr.update(value=task_html),
                    gr.update(value=_render_study_elapsed_html(start_time)),
                    gr.update(visible=False, value=""),
                )

            gate_start_btn.click(
                fn=_study_start,
                inputs=[gate_pid, gate_task, state, score_type],
                outputs=[*_review_outputs, study_gate, study_task_label, study_elapsed_time, gate_status],
            )

            def _study_end(st):
                current_paper = ""
                if st.get("review_ids"):
                    current_paper = st["review_ids"][st.get("current_review_index", 0)]
                start_time = st.get("study_task_start_time")
                _emit_task_end(current_paper, st.get("year_choice", ""),
                               start_time, source="moderator")
                st["study_task_start_time"] = None
                st["study_participant_id"] = ""
                _active_study_task.clear()
                task_html = (
                    '<div class="study-settings-block">'
                    '<div class="study-settings-label">Active Task</div>'
                    '<div class="study-settings-value">Not started</div>'
                    '</div>'
                )
                return (
                    gr.update(visible=True),             # study_gate back
                    gr.update(value=task_html),          # study_task_label reset
                    gr.update(value=_render_study_elapsed_html()),
                    gr.update(visible=False, value=""),  # gate_status
                    gr.update(value=None),               # gate_task reset
                    st,
                )

            study_end_btn.click(
                fn=_study_end,
                inputs=[state],
                outputs=[study_gate, study_task_label, study_elapsed_time, gate_status, gate_task, state],
            )

            # --- Tab close/refresh during an active task: log it as an interrupted task_end ---
            if config.logging_enabled:
                def _on_unload():
                    task = _active_study_task
                    if task:
                        _emit_task_end(
                            task.get("paper_id", ""), task.get("task", ""),
                            task.get("start_time"), source="system", reason="unload",
                        )
                        _active_study_task.clear()

                demo.unload(_on_unload)

        # ==============================================================
        # INTERACTIVE TAB
        # ==============================================================
        with gr.Tab("Interactive", interactive=True, visible=not study_mode):

            # ---- TOP TOGGLE BAR (always visible) ----
            with gr.Row():
                paper_title = gr.Textbox("", visible=False, interactive=False, show_label=False, container=False, elem_classes=["paper-title-heading"], scale=8)
                with gr.Column(visible=False, scale=2, min_width=190) as ac_guide_col:
                    ac_guide_link = gr.HTML("", container=False, padding=False)
                back_to_input_btn = gr.Button("✏️ Edit Reviews / New Input", visible=False, variant="secondary", scale=5)
                view_results_btn = gr.Button("📊 View Results", visible=False, variant="secondary", scale=3)

            # ---- INPUT SECTION ----
            with gr.Column(visible=True) as input_section:
                with gr.Tabs():
                    with gr.Tab("OpenReview Link"):
                        gr.Markdown("""
                        Paste an OpenReview forum link to automatically fetch and process its reviews.

                        **Example link:**
                        https://openreview.net/forum?id=...
                        """)
                        # Processing-backend toggle: public demo only. Hidden + locked to
                        # Local in study mode (experimental control) and in the no-highlight
                        # condition. RSA always runs locally regardless of this choice.
                        with gr.Row(elem_classes=["backend-url-row"]):
                            with gr.Column(scale=1):
                                openreview_link_input = gr.Textbox(
                                    label="OpenReview Forum Link",
                                    placeholder="https://openreview.net/forum?id=...",
                                    interactive=True,
                                )
                            with gr.Column(scale=1):
                                if highlights and not study_mode:
                                    backend_radio_link = gr.Radio(
                                        choices=["Local (private)", "Gemini (cloud)"],
                                        value="Gemini (cloud)",
                                        label="Processing backend:",
                                        interactive=True,
                                        elem_classes=["backend-radio-box"],
                                    )
                                else:
                                    backend_radio_link = gr.Radio(
                                        choices=["Local (private)"],
                                        value="Local (private)",
                                        visible=False,
                                        interactive=False,
                                    )
                        if highlights and not study_mode:
                            gr.Markdown(
                                "Gemini mode sends review sentences to Google's API for polarity and claim matching (Agreement), plus the author rebuttal, if provided, for response matching (Responses). Topic and RSA run locally.",
                                elem_classes=["backend-footnote"],
                            )
                        fetch_reviews_button = gr.Button("Fetch & Process", variant="primary", interactive=True)
                        openreview_title = gr.State("")
                        openreview_rebuttal = gr.State("")
                        openreview_ac_guide_url = gr.State("")
                        openreview_abstract = gr.State("")

                    with gr.Tab("Paste Reviews Manually"):
                        review1_textbox = gr.Textbox(lines=5, value=EXAMPLES[0], label="📝 Review 1", interactive=True)
                        review2_textbox = gr.Textbox(lines=5, value=EXAMPLES[1], label="📝 Review 2", interactive=True)
                        review3_textbox = gr.Textbox(lines=5, value=EXAMPLES[2], label="📝 Review 3", interactive=True)
                        review4_textbox = gr.Textbox(lines=5, value="", label="📝 Review 4", interactive=True, visible=False)
                        review5_textbox = gr.Textbox(lines=5, value="", label="📝 Review 5", interactive=True, visible=False)
                        review6_textbox = gr.Textbox(lines=5, value="", label="📝 Review 6", interactive=True, visible=False)
                        paste_rebuttal = gr.Textbox(label="💬 Author Rebuttal (optional)", interactive=True, lines=3, placeholder="Paste the author rebuttal here (optional)...")
                        interactive_review_count = gr.State(3)
                        # Processing-backend toggle: public demo only. Hidden + locked to
                        # Local in study mode (experimental control) and in the no-highlight
                        # condition. RSA always runs locally regardless of this choice.
                        if highlights and not study_mode:
                            backend_radio_paste = gr.Radio(
                                choices=["Local (private)", "Gemini (cloud)"],
                                value="Gemini (cloud)",
                                label="Processing backend:",
                                interactive=True,
                            )
                            gr.Markdown(
                                "Gemini mode sends review sentences to Google's API for polarity and claim matching (Agreement), plus the author rebuttal, if provided, for response matching (Responses). Topic and RSA run locally.",
                                elem_classes=["backend-footnote"],
                            )
                        else:
                            backend_radio_paste = gr.Radio(
                                choices=["Local (private)"],
                                value="Local (private)",
                                visible=False,
                                interactive=False,
                            )
                        with gr.Row():
                            add_review_btn = gr.Button("➕ Add Review", variant="secondary", interactive=True)
                            submit_button = gr.Button("Process", variant="primary", interactive=True)
                            clear_button = gr.Button("Clear", variant="secondary", interactive=True)

                status_html = gr.HTML("", visible=False)

            # ---- RESULTS SECTION ----
            with gr.Column(visible=False, elem_classes=["results-compact"]) as results_section:
                if highlights:
                    with gr.Row(elem_classes=["no-border-row"]):
                        focus_radio = gr.Radio(
                            choices=["No Highlighting", "Polarity", "Topic", "Agreement (Processing)"],
                            value="No Highlighting",
                            label="Display Mode:",
                            interactive=True
                        )

                    with gr.Group(elem_classes=["progress-group"]):
                        polarity_progress_html = gr.HTML("", visible=False, elem_classes=["progress-compact"])
                        agreement_progress_html = gr.HTML("", visible=False, elem_classes=["progress-compact"])

                    interactive_legend_html = gr.HTML("", visible=False, elem_classes=["sticky-legend-host"])

                    with gr.Row():
                        most_divergent = gr.HTML(visible=False, value="", label="Most Divergent Opinions")
                        most_common = gr.HTML(visible=False, value="", label="Most Common Opinions")
                else:
                    # No Highlighting: no display mode controls, no progress, no legends
                    focus_radio = gr.Radio(
                        choices=["No Highlighting"],
                        value="No Highlighting",
                        visible=False,
                        interactive=False
                    )
                    polarity_progress_html = gr.HTML("", visible=False)
                    agreement_progress_html = gr.HTML("", visible=False)
                    interactive_legend_html = gr.HTML("", visible=False, elem_classes=["sticky-legend-host"])
                    most_divergent = gr.HTML(visible=False, value="")
                    most_common = gr.HTML(visible=False, value="")

                # Fallback notice banner shown when Gemini is selected but unavailable (demo only).
                gemini_notice_html = gr.HTML("", visible=False, elem_classes=["gemini-notice"])

                # Paper abstract, above the reviews (parity with the pre-processed tab).
                # Only the OpenReview fetch supplies one; the paste path has no source.
                interactive_abstract = _review_html(visible=False, value="")

                none_texts = []
                agreement_texts = []
                responses_texts = []
                polarity_texts = []
                topic_texts = []
                rebuttal_for_reviews = []
                for _i in range(MAX_INTERACTIVE_REVIEWS):
                    gr.HTML(value=f'<div id="int-review-anchor-{_i+1}"></div>', elem_classes=["review-anchor"])
                    none_texts.append(_review_html(visible=(_i == 0), value="", elem_id=f"int-review-{_i+1}"))
                    agreement_texts.append(_review_html(visible=False, value=""))
                    responses_texts.append(_review_html(visible=False, value=""))
                    polarity_texts.append(_review_html(visible=False, value=""))
                    topic_texts.append(_review_html(visible=False, value=""))
                    rebuttal_for_reviews.append(_review_html(visible=False, value=""))

                interactive_rebuttal_display = _review_html(visible=False, value="")
                interactive_rebuttal_toggle = gr.HTML(
                    visible=False,
                    value="",
                    container=False,
                    padding=False,
                    elem_classes=["review-bottom-nav-host"]
                )

            # ---- CALLBACK DEFINITIONS ----

            interactive_rebuttal_state = gr.State("")
            processing_thread_state = gr.State(None)
            no_ac_guide_state = gr.State("")
            no_abstract_state = gr.State("")  # paste path has no abstract source

            _interactive_inputs_base = [review1_textbox, review2_textbox, review3_textbox, review4_textbox, review5_textbox, review6_textbox, focus_radio, interactive_rebuttal_state, processing_thread_state]
            _interactive_inputs_link = [*_interactive_inputs_base, backend_radio_link]
            _interactive_inputs_paste = [*_interactive_inputs_base, backend_radio_paste]

            rsa_computation_state = gr.State({})

            _none_sinks = [gr.State(None) for _ in range(MAX_INTERACTIVE_REVIEWS)]

            _interactive_outputs = [
                *_none_sinks,
                *agreement_texts,
                most_common, most_divergent,
                *polarity_texts,
                *topic_texts,
                interactive_review_count,
                rsa_computation_state,
                gemini_notice_html,
            ]

            _rsa_outputs = [
                *agreement_texts,
                most_common, most_divergent,
                agreement_progress_html,
                *responses_texts,
                interactive_rebuttal_display,
            ]

            _show_raw_outputs = [
                *none_texts,
                input_section, results_section, back_to_input_btn, paper_title, ac_guide_col, ac_guide_link, view_results_btn, focus_radio,
                polarity_progress_html, agreement_progress_html,
                interactive_rebuttal_toggle,
                *rebuttal_for_reviews,
                interactive_rebuttal_display, interactive_review_count,
                interactive_rebuttal_state, interactive_legend_html,
                processing_thread_state,
                interactive_abstract,
            ]

            _toggle_outputs = [
                *none_texts,
                *polarity_texts,
                *topic_texts,
                *agreement_texts,
                *responses_texts,
                most_divergent, most_common,
                interactive_legend_html,
            ]

            # --- Validate & start fetch ---
            def _validate_and_start_fetch(link):
                if not link or not link.strip():
                    raise gr.Error("Please paste a valid OpenReview link before fetching.")
                logger.log("fetch_clicked", tab="int", source="user",
                           payload={"link_domain": link.strip().split("/")[2] if "/" in link else ""})
                return gr.update(value=FETCHING_HTML, visible=True), gr.update(interactive=False)

            no_title_state = gr.State("")

            # --- Show raw reviews and switch to results ---

            if highlights:
                def _show_raw_and_switch(r1, r2, r3, r4, r5, r6, rebuttal, title="", ac_guide_url="", abstract="", backend="Local (private)"):
                    """Immediately switch to results with raw tokenized reviews.
                    Kicks off polarity+topic in background thread."""
                    import time as _time
                    backend_key = _backend_key(backend)
                    from dependencies.Glimpse_tokenizer import glimpse_tokenizer
                    texts = [r1, r2, r3, r4, r5, r6]
                    active_count = sum(1 for t in texts if t and t.strip())

                    rebuttal_htmls = [format_rebuttal_for_review(rebuttal or "", i + 1) for i in range(6)]
                    has_per_review = any(rebuttal_htmls)

                    none_out = []
                    for idx, t in enumerate(texts):
                        if t and t.strip():
                            sentences = [s for s in glimpse_tokenizer(t) if s.strip()]
                            plain_items = [(s, {}) for s in sentences]
                            html = build_review_card(f"Review {idx + 1}", review_items=plain_items, mode="plain", rebuttal_html=rebuttal_htmls[idx])
                            none_out.append(gr.update(visible=True, value=html))
                        else:
                            none_out.append(gr.update(visible=False, value=""))

                    per_review = [gr.update(visible=False, value="") for _ in range(6)]

                    general_formatted = format_general_rebuttals(rebuttal or "")
                    has_any = has_per_review or bool(general_formatted)

                    toggle_bar = _render_review_bottom_nav(
                        active_count,
                        prefix="int",
                        include_rebuttal_toggle=has_any,
                    )

                    title_text = title.strip() if title and title.strip() else ""
                    ac_guide_html = _render_ac_guide_link(ac_guide_url)
                    abstract_html = _render_paper_abstract(abstract or "")

                    logger.log("view_results", tab="int", source="system",
                               paper_id=title_text,
                               payload={"active_reviews": active_count})

                    # Start polarity+topic in background thread
                    active_texts = [t for t in texts if t and t.strip()]
                    sentence_lists = []
                    for t in active_texts:
                        sents = [s for s in glimpse_tokenizer(t) if s.strip()]
                        if sents:
                            sentence_lists.append(sents)
                    all_sentences = filter_and_clean_sentences(
                        list(set(s for sl in sentence_lists for s in sl))
                    )

                    processor = get_interactive_processor()
                    _thread_result = {"polarity": None, "topic": None, "notice": "", "error": None}

                    def _run_polarity_topic():
                        try:
                            t0 = _time.time()
                            pol, top, notice = _classify_dispatch(
                                all_sentences, backend_key,
                                lambda s: (processor.predict_polarity(s), processor.predict_topic(s)),
                                lambda s: processor.predict_topic(s),
                            )
                            _thread_result["polarity"] = pol
                            _thread_result["topic"] = top
                            _thread_result["notice"] = notice
                            print(f"[TIMING] Early polarity+topic thread done in {_time.time() - t0:.1f}s")
                        except Exception as e:
                            _thread_result["error"] = e

                    bg_thread = threading.Thread(target=_run_polarity_topic, daemon=True)
                    bg_thread.start()
                    print(f"[TIMING] Background polarity+topic thread started (page transitioning...)")

                    # Early-start RSA + claim-matching *concurrently* with polarity/topic
                    # (rather than after them). Agreement then isn't gated behind the
                    # classification phase — the results just render as each finishes.
                    _rsa_prog = {"done": 0, "total": 1, "result": None, "error": None, "start_time": None}

                    def _rsa_progress_callback(done, total):
                        if _rsa_prog["start_time"] is None:
                            _rsa_prog["start_time"] = _time.time()
                        _rsa_prog["done"] = done
                        _rsa_prog["total"] = total

                    def _run_rsa():
                        try:
                            _rsa_prog["result"] = processor.predict_rsa_full(
                                *active_texts, progress_callback=_rsa_progress_callback
                            )
                        except Exception as e:
                            _rsa_prog["error"] = e

                    rsa_thread = threading.Thread(target=_run_rsa, daemon=True)
                    rsa_thread.start()

                    # Per-reviewer noise-filtered sentence lists — shared input for
                    # both the claim matcher and the concern<->response matcher.
                    filtered = [filter_and_clean_sentences(sl) for sl in sentence_lists]

                    _claims = {"groups": None, "error": None}
                    claims_thread = None
                    if backend_key == "gemini":
                        def _run_claims():
                            try:
                                from interface.claim_matcher import gemini_available, match_claims_gemini
                                if not gemini_available():
                                    raise RuntimeError("google-genai / GEMINI_API_KEY unavailable")
                                _claims["groups"] = match_claims_gemini(filtered)
                            except Exception as e:
                                _claims["error"] = e

                        claims_thread = threading.Thread(target=_run_claims, daemon=True)
                        claims_thread.start()

                    # Concern <-> response matching (Gemini only, and only when a
                    # rebuttal exists) — runs concurrently at t=0 like claim matching.
                    _concerns = {"links": None, "error": None}
                    concerns_thread = None
                    if backend_key == "gemini" and (rebuttal or "").strip():
                        def _run_concerns():
                            try:
                                from interface.rebuttal_matcher import gemini_available as _rb_avail, match_rebuttal_gemini
                                if not _rb_avail():
                                    raise RuntimeError("google-genai / GEMINI_API_KEY unavailable")
                                _concerns["links"] = match_rebuttal_gemini(filtered, rebuttal or "")
                            except Exception as e:
                                _concerns["error"] = e

                        concerns_thread = threading.Thread(target=_run_concerns, daemon=True)
                        concerns_thread.start()
                    print(f"[TIMING] Background RSA + claim-matching + concern-matching threads started (concurrent with classification)")

                    thread_key = str(uuid.uuid4())
                    _thread_states[thread_key] = {
                        "thread": bg_thread,
                        "result": _thread_result,
                        "sentence_lists": sentence_lists,
                        "active_texts": active_texts,
                        "all_sentences": all_sentences,
                        "rsa_thread": rsa_thread,
                        "rsa_prog": _rsa_prog,
                        "claims_thread": claims_thread,
                        "claims": _claims,
                        "concerns_thread": concerns_thread,
                        "concerns": _concerns,
                    }

                    return (
                        *none_out,
                        gr.update(visible=False),                              # input_section
                        gr.update(visible=True),                               # results_section
                        gr.update(visible=True),                               # back_to_input_btn
                        gr.update(visible=bool(title_text), value=title_text), # paper_title
                        gr.update(visible=bool(ac_guide_html)),                # ac_guide_col
                        gr.update(value=ac_guide_html),                        # ac_guide_link
                        gr.update(visible=False),                              # view_results_btn
                        gr.update(choices=(["No Highlighting", "Polarity ⏳", "Topic ⏳", "Agreement ⏳"]
                                            + (["Responses ⏳"] if concerns_thread is not None else [])),
                                   value="No Highlighting", interactive=True), # focus_radio
                        gr.update(visible=True, value=POLARITY_PROGRESS_HTML), # polarity_progress_html
                        gr.update(visible=True, value=AGREEMENT_PROGRESS_HTML),# agreement_progress_html
                        gr.update(visible=True, value=toggle_bar),             # interactive_rebuttal_toggle
                        *per_review,
                        gr.update(visible=bool(general_formatted), value=general_formatted),
                        active_count,
                        rebuttal or "",
                        gr.update(visible=False, value=""),
                        thread_key,
                        gr.update(visible=bool(abstract_html), value=abstract_html),  # interactive_abstract
                    )

            else:
                # No Highlighting: simpler version — no background ML thread
                def _show_raw_and_switch(r1, r2, r3, r4, r5, r6, rebuttal, title="", ac_guide_url="", abstract=""):
                    """Show raw tokenized reviews. No ML processing."""
                    from dependencies.Glimpse_tokenizer import glimpse_tokenizer
                    texts = [r1, r2, r3, r4, r5, r6]
                    active_count = sum(1 for t in texts if t and t.strip())

                    rebuttal_htmls = [format_rebuttal_for_review(rebuttal or "", i + 1) for i in range(6)]
                    has_per_review = any(rebuttal_htmls)

                    none_out = []
                    for idx, t in enumerate(texts):
                        if t and t.strip():
                            sentences = [s for s in glimpse_tokenizer(t) if s.strip()]
                            plain_items = [(s, {}) for s in sentences]
                            html = build_review_card(f"Review {idx + 1}", review_items=plain_items, mode="plain", rebuttal_html=rebuttal_htmls[idx])
                            none_out.append(gr.update(visible=True, value=html))
                        else:
                            none_out.append(gr.update(visible=False, value=""))

                    per_review = [gr.update(visible=False, value="") for _ in range(6)]

                    general_formatted = format_general_rebuttals(rebuttal or "")
                    has_any = has_per_review or bool(general_formatted)

                    toggle_bar = _render_review_bottom_nav(
                        active_count,
                        prefix="int",
                        include_rebuttal_toggle=has_any,
                    )

                    title_text = title.strip() if title and title.strip() else ""
                    ac_guide_html = _render_ac_guide_link(ac_guide_url)
                    abstract_html = _render_paper_abstract(abstract or "")

                    logger.log("view_results", tab="int", source="system",
                               paper_id=title_text,
                               payload={"active_reviews": active_count})

                    return (
                        *none_out,
                        gr.update(visible=False),                              # input_section
                        gr.update(visible=True),                               # results_section
                        gr.update(visible=True),                               # back_to_input_btn
                        gr.update(visible=bool(title_text), value=title_text), # paper_title
                        gr.update(visible=bool(ac_guide_html)),                # ac_guide_col
                        gr.update(value=ac_guide_html),                        # ac_guide_link
                        gr.update(visible=False),                              # view_results_btn
                        gr.update(value="No Highlighting"),                    # focus_radio (hidden, no change)
                        gr.update(visible=False, value=""),                    # polarity_progress_html
                        gr.update(visible=False, value=""),                    # agreement_progress_html
                        gr.update(visible=True, value=toggle_bar),             # interactive_rebuttal_toggle
                        *per_review,
                        gr.update(visible=bool(general_formatted), value=general_formatted),
                        active_count,
                        rebuttal or "",
                        gr.update(visible=False, value=""),
                        None,  # processing_thread_state — no thread
                        gr.update(visible=bool(abstract_html), value=abstract_html),  # interactive_abstract
                    )

            # --- Fast processing (full condition only) ---

            def process_interactive_reviews_fast(text1, text2, text3, text4, text5, text6, focus, rebuttal_str="", thread_state=None, backend="Local (private)", progress=gr.Progress()):
                """Fast processing: Polarity + Topic only. RSA runs in background."""
                import time as _time
                from dependencies.Glimpse_tokenizer import glimpse_tokenizer

                t_start = _time.time()
                backend_key = _backend_key(backend)

                _bg_state = _thread_states.pop(thread_state, None) if isinstance(thread_state, str) else None
                # Handles for RSA + claim-matching that _show_raw_and_switch started
                # early (concurrent with polarity/topic). Carried into rsa_state so
                # compute_rsa_in_background picks up the already-running work instead of
                # starting it fresh. Absent on the cold-start fallback path (else branch).
                _early_rsa = None
                if _bg_state and _bg_state.get("thread"):
                    bg_thread = _bg_state["thread"]
                    _result = _bg_state["result"]
                    sentence_lists = _bg_state["sentence_lists"]
                    active_texts = _bg_state["active_texts"]
                    all_sentences = _bg_state["all_sentences"]
                    if _bg_state.get("rsa_thread") is not None:
                        _early_rsa = {
                            "rsa_thread": _bg_state.get("rsa_thread"),
                            "rsa_prog": _bg_state.get("rsa_prog"),
                            "claims_thread": _bg_state.get("claims_thread"),
                            "claims": _bg_state.get("claims"),
                            "concerns_thread": _bg_state.get("concerns_thread"),
                            "concerns": _bg_state.get("concerns"),
                        }

                    progress(0.30, desc="Predicting polarity and topics...")
                    bg_thread.join()

                    if _result.get("error"):
                        raise _result["error"]

                    polarity_map = _result["polarity"]
                    topic_map = _result["topic"]
                    notice = _result.get("notice", "")
                    print(f"[TIMING] Polarity+Topic (from early-start thread): {_time.time() - t_start:.1f}s wait")
                else:
                    all_texts = [text1, text2, text3, text4, text5, text6]
                    active_texts = [t for t in all_texts if t and t.strip()]

                    if len(active_texts) < 2:
                        raise ValueError("Please enter at least two reviews")

                    progress(0.0, desc="Loading models...")
                    t0 = _time.time()
                    processor = get_interactive_processor()
                    print(f"[TIMING] get_interactive_processor: {_time.time() - t0:.1f}s")

                    progress(0.10, desc="Tokenizing reviews...")
                    t0 = _time.time()
                    sentence_lists = [[s for s in glimpse_tokenizer(t) if s.strip()] for t in active_texts]
                    sentence_lists = [sl for sl in sentence_lists if sl]
                    print(f"[TIMING] Tokenization: {_time.time() - t0:.1f}s ({sum(len(sl) for sl in sentence_lists)} total sentences)")

                    if len(sentence_lists) < 2:
                        raise ValueError("At least two reviews must have valid sentences")

                    t0 = _time.time()
                    all_sentences = filter_and_clean_sentences(
                        list(set(s for sl in sentence_lists for s in sl))
                    )
                    print(f"[TIMING] filter_and_clean: {_time.time() - t0:.1f}s ({len(all_sentences)} unique sentences)")

                    progress(0.30, desc="Predicting polarity and topics...")
                    t0 = _time.time()
                    polarity_map, topic_map, notice = _classify_dispatch(
                        all_sentences, backend_key, _gpu_predict_polarity_topic, _gpu_predict_topic
                    )
                    print(f"[TIMING] Polarity+Topic (sequential): {_time.time() - t0:.1f}s")

                print(f"[TIMING] Fast processing total: {_time.time() - t_start:.1f}s")

                progress(0.90, desc="Formatting results...")

                rebuttal_htmls = [format_rebuttal_for_review(rebuttal_str or "", i + 1) for i in range(MAX_INTERACTIVE_REVIEWS)]

                none_out, agree_out, polar_out, topic_out = [], [], [], []
                for i in range(MAX_INTERACTIVE_REVIEWS):
                    if i < len(sentence_lists):
                        review_label = f"Review {i + 1}"
                        reb = rebuttal_htmls[i]
                        plain_items = [(s, {}) for s in sentence_lists[i]]
                        polar_items = [(s, {"polarity": polarity_map.get(s)}) for s in sentence_lists[i]]
                        topic_items = [(s, {"topic": topic_map.get(s)}) for s in sentence_lists[i]]

                        none_html  = build_review_card(review_label, review_items=plain_items, mode="plain", rebuttal_html=reb)
                        polar_html = build_review_card(review_label, review_items=polar_items, mode="polarity", rebuttal_html=reb)
                        topic_html = build_review_card(review_label, review_items=topic_items, mode="topic", rebuttal_html=reb)

                        none_out.append(gr.update(visible=True, value=none_html))
                        agree_out.append(gr.update(visible=False, value=""))
                        polar_out.append(gr.update(visible=False, value=polar_html))
                        topic_out.append(gr.update(visible=False, value=topic_html))
                    else:
                        none_out.append(gr.update(visible=False, value=""))
                        agree_out.append(gr.update(visible=False, value=""))
                        polar_out.append(gr.update(visible=False, value=""))
                        topic_out.append(gr.update(visible=False, value=""))

                progress(1.0, desc="Done! Computing agreement in background...")

                rsa_state = {
                    "sentence_lists": sentence_lists,
                    "active_texts": active_texts,
                    "polarity_map": polarity_map,
                    "topic_map": topic_map,
                    "rebuttal_str": rebuttal_str or "",
                    "backend": backend_key,
                    # Whether a Responses mode is expected (rebuttal + Gemini). Drives
                    # the radio choices before/while the concern matcher resolves.
                    "_has_responses": bool((rebuttal_str or "").strip()) and backend_key == "gemini",
                }
                if _early_rsa is not None:
                    rsa_state["_early"] = _early_rsa

                return (
                    *none_out,
                    *agree_out,
                    "", "",
                    *polar_out,
                    *topic_out,
                    len(sentence_lists),
                    rsa_state,
                    gr.update(visible=bool(notice), value=notice),
                )

            def compute_rsa_in_background(rsa_state_val, current_focus):
                """Generator: streams progress while RSA runs, then yields final agreement HTML."""
                # Trailing outputs added for the Responses view: 6 responses_texts
                # slots + the general-rebuttal display. _resp_noop leaves them
                # untouched during streaming; _resp_hidden clears them.
                _resp_hidden = [gr.update(visible=False, value="")] * MAX_INTERACTIVE_REVIEWS
                _resp_noop = [gr.update()] * MAX_INTERACTIVE_REVIEWS
                _has_responses = bool(rsa_state_val.get("_has_responses")) if rsa_state_val else False
                _empty = tuple([gr.update(visible=False, value="")] * (MAX_INTERACTIVE_REVIEWS + 2)
                               + [gr.update(visible=False, value="")]
                               + _resp_hidden
                               + [gr.update()])

                if not rsa_state_val or not rsa_state_val.get("sentence_lists"):
                    yield _empty
                    return

                processor = get_interactive_processor()
                sentence_lists = rsa_state_val["sentence_lists"]
                active_texts = rsa_state_val["active_texts"]

                _early = rsa_state_val.get("_early")
                if _early and _early.get("rsa_thread") is not None:
                    # RSA + claim-matching were started early (concurrent with
                    # classification) by _show_raw_and_switch. Pick up the running
                    # threads instead of launching new ones — they may already be done,
                    # in which case the streaming loop below exits immediately.
                    t = _early["rsa_thread"]
                    _prog = _early["rsa_prog"]
                    claims_thread = _early.get("claims_thread")
                    _claims = _early.get("claims") or {"groups": None, "error": None}
                    concerns_thread = _early.get("concerns_thread")
                    _concerns = _early.get("concerns") or {"links": None, "error": None}
                else:
                    # Cold-start fallback (thread state lost): launch RSA + claims here.
                    _prog = {"done": 0, "total": 1, "result": None, "error": None, "start_time": None}

                    def _progress_callback(done, total):
                        if _prog["start_time"] is None:
                            _prog["start_time"] = time.time()
                        _prog["done"] = done
                        _prog["total"] = total

                    def _run():
                        try:
                            _prog["result"] = processor.predict_rsa_full(*active_texts, progress_callback=_progress_callback)
                        except Exception as e:
                            _prog["error"] = e

                    t = threading.Thread(target=_run, daemon=True)
                    t.start()

                    # Claim matching (Gemini backend only) runs concurrently with RSA —
                    # one API call per paper, typically done long before RSA finishes.
                    _claims = {"groups": None, "error": None}
                    claims_thread = None
                    if rsa_state_val.get("backend") == "gemini":
                        def _run_claims():
                            try:
                                from interface.claim_matcher import gemini_available, match_claims_gemini
                                if not gemini_available():
                                    raise RuntimeError("google-genai / GEMINI_API_KEY unavailable")
                                filtered = [filter_and_clean_sentences(sl) for sl in sentence_lists]
                                _claims["groups"] = match_claims_gemini(filtered)
                            except Exception as e:
                                _claims["error"] = e

                        claims_thread = threading.Thread(target=_run_claims, daemon=True)
                        claims_thread.start()

                    # Concern<->response matching (Gemini only, rebuttal required).
                    _concerns = {"links": None, "error": None}
                    concerns_thread = None
                    if rsa_state_val.get("backend") == "gemini" and (rsa_state_val.get("rebuttal_str") or "").strip():
                        def _run_concerns():
                            try:
                                from interface.rebuttal_matcher import gemini_available as _rb_avail, match_rebuttal_gemini
                                if not _rb_avail():
                                    raise RuntimeError("google-genai / GEMINI_API_KEY unavailable")
                                filtered = [filter_and_clean_sentences(sl) for sl in sentence_lists]
                                _concerns["links"] = match_rebuttal_gemini(filtered, rsa_state_val.get("rebuttal_str") or "")
                            except Exception as e:
                                _concerns["error"] = e

                        concerns_thread = threading.Thread(target=_run_concerns, daemon=True)
                        concerns_thread.start()

                _no_op_8 = [gr.update()] * (MAX_INTERACTIVE_REVIEWS + 2)
                while t.is_alive():
                    done, total = _prog["done"], _prog["total"]
                    pct = int(done / total * 100) if total > 0 else 0
                    eta_sec = None
                    elapsed = None
                    rate = None
                    t0 = _prog.get("start_time")
                    if t0 and done > 0:
                        elapsed = time.time() - t0
                        rate = elapsed / done
                        eta_sec = rate * (total - done)
                    yield (*_no_op_8, gr.update(visible=True, value=render_agreement_progress(pct, done, total, eta_sec, elapsed, rate)), *_resp_noop, gr.update())
                    time.sleep(0.4)

                t.join()

                if _prog["error"]:
                    print(f"[RSA ERROR] {type(_prog['error']).__name__}: {_prog['error']}")
                    error_msg = f"❌ Agreement computation failed: {str(_prog['error'])[:100]}"
                    rsa_state_val["_rsa_error"] = True
                    yield (
                        *[gr.update(visible=False, value="")] * MAX_INTERACTIVE_REVIEWS,
                        error_msg, "",
                        gr.update(visible=False, value=""),
                        *_resp_hidden,
                        gr.update(),
                    )
                    return

                rsa_result = _prog["result"] or {}
                uniqueness = rsa_result.get("uniqueness", {})
                listener_map = rsa_result.get("listener", {})
                speaker_map = rsa_result.get("speaker", {})

                # Resolve claim matching: verified map, or legacy RSA view + notice.
                agreement_map = None
                agreement_notice = _AGREEMENT_LOCAL_NOTICE_HTML
                if claims_thread is not None:
                    claims_thread.join(timeout=130)
                    if _claims["error"] is None and _claims["groups"] is not None:
                        from interface.claim_matcher import sentence_agreement_map
                        agreement_map = sentence_agreement_map(_claims["groups"])
                        agreement_notice = ""
                    else:
                        print(f"[CLAIMS] falling back to RSA agreement view: {_claims['error']}")
                        agreement_notice = _AGREEMENT_FALLBACK_NOTICE_HTML

                # Resolve concern<->response matching for the Responses view.
                review_cmap, rebuttal_cmap = None, None
                responses_notice = ""
                if concerns_thread is not None:
                    concerns_thread.join(timeout=130)
                    if _concerns.get("error") is None and _concerns.get("links") is not None:
                        from interface.rebuttal_matcher import concern_link_maps
                        review_cmap, rebuttal_cmap = concern_link_maps(_concerns["links"])
                    else:
                        print(f"[CONCERNS] falling back to plain rebuttal: {_concerns.get('error')}")
                        responses_notice = _RESPONSES_FALLBACK_NOTICE_HTML

                polarity_map = rsa_state_val.get("polarity_map", {})
                topic_map = rsa_state_val.get("topic_map", {})
                most_common_text = format_common_themes(
                    sentence_lists, polarity_map, topic_map,
                    speaker=speaker_map, uniqueness=uniqueness, listener=listener_map,
                )

                if uniqueness:
                    divergent_per_review = format_divergent_cards(
                        uniqueness, sentence_lists, listener_map, speaker_map,
                        polarity_map=polarity_map, topic_map=topic_map,
                    )
                else:
                    divergent_per_review = {}

                show_agreement = current_focus in ("Agreement", "Agreement (Processing)")
                num_reviews = len(active_texts)

                rebuttal_str = rsa_state_val.get("rebuttal_str", "")
                rebuttal_htmls = [format_rebuttal_for_review(rebuttal_str, i + 1) for i in range(MAX_INTERACTIVE_REVIEWS)]

                agree_out = []
                for i in range(MAX_INTERACTIVE_REVIEWS):
                    if i < len(sentence_lists):
                        html_val = build_review_card(
                            f"Agreement in Review {i + 1}",
                            sentences=sentence_lists[i],
                            uniqueness=uniqueness, listener=listener_map, speaker=speaker_map,
                            num_reviews=num_reviews,
                            agreement=agreement_map,
                            divergent_html=divergent_per_review.get(i, ""),
                            rebuttal_html=rebuttal_htmls[i],
                        )
                        if i == 0 and agreement_notice:
                            html_val = agreement_notice + html_val
                        agree_out.append(gr.update(visible=show_agreement, value=html_val))
                    else:
                        agree_out.append(gr.update(visible=False, value=""))

                # Build the Responses-mode review cards (concern highlighting on the
                # review side + highlighted per-review author responses).
                show_responses = current_focus in ("Responses", "Responses (Processing)")
                responses_out = []
                if _has_responses:
                    rebuttal_hl = [
                        format_rebuttal_for_review_highlighted(rebuttal_str, i + 1, rebuttal_cmap)
                        for i in range(MAX_INTERACTIVE_REVIEWS)
                    ]
                    for i in range(MAX_INTERACTIVE_REVIEWS):
                        if i < len(sentence_lists):
                            if review_cmap is not None:
                                card = build_review_card(
                                    f"Review {i + 1}",
                                    sentences=sentence_lists[i],
                                    concern_map=review_cmap,
                                    rebuttal_html=rebuttal_hl[i],
                                )
                            else:  # matcher failed — plain cards + notice
                                plain_items = [(s, {}) for s in sentence_lists[i]]
                                card = build_review_card(
                                    f"Review {i + 1}", review_items=plain_items, mode="plain",
                                    rebuttal_html=rebuttal_hl[i],
                                )
                            if i == 0 and responses_notice:
                                card = responses_notice + card
                            responses_out.append(gr.update(visible=show_responses, value=card))
                        else:
                            responses_out.append(gr.update(visible=False, value=""))
                else:
                    responses_out = list(_resp_hidden)

                if _has_responses and rebuttal_cmap is not None:
                    rebuttal_display_update = gr.update(value=format_general_rebuttals_highlighted(rebuttal_str, rebuttal_cmap))
                else:
                    rebuttal_display_update = gr.update()  # keep the plain general rebuttal

                yield (
                    *agree_out,
                    most_common_text, "",
                    gr.update(visible=False, value=""),
                    *responses_out,
                    rebuttal_display_update,
                )

            # --- Toggle display mode ---
            def toggle_display_mode(focus, active_count):
                effective_focus = focus.split(" ⏳")[0] if " ⏳" in focus else focus
                if effective_focus == "Agreement (Processing)":
                    effective_focus = "Agreement"

                updates = []
                for mode in ["No Highlighting", "Polarity", "Topic", "Agreement", "Responses"]:
                    for i in range(MAX_INTERACTIVE_REVIEWS):
                        updates.append(gr.update(visible=(mode == effective_focus and i < active_count)))

                show_opinions = effective_focus == "Agreement" and focus != "Agreement (Processing)"
                updates.append(gr.update(visible=False))   # most_divergent
                updates.append(gr.update(visible=show_opinions))  # most_common

                if effective_focus == "Polarity":
                    updates.append(gr.update(visible=True, value=POLARITY_LEGEND))
                elif effective_focus == "Topic":
                    updates.append(gr.update(visible=True, value=TOPIC_LEGEND))
                else:  # Agreement/Responses carry their legend inside each card
                    updates.append(gr.update(visible=False, value=""))

                return tuple(updates)

            def _post_fast_radio(rsa_state_val):
                """After fast (polarity/topic) processing: hide the polarity spinner
                and refresh the radio, keeping Agreement (and Responses, when a
                rebuttal is present) marked pending while they compute in the RSA
                background pass."""
                choices = ["No Highlighting", "Polarity", "Topic", "Agreement ⏳"]
                if (rsa_state_val or {}).get("_has_responses"):
                    choices.append("Responses ⏳")
                return gr.update(visible=False, value=""), gr.update(choices=choices, interactive=True)

            def _update_radio_after_rsa(rsa_state_val):
                choices = ["No Highlighting", "Polarity", "Topic", "Agreement"]
                if rsa_state_val and rsa_state_val.get("_has_responses") and not rsa_state_val.get("_rsa_error"):
                    choices.append("Responses")
                return gr.update(choices=choices, interactive=True)

            # ================================================================
            # CALLBACK CHAINS
            # ================================================================

            def _fetch_with_logging(link):
                """Wrap fetch to log success/failure."""
                try:
                    result = fetch_openreview_reviews(link)
                    logger.log("fetch_success", tab="int", source="system",
                               payload={"num_reviews": sum(1 for r in result[:6] if r and r.strip())})
                    return result
                except Exception:
                    logger.log("fetch_failure", tab="int", source="system")
                    raise

            if highlights:
                # --- Full condition: fetch chain ---
                fetch_reviews_button.click(
                    fn=_validate_and_start_fetch,
                    inputs=[openreview_link_input],
                    outputs=[status_html, fetch_reviews_button]
                ).success(
                    fn=_fetch_with_logging,
                    inputs=[openreview_link_input],
                    outputs=[review1_textbox, review2_textbox, review3_textbox, review4_textbox, review5_textbox, review6_textbox,
                             openreview_title, openreview_rebuttal, openreview_ac_guide_url, openreview_abstract, status_html]
                ).success(
                    fn=lambda r4, r5, r6: (
                        gr.update(visible=bool(r4.strip())),
                        gr.update(visible=bool(r5.strip())),
                        gr.update(visible=bool(r6.strip())),
                    ),
                    inputs=[review4_textbox, review5_textbox, review6_textbox],
                    outputs=[review4_textbox, review5_textbox, review6_textbox]
                ).success(
                    fn=_show_raw_and_switch,
                    inputs=[review1_textbox, review2_textbox, review3_textbox, review4_textbox, review5_textbox, review6_textbox,
                            openreview_rebuttal, openreview_title, openreview_ac_guide_url, openreview_abstract, backend_radio_link],
                    outputs=_show_raw_outputs
                ).success(
                    fn=process_interactive_reviews_fast,
                    inputs=_interactive_inputs_link,
                    outputs=_interactive_outputs
                ).success(
                    fn=_post_fast_radio,
                    inputs=[rsa_computation_state],
                    outputs=[polarity_progress_html, focus_radio]
                ).success(
                    fn=toggle_display_mode,
                    inputs=[focus_radio, interactive_review_count],
                    outputs=_toggle_outputs
                ).success(
                    fn=lambda: gr.update(interactive=True),
                    inputs=[],
                    outputs=[fetch_reviews_button]
                ).success(
                    fn=compute_rsa_in_background,
                    inputs=[rsa_computation_state, focus_radio],
                    outputs=_rsa_outputs
                ).success(
                    fn=_update_radio_after_rsa,
                    inputs=[rsa_computation_state],
                    outputs=[focus_radio]
                )

                # --- Full condition: submit chain ---
                def _log_and_disable_submit():
                    logger.log("manual_process_submit", tab="int", source="user")
                    return gr.update(interactive=False)

                submit_button.click(
                    fn=_log_and_disable_submit,
                    inputs=[],
                    outputs=[submit_button]
                ).success(
                    fn=_show_raw_and_switch,
                    inputs=[review1_textbox, review2_textbox, review3_textbox, review4_textbox, review5_textbox, review6_textbox,
                            paste_rebuttal, no_title_state, no_ac_guide_state, no_abstract_state, backend_radio_paste],
                    outputs=_show_raw_outputs
                ).success(
                    fn=process_interactive_reviews_fast,
                    inputs=_interactive_inputs_paste,
                    outputs=_interactive_outputs
                ).success(
                    fn=_post_fast_radio,
                    inputs=[rsa_computation_state],
                    outputs=[polarity_progress_html, focus_radio]
                ).success(
                    fn=toggle_display_mode,
                    inputs=[focus_radio, interactive_review_count],
                    outputs=_toggle_outputs
                ).success(
                    fn=lambda: gr.update(interactive=True),
                    inputs=[],
                    outputs=[submit_button]
                ).success(
                    fn=compute_rsa_in_background,
                    inputs=[rsa_computation_state, focus_radio],
                    outputs=_rsa_outputs
                ).success(
                    fn=_update_radio_after_rsa,
                    inputs=[rsa_computation_state],
                    outputs=[focus_radio]
                )

                # --- Focus radio change (full only) ---
                def _log_int_mode_change(focus, act_count):
                    logger.log("mode_change", tab="int", source="user", visible_mode=focus)
                    return toggle_display_mode(focus, act_count)

                focus_radio.change(
                    fn=_log_int_mode_change,
                    inputs=[focus_radio, interactive_review_count],
                    outputs=_toggle_outputs
                )

            else:
                # --- No Highlighting condition: fetch chain (simplified) ---

                fetch_reviews_button.click(
                    fn=_validate_and_start_fetch,
                    inputs=[openreview_link_input],
                    outputs=[status_html, fetch_reviews_button]
                ).success(
                    fn=_fetch_with_logging,
                    inputs=[openreview_link_input],
                    outputs=[review1_textbox, review2_textbox, review3_textbox, review4_textbox, review5_textbox, review6_textbox,
                             openreview_title, openreview_rebuttal, openreview_ac_guide_url, openreview_abstract, status_html]
                ).success(
                    fn=lambda r4, r5, r6: (
                        gr.update(visible=bool(r4.strip())),
                        gr.update(visible=bool(r5.strip())),
                        gr.update(visible=bool(r6.strip())),
                    ),
                    inputs=[review4_textbox, review5_textbox, review6_textbox],
                    outputs=[review4_textbox, review5_textbox, review6_textbox]
                ).success(
                    fn=_show_raw_and_switch,
                    inputs=[review1_textbox, review2_textbox, review3_textbox, review4_textbox, review5_textbox, review6_textbox,
                            openreview_rebuttal, openreview_title, openreview_ac_guide_url, openreview_abstract],
                    outputs=_show_raw_outputs
                ).success(
                    fn=lambda: gr.update(interactive=True),
                    inputs=[],
                    outputs=[fetch_reviews_button]
                )

                # --- No Highlighting condition: submit chain (simplified) ---
                def _log_manual_submit():
                    logger.log("manual_process_submit", tab="int", source="user")
                    return gr.update(interactive=False)

                submit_button.click(
                    fn=_log_manual_submit,
                    inputs=[],
                    outputs=[submit_button]
                ).success(
                    fn=_show_raw_and_switch,
                    inputs=[review1_textbox, review2_textbox, review3_textbox, review4_textbox, review5_textbox, review6_textbox,
                            paste_rebuttal, no_title_state, no_ac_guide_state, no_abstract_state],
                    outputs=_show_raw_outputs
                ).success(
                    fn=lambda: gr.update(interactive=True),
                    inputs=[],
                    outputs=[submit_button]
                )

            # --- Shared callbacks (both conditions) ---

            def _back_to_input():
                logger.log("back_to_input", tab="int", source="user")
                return (
                    gr.update(visible=True),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(value=""),
                    gr.update(visible=True),
                )

            back_to_input_btn.click(
                fn=_back_to_input,
                inputs=[],
                outputs=[input_section, results_section, back_to_input_btn, paper_title, ac_guide_col, ac_guide_link, view_results_btn]
            )

            def _view_results():
                logger.log("view_results", tab="int", source="user")
                return (
                    gr.update(visible=False),
                    gr.update(visible=True),
                    gr.update(visible=True),
                    gr.update(visible=True),
                    gr.update(),
                    gr.update(),
                    gr.update(visible=False),
                )

            view_results_btn.click(
                fn=_view_results,
                inputs=[],
                outputs=[input_section, results_section, back_to_input_btn, paper_title, ac_guide_col, ac_guide_link, view_results_btn]
            )

            # Clear button
            def _clear():
                logger.log("clear", tab="int", source="user")
                return (
                    "", "", "", "", "", "",
                    "", "",
                    3,
                    "", "",
                    *([""] * MAX_INTERACTIVE_REVIEWS),
                    *([""] * MAX_INTERACTIVE_REVIEWS),
                    *([""] * MAX_INTERACTIVE_REVIEWS),
                    *([""] * MAX_INTERACTIVE_REVIEWS),
                    {},
                )

            clear_button.click(
                fn=_clear,
                inputs=[],
                outputs=[
                    review1_textbox, review2_textbox, review3_textbox, review4_textbox, review5_textbox, review6_textbox,
                    paste_rebuttal, openreview_ac_guide_url,
                    interactive_review_count,
                    most_common, most_divergent,
                    *none_texts, *agreement_texts, *polarity_texts, *topic_texts,
                    rsa_computation_state,
                ]
            ).then(
                fn=lambda: (
                    gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
                    gr.update(visible=False, value=""),
                    *[gr.update(visible=False, value="") for _ in range(MAX_INTERACTIVE_REVIEWS)],
                    gr.update(visible=False, value=""),
                    gr.update(visible=False, value=""),
                    gr.update(visible=False),
                    gr.update(value=""),
                    gr.update(visible=False, value=""),
                    gr.update(visible=False, value=""),
                ),
                inputs=[],
                outputs=[
                    review4_textbox, review5_textbox, review6_textbox,
                    interactive_rebuttal_toggle,
                    *rebuttal_for_reviews,
                    interactive_rebuttal_display, paper_title, ac_guide_col, ac_guide_link,
                    polarity_progress_html, agreement_progress_html,
                ]
            )

            # Add Review button
            def add_review(count):
                logger.log("add_review", tab="int", source="user",
                           payload={"new_count": min(count + 1, MAX_INTERACTIVE_REVIEWS)})
                new_count = min(count + 1, MAX_INTERACTIVE_REVIEWS)
                vis = [gr.update(visible=(i + 4 <= new_count)) for i in range(MAX_INTERACTIVE_REVIEWS - 3)]
                return (new_count, *vis)

            add_review_btn.click(
                fn=add_review,
                inputs=[interactive_review_count],
                outputs=[interactive_review_count, review4_textbox, review5_textbox, review6_textbox]
            )

        # ==============================================================
        # JS EVENT SINK CALLBACK (logging HTML-only controls)
        # ==============================================================
        if config.logging_enabled:
            def _handle_js_event(event_json):
                """Parse JS bridge events and log them."""
                if not event_json or not event_json.strip():
                    return ""
                try:
                    data = _json.loads(event_json)
                    event_type = data.get("event", "unknown")
                    payload_str = data.get("payload", "{}")
                    try:
                        payload = _json.loads(payload_str) if isinstance(payload_str, str) else payload_str
                    except (ValueError, TypeError):
                        payload = {"raw": payload_str}
                    logger.log(event_type, tab="", source="user", payload=payload)
                except Exception:
                    pass
                return ""

            js_event_sink.change(
                fn=_handle_js_event,
                inputs=[js_event_sink],
                outputs=[js_event_sink],
            )

        # ==============================================================
        # ON-LOAD: populate pre-processed tab + log session start
        # ==============================================================
        def _on_load(s):
            logger.log("session_load", source="system",
                       payload={"condition": config.condition,
                                "highlights_enabled": highlights})
            return update_review_display(s, "No Highlighting")

        demo.load(
            fn=_on_load,
            inputs=[state],
            outputs=_review_outputs,
        )

    return demo
