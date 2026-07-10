"""
Fetch ICLR reviews and rebuttals from OpenReview API.
Based on DISAPERE data_prep_lib.py patterns.
"""

import openreview
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import time
import os
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ICLRDataFetcher:
    """Fetch ICLR reviews and rebuttals from OpenReview API."""

    def __init__(self, base_url='https://api.openreview.net'):
        """
        Initialize OpenReview client.

        Note: No authentication needed for public ICLR data.
        Uses guest client (V1 API) following DISAPERE patterns.
        """
        logger.info(f"Connecting to OpenReview API at {base_url}")

        # Clear environment credentials to force guest access
        # (V1 Client also picks up these environment variables)
        env_backup = {}
        for key in ['OPENREVIEW_USERNAME', 'OPENREVIEW_PASSWORD']:
            if key in os.environ:
                env_backup[key] = os.environ.pop(key)

        try:
            # Use V1 API client (same as DISAPERE)
            # No credentials needed for guest access to public data
            self.client = openreview.Client(baseurl=base_url)
        finally:
            # Restore environment variables
            for key, value in env_backup.items():
                os.environ[key] = value

    def get_venue_id(self, year: int) -> str:
        """Get OpenReview venue ID for ICLR in a given year."""
        return f'ICLR.cc/{year}/Conference'

    def fetch_submissions(self, venue_id: str) -> List:
        """Fetch all submissions for a venue."""
        logger.info(f"Fetching submissions for {venue_id}")

        # Get all submissions (papers) using V1 API
        # Try different invitation patterns (format changed over years)
        invitation_patterns = [
            f'{venue_id}/-/Blind_Submission',
            f'{venue_id}/-/Submission',
        ]

        submissions = []
        for pattern in invitation_patterns:
            try:
                submissions = list(openreview.tools.iterget_notes(
                    self.client,
                    invitation=pattern
                ))
                if submissions:
                    logger.info(f"Found {len(submissions)} submissions with pattern: {pattern}")
                    break
            except Exception as e:
                logger.debug(f"Pattern {pattern} failed: {e}")
                continue

        if not submissions:
            logger.warning(f"No submissions found for {venue_id}")

        return submissions

    def extract_reviews_and_rebuttals(self, submission) -> List[Dict]:
        """
        Extract reviews and rebuttals from a submission.

        Returns list of dicts, one per review, with schema:
        - id: forum URL
        - paper_title: title
        - abstract: abstract
        - reviewer: reviewer name/ID
        - review: review text
        - rating: numerical rating
        - conf_rev: confidence
        - metareview: meta-review text (if available)
        - conf_meta: meta-review confidence
        - recommendation: accept/reject
        - rebuttal: author response to this review (NEW)
        """
        rows = []

        forum_id = submission.id
        forum_url = f"https://openreview.net/forum?id={forum_id}"

        # Get paper metadata (V1 API format - direct values, not nested dicts)
        paper_title = submission.content.get('title', '')
        abstract = submission.content.get('abstract', '')

        # Get all notes for this forum to find reviews, meta-reviews, and rebuttals
        forum_notes = self.client.get_notes(forum=forum_id)

        # Find meta-review
        metareview_text = ''
        metareview_conf = ''
        decision = ''

        for note in forum_notes:
            if 'Meta_Review' in note.invitation:
                metareview_text = note.content.get('metareview', '')
                metareview_conf = note.content.get('confidence', '')
                decision = note.content.get('recommendation', '')
                break

        # Find all official reviews
        reviews = [note for note in forum_notes if 'Official_Review' in note.invitation]

        # Extract data for each review
        for review_note in reviews:
            review_id = review_note.id

            # Extract review content (V1 API - direct values)
            review_content = review_note.content
            review_text = review_content.get('review', '')

            # Handle different rating formats
            rating_field = review_content.get('rating', '')
            if isinstance(rating_field, str):
                # Format like "6: Marginally above acceptance threshold"
                rating = rating_field.split(':')[0].strip() if ':' in rating_field else rating_field
            else:
                rating = str(rating_field)

            confidence = review_content.get('confidence', '')

            # Get reviewer signature
            reviewer = review_note.signatures[0] if review_note.signatures else 'Anonymous'

            # Find rebuttal (author response to this review)
            rebuttal_text = self._find_rebuttal_for_review(forum_notes, review_id)

            row = {
                'id': forum_url,
                'paper_title': paper_title,
                'abstract': abstract,
                'reviewer': reviewer,
                'review': review_text,
                'rating': rating,
                'conf_rev': confidence,
                'metareview': metareview_text,
                'conf_meta': metareview_conf,
                'recommendation': decision,
                'rebuttal': rebuttal_text,  # NEW COLUMN
            }

            rows.append(row)

        return rows

    def _find_rebuttal_for_review(self, forum_notes: List, review_id: str) -> str:
        """
        Find author rebuttal that replies to a specific review.

        Simple approach: Look for notes that:
        1. Are posted by authors (check 'Official_Comment' or 'Author.*Comment')
        2. Reply to (replyto field = review_id)

        If multiple rebuttals found, concatenate with separator.
        If none found, return empty string.
        """
        rebuttals = []

        # Look through all forum notes for replies to this review
        for note in forum_notes:
            # Check if this note is a reply to the review
            if hasattr(note, 'replyto') and note.replyto == review_id:
                # Check if it's an author comment/rebuttal
                invitation = note.invitation if hasattr(note, 'invitation') else ''

                # Patterns that indicate author rebuttals
                author_patterns = ['Official_Comment', 'Author.*Comment', 'Comment']
                is_author_reply = any(pattern in invitation for pattern in author_patterns)

                # Also check signatures for author markers
                if hasattr(note, 'signatures'):
                    is_author_reply = is_author_reply or any('Authors' in sig for sig in note.signatures)

                if is_author_reply:
                    # Extract comment text (field name varies: 'comment', 'rebuttal', 'title')
                    rebuttal_content = (note.content.get('comment', '') or
                                       note.content.get('rebuttal', '') or
                                       note.content.get('title', ''))
                    if rebuttal_content:
                        rebuttals.append(rebuttal_content)

        # Concatenate multiple rebuttals with separator
        if len(rebuttals) > 1:
            return "\n\n--- ADDITIONAL RESPONSE ---\n\n".join(rebuttals)
        elif len(rebuttals) == 1:
            return rebuttals[0]
        else:
            return ''  # No rebuttal found

    def fetch_year(self, year: int, output_path: Optional[Path] = None, limit: Optional[int] = None) -> pd.DataFrame:
        """
        Fetch all ICLR data for a given year.

        Args:
            year: Conference year
            output_path: Where to save CSV (optional)
            limit: Limit number of papers to process (for testing)

        Returns:
            DataFrame with all reviews and rebuttals
        """
        logger.info(f"Starting fetch for ICLR {year}")

        venue_id = self.get_venue_id(year)
        submissions = self.fetch_submissions(venue_id)

        # Limit submissions for testing if specified
        if limit is not None:
            logger.info(f"⚠️  TEST MODE: Limiting to {limit} submissions (out of {len(submissions)})")
            submissions = submissions[:limit]

        all_rows = []

        # Process each submission
        for submission in tqdm(submissions, desc=f"Processing {year} submissions"):
            try:
                rows = self.extract_reviews_and_rebuttals(submission)
                all_rows.extend(rows)

                # Rate limiting: sleep briefly between submissions
                time.sleep(0.1)

            except Exception as e:
                logger.warning(f"Error processing submission {submission.id}: {e}")
                continue

        # Create DataFrame
        df = pd.DataFrame(all_rows)

        logger.info(f"Extracted {len(df)} reviews for {year}")
        logger.info(f"Reviews with rebuttals: {(df['rebuttal'] != '').sum()}")

        # Save to CSV if path provided
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            # Use QUOTE_ALL to properly escape newlines and quotes in text fields
            import csv
            df.to_csv(output_path, index=False, quoting=csv.QUOTE_ALL)
            logger.info(f"Saved to {output_path}")

        return df

    def validate_dataframe(self, df: pd.DataFrame, year: int):
        """Validate fetched data quality."""
        logger.info(f"Validating data for {year}")

        # Check row count
        if len(df) < 100:
            logger.warning(f"Low review count for {year}: {len(df)} (expected 500+)")

        # Check required columns
        required_cols = ['id', 'paper_title', 'review', 'rating', 'rebuttal']
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Check for empty reviews
        empty_reviews = df['review'].isna().sum()
        if empty_reviews > 0:
            logger.warning(f"{empty_reviews} reviews have missing text")

        # Rebuttal statistics
        total_reviews = len(df)
        with_rebuttals = (df['rebuttal'] != '').sum()
        rebuttal_pct = (with_rebuttals / total_reviews * 100) if total_reviews > 0 else 0

        logger.info(f"Validation summary for {year}:")
        logger.info(f"  Total reviews: {total_reviews}")
        logger.info(f"  With rebuttals: {with_rebuttals} ({rebuttal_pct:.1f}%)")
        logger.info(f"  Unique papers: {df['id'].nunique()}")


class ICLRDataFetcherV2:
    """Fetch ICLR reviews and rebuttals from the OpenReview API v2 (ICLR 2024+).

    ICLR moved to API v2 in 2024. Differences handled here vs the v1 fetcher:
    - client is openreview.api.OpenReviewClient on api2.openreview.net;
    - content fields are {"value": ...} wrappers;
    - reviews carry no single "review" field — the text is composed from the
      structured summary/strengths/weaknesses/questions sections;
    - notes have an `invitations` list instead of a single `invitation`;
    - the decision lives in a separate Decision note, not the meta-review.

    Output rows use the exact same CSV schema as the v1 fetcher, so the rest
    of the pipeline is unaffected.
    """

    REVIEW_SECTIONS = [
        ("Summary", "summary"),
        ("Strengths", "strengths"),
        ("Weaknesses", "weaknesses"),
        ("Questions", "questions"),
    ]

    def __init__(self, base_url='https://api2.openreview.net'):
        logger.info(f"Connecting to OpenReview API v2 at {base_url}")
        # OpenReview challenge-gates anonymous v2 access, so authenticated
        # requests are required. Prefer the project .env over any stale shell
        # exports of the same variables.
        try:
            from dotenv import load_dotenv
            load_dotenv(Path(__file__).resolve().parent.parent / '.env', override=True)
        except ImportError:
            pass
        username = os.environ.get('OPENREVIEW_USERNAME')
        password = os.environ.get('OPENREVIEW_PASSWORD')
        if not (username and password):
            raise RuntimeError(
                "OPENREVIEW_USERNAME/OPENREVIEW_PASSWORD are required for API v2 "
                "(anonymous access is challenge-gated) — set them in the project .env"
            )
        self.client = openreview.api.OpenReviewClient(
            baseurl=base_url, username=username, password=password
        )

    @staticmethod
    def _val(content: dict, key: str, default=''):
        """Unwrap a v2 {'value': ...} content field."""
        field = content.get(key)
        if isinstance(field, dict):
            return field.get('value', default)
        return field if field is not None else default

    @classmethod
    def _invitations_of(cls, note) -> str:
        invs = getattr(note, 'invitations', None) or []
        return ' '.join(invs)

    def _compose_review_text(self, content: dict) -> str:
        parts = []
        for label, key in self.REVIEW_SECTIONS:
            val = str(self._val(content, key, '')).strip()
            if val:
                parts.append(f"{label}:\n{val}")
        return "\n\n".join(parts)

    def extract_reviews_and_rebuttals(self, submission, forum_notes) -> List[Dict]:
        """Same output schema as the v1 fetcher (one row per review)."""
        forum_url = f"https://openreview.net/forum?id={submission.id}"
        paper_title = self._val(submission.content, 'title')
        abstract = self._val(submission.content, 'abstract')

        metareview_text, metareview_conf, decision = '', '', ''
        for note in forum_notes:
            invs = self._invitations_of(note)
            if 'Meta_Review' in invs:
                metareview_text = self._val(note.content, 'metareview')
                metareview_conf = self._val(note.content, 'confidence')
            elif '/-/Decision' in invs or invs.endswith('Decision'):
                decision = self._val(note.content, 'decision')

        reviews = [n for n in forum_notes if 'Official_Review' in self._invitations_of(n)]

        rows = []
        for review_note in reviews:
            content = review_note.content
            review_text = self._compose_review_text(content)
            if not review_text.strip():
                continue

            rating_field = str(self._val(content, 'rating', ''))
            rating = rating_field.split(':')[0].strip() if ':' in rating_field else rating_field
            confidence_field = str(self._val(content, 'confidence', ''))
            confidence = (confidence_field.split(':')[0].strip()
                          if ':' in confidence_field else confidence_field)
            reviewer = review_note.signatures[0] if review_note.signatures else 'Anonymous'
            rebuttal_text = self._find_rebuttal_for_review(forum_notes, review_note.id)

            rows.append({
                'id': forum_url,
                'paper_title': paper_title,
                'abstract': abstract,
                'reviewer': reviewer,
                'review': review_text,
                'rating': rating,
                'conf_rev': confidence,
                'metareview': metareview_text,
                'conf_meta': metareview_conf,
                'recommendation': decision,
                'rebuttal': rebuttal_text,
            })
        return rows

    def _find_rebuttal_for_review(self, forum_notes, review_id: str) -> str:
        rebuttals = []
        for note in forum_notes:
            if getattr(note, 'replyto', None) != review_id:
                continue
            invs = self._invitations_of(note)
            is_author_reply = ('Official_Comment' in invs or 'Rebuttal' in invs) and any(
                'Authors' in sig for sig in (note.signatures or [])
            )
            if is_author_reply:
                text = (self._val(note.content, 'comment')
                        or self._val(note.content, 'rebuttal')
                        or '')
                if str(text).strip():
                    rebuttals.append(str(text))
        if len(rebuttals) > 1:
            return "\n\n--- ADDITIONAL RESPONSE ---\n\n".join(rebuttals)
        return rebuttals[0] if rebuttals else ''

    def fetch_year(self, year: int, output_path: Optional[Path] = None,
                   limit: Optional[int] = None, min_reviews: int = 2) -> pd.DataFrame:
        """Fetch ICLR data for a v2 year.

        Unlike the v1 fetcher, `limit` counts papers that actually have
        >= min_reviews official reviews (withdrawn/desk-rejected submissions
        are skipped), so `--limit 100` yields 100 usable papers.
        """
        venue_id = f'ICLR.cc/{year}/Conference'
        logger.info(f"Fetching submission list for {venue_id}")
        submissions = self.client.get_all_notes(invitation=f'{venue_id}/-/Submission')
        submissions.sort(key=lambda n: n.number or 0)
        logger.info(f"Found {len(submissions)} submissions")

        all_rows = []
        papers_kept = 0
        for submission in tqdm(submissions, desc=f"Processing {year} submissions"):
            if limit is not None and papers_kept >= limit:
                break
            venueid = str(self._val(submission.content, 'venueid', ''))
            if 'Withdrawn' in venueid or 'Desk_Rejected' in venueid:
                continue
            try:
                forum_notes = self.client.get_notes(forum=submission.id)
                rows = self.extract_reviews_and_rebuttals(submission, forum_notes)
                if len(rows) < min_reviews:
                    continue
                all_rows.extend(rows)
                papers_kept += 1
                time.sleep(0.1)
            except Exception as e:
                logger.warning(f"Error processing submission {submission.id}: {e}")
                continue

        df = pd.DataFrame(all_rows)
        logger.info(f"Extracted {len(df)} reviews across {papers_kept} papers for {year}")
        if len(df):
            logger.info(f"Reviews with rebuttals: {(df['rebuttal'] != '').sum()}")

        if output_path and len(df):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            import csv
            df.to_csv(output_path, index=False, quoting=csv.QUOTE_ALL)
            logger.info(f"Saved to {output_path}")
        return df

    def validate_dataframe(self, df: pd.DataFrame, year: int):
        ICLRDataFetcher.validate_dataframe(self, df, year)


# ICLR moved to OpenReview API v2 starting with the 2024 conference.
FIRST_V2_YEAR = 2024


def main():
    """Fetch ICLR data with rebuttals."""
    import argparse
    from datetime import datetime

    current_year = datetime.now().year

    parser = argparse.ArgumentParser(
        description='Fetch ICLR review data from OpenReview API'
    )
    parser.add_argument(
        '--year',
        type=int,
        help='Fetch single year only'
    )
    parser.add_argument(
        '--start-year',
        type=int,
        default=2020,
        help='Start year for batch fetch (default: 2020)'
    )
    parser.add_argument(
        '--end-year',
        type=int,
        default=current_year,
        help=f'End year for batch fetch (default: {current_year})'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(__file__).resolve().parent.parent / 'data',
        help='Output directory for CSV files'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Limit number of papers to process (for testing)'
    )

    args = parser.parse_args()

    # Determine years to fetch
    if args.year:
        years_to_fetch = [args.year]
    else:
        years_to_fetch = list(range(args.start_year, args.end_year + 1))

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize fetchers lazily — v1 for pre-2024 years, v2 from 2024 on
    fetcher_v1, fetcher_v2 = None, None

    # Fetch each year
    for year in years_to_fetch:
        logger.info(f"\n{'='*60}")
        logger.info(f"FETCHING ICLR {year}")
        logger.info('='*60)

        output_path = output_dir / f'all_reviews_{year}.csv'

        try:
            if year >= FIRST_V2_YEAR:
                if fetcher_v2 is None:
                    fetcher_v2 = ICLRDataFetcherV2()
                fetcher = fetcher_v2
            else:
                if fetcher_v1 is None:
                    fetcher_v1 = ICLRDataFetcher()
                fetcher = fetcher_v1
            df = fetcher.fetch_year(year, output_path=output_path, limit=args.limit)
            fetcher.validate_dataframe(df, year)

        except Exception as e:
            logger.error(f"Failed to fetch {year}: {e}")
            continue

    logger.info("\n✓ Data fetching complete!")
    logger.info(f"Files saved to: {output_dir}")


if __name__ == '__main__':
    main()
