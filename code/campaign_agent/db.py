"""Read-only SQLite, CSV, and campaign brief data access with strict as_of cutoff."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Any

from .config import DATASET_DIR


class CampaignDataStore:
    """Provides deterministic, read-only retrieval tools across all dataset files."""

    def __init__(self, dataset_dir: Path | str = DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)
        self._conns: dict[str, sqlite3.Connection] = {}
        self._briefs_by_campaign: dict[str, dict[str, str]] = {}
        self._load_campaign_briefs()

    def _conn(self, db_name: str) -> sqlite3.Connection:
        if db_name not in self._conns:
            db_path = self.dataset_dir / db_name
            uri = f"file:{db_path.as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._conns[db_name] = conn
        return self._conns[db_name]

    def close(self) -> None:
        """Close all open SQLite connections."""
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()

    def _load_campaign_briefs(self) -> None:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        for md_file in sorted(briefs_dir.glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            m = re.search(r"Campaign ID\*\*?\s*`?(campaign_\d+)`?", text, re.IGNORECASE)
            if m:
                cid = m.group(1)
                self._briefs_by_campaign[cid] = {
                    "campaign_id": cid,
                    "filename": md_file.name,
                    "path": f"campaign_briefs/{md_file.name}",
                    "content": text,
                }

    def load_requests(self, sample: bool = False) -> list[dict[str, str]]:
        """Load scored requests or sample requests from CSV."""
        fname = "sample_marketing_requests.csv" if sample else "marketing_requests.csv"
        with (self.dataset_dir / fname).open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def get_campaign_brief(self, campaign_id: str) -> dict[str, str]:
        """Return the campaign brief markdown metadata and text for campaign_id."""
        return self._briefs_by_campaign.get(
            campaign_id,
            {"campaign_id": campaign_id, "filename": "", "path": "", "content": ""},
        )

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        """Return all scopes associated with a case_id."""
        cur = self._conn("case_scopes.sqlite").execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )
        return [dict(r) for r in cur.fetchall()]

    def get_scope(self, scope_id: str) -> dict[str, Any] | None:
        """Return a single scope row by scope_id."""
        cur = self._conn("case_scopes.sqlite").execute(
            "SELECT * FROM case_scopes WHERE scope_id = ?",
            (scope_id,),
        )
        row = cur.fetchone()
        return dict(row) if row else None

    def get_deliveries_for_scopes(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Return deliveries in scope_ids whose delivery_date <= as_of."""
        if not scope_ids:
            return []
        ph = ",".join("?" for _ in scope_ids)
        cur = self._conn("delivery_report.sqlite").execute(
            f"""
            SELECT * FROM delivery_report
            WHERE scope_id IN ({ph}) AND delivery_date <= ?
            ORDER BY delivery_id
            """,
            (*scope_ids, as_of),
        )
        return [dict(r) for r in cur.fetchall()]

    def get_delivery(self, delivery_id: str, as_of: str) -> dict[str, Any] | None:
        """Return a single delivery if delivery_date <= as_of."""
        cur = self._conn("delivery_report.sqlite").execute(
            "SELECT * FROM delivery_report WHERE delivery_id = ? AND delivery_date <= ?",
            (delivery_id, as_of),
        )
        row = cur.fetchone()
        return dict(row) if row else None

    def get_ad_details(self, ad_id: str) -> dict[str, Any] | None:
        """Return ad catalog entry for ad_id."""
        cur = self._conn("ads.sqlite").execute("SELECT * FROM ads WHERE ad_id = ?", (ad_id,))
        row = cur.fetchone()
        return dict(row) if row else None

    def get_campaign_ads(self, campaign_id: str) -> list[dict[str, Any]]:
        """Return all campaign and peer ads tagged to campaign_id."""
        cur = self._conn("ads.sqlite").execute(
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        )
        return [dict(r) for r in cur.fetchall()]

    def get_latest_outcome_reports(
        self, delivery_id: str, as_of: str
    ) -> dict[str, dict[str, Any]]:
        """Return the latest outcome/funnel report per event with reported_on <= as_of."""
        cur = self._conn("outcome_reports.sqlite").execute(
            """
            SELECT * FROM outcome_reports
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY reported_on ASC, report_id ASC
            """,
            (delivery_id, as_of),
        )
        latest: dict[str, dict[str, Any]] = {}
        for r in cur.fetchall():
            d = dict(r)
            latest[d["event"]] = d
        return latest

    def get_latest_secondary_reports(
        self, delivery_id: str, as_of: str
    ) -> dict[str, dict[str, Any]]:
        """Return the latest secondary report per metric with reported_on <= as_of."""
        cur = self._conn("secondary_reports.sqlite").execute(
            """
            SELECT * FROM secondary_reports
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY reported_on ASC, report_id ASC
            """,
            (delivery_id, as_of),
        )
        latest: dict[str, dict[str, Any]] = {}
        for r in cur.fetchall():
            d = dict(r)
            latest[d["metric"]] = d
        return latest

    def get_visible_ad_limits(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Return all ad_limits for scope_ids visible by reported_on <= as_of."""
        if not scope_ids:
            return []
        ph = ",".join("?" for _ in scope_ids)
        cur = self._conn("ad_limits.sqlite").execute(
            f"""
            SELECT * FROM ad_limits
            WHERE scope_id IN ({ph}) AND reported_on <= ?
            ORDER BY effective_on ASC, reported_on ASC, limit_id ASC
            """,
            (*scope_ids, as_of),
        )
        return [dict(r) for r in cur.fetchall()]

    def get_active_ad_limits_map(
        self, scope_ids: list[str], as_of: str
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Return latest active limit per (scope_id, ad_id) where reported_on <= as_of AND effective_on <= as_of."""
        visible = self.get_visible_ad_limits(scope_ids, as_of)
        active: dict[tuple[str, str], dict[str, Any]] = {}
        for row in visible:
            if row["effective_on"] <= as_of:
                active[(row["scope_id"], row["ad_id"])] = row
        return active

    def get_ab_tests_for_deliveries(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        """Return all A/B test rows referencing any delivery_id (expanded to whole comparison) visible by as_of."""
        if not delivery_ids:
            return []
        ph = ",".join("?" for _ in delivery_ids)
        conn = self._conn("ab_tests.sqlite")
        comp_ids = [
            r[0]
            for r in conn.execute(
                f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                (*delivery_ids, as_of),
            ).fetchall()
        ]
        if not comp_ids:
            return []
        cph = ",".join("?" for _ in comp_ids)
        cur = conn.execute(
            f"""
            SELECT * FROM ab_tests
            WHERE comparison_id IN ({cph}) AND reported_on <= ?
            ORDER BY comparison_id, arm_id, delivery_id
            """,
            (*comp_ids, as_of),
        )
        return [dict(r) for r in cur.fetchall()]

    def get_video_segments_for_deliveries(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        """Return video_segment_metrics rows for delivery_ids visible by as_of."""
        if not delivery_ids:
            return []
        ph = ",".join("?" for _ in delivery_ids)
        cur = self._conn("video_segment_metrics.sqlite").execute(
            f"""
            SELECT * FROM video_segment_metrics
            WHERE delivery_id IN ({ph}) AND reported_on <= ?
            ORDER BY delivery_id, segment_start_ms, segment_report_id
            """,
            (*delivery_ids, as_of),
        )
        return [dict(r) for r in cur.fetchall()]
