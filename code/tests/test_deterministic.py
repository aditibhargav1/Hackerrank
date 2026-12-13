"""Automated unit and integration tests for deterministic retrieval, metrics, caps, and evaluator."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.config import DATASET_DIR, LLMConfig
from campaign_agent.db import CampaignDataStore
from campaign_agent.llm_client import LLMClient, UsageTracker
from campaign_agent.media_inspector import MediaInspector
from campaign_agent.metrics import evaluate_case_deterministically
from campaign_agent.agent import (
    _needs_media_inspection,
    _sanitize_comparisons,
    _sanitize_creative_recommendations,
    run_single_case,
)
from evaluation.main import evaluate_row


@pytest.fixture(scope="module")
def store():
    s = CampaignDataStore()
    yield s
    s.close()


def test_sample_37_allocations_and_metrics_match_reference(store: CampaignDataStore):
    samples = store.load_requests(sample=True)
    with (DATASET_DIR / "sample_output.csv").open(newline="", encoding="utf-8") as f:
        ref = {r["case_id"]: r for r in csv.DictReader(f)}

    for req in samples:
        cid = req["case_id"]
        det = evaluate_case_deterministically(store, req)
        exp_alloc = sorted(
            (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
            for a in json.loads(ref[cid]["allocations_json"])
        )
        got_alloc = sorted(
            (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
            for a in det["allocations_json"]
        )
        assert got_alloc == exp_alloc, f"{cid}: {got_alloc} != {exp_alloc}"
        assert abs(float(det["unallocated_budget_usd"]) - float(ref[cid]["unallocated_budget_usd"])) < 1e-6


def test_as_of_cutoff_excludes_future_effective_limits(store: CampaignDataStore):
    reqs = {r["case_id"]: r for r in store.load_requests(sample=False)}
    # case_62 has as_of=2026-10-07, ad-limit_138 ($0) effective 2026-10-06, ad-limit_139 ($125) effective 2026-10-11
    det = evaluate_case_deterministically(store, reqs["case_62"])
    c_674 = [c for c in det["candidate_rows"] if c["scope_id"] == "scope_674"][0]
    assert c_674["ad_cap"] == 0.0
    assert not c_674["eligible_for_funding"]


def test_latest_outcome_report_selected_up_to_as_of(store: CampaignDataStore):
    # delivery_1003 has pending report on 2026-12-13 and confirmed report (22) on 2026-12-16
    pending = store.get_latest_outcome_reports("delivery_1003", "2026-12-14")["fulfilled_featured_multipack_order"]
    assert pending["count"] is None
    settled = store.get_latest_outcome_reports("delivery_1003", "2026-12-16")["fulfilled_featured_multipack_order"]
    assert settled["count"] == 22


def test_offline_agent_and_evaluator_on_samples(store: CampaignDataStore, tmp_path: Path):
    samples = store.load_requests(sample=True)[:5]
    llm = LLMClient(LLMConfig(provider="offline", model="offline-deterministic", api_key=None), UsageTracker())
    inspector = MediaInspector()
    for req in samples:
        row, trace = run_single_case(store, req, llm, inspector)
        tfile = tmp_path / f"{req['case_id']}.json"
        tfile.write_text(json.dumps(trace), encoding="utf-8")
        verdict = evaluate_row(store, req, row, tmp_path)
        assert verdict["verdict"] == "PASS", f"{req['case_id']} failed: {verdict['issues']}"


def test_media_trigger_and_sanitizers(store: CampaignDataStore):
    samples = {r["case_id"]: r for r in store.load_requests(sample=True)}
    det_01 = evaluate_case_deterministically(store, samples["case_01"])
    det_03 = evaluate_case_deterministically(store, samples["case_03"])
    assert _needs_media_inspection(samples["case_01"]["question"], det_01) is True
    assert _needs_media_inspection(samples["case_03"]["question"], det_03) is False

    cleaned_cr = _sanitize_creative_recommendations(
        [{"ad_id": "ad_13", "recommendation_type": "opening", "timestamp_range": "00:03-00:04", "rationale": "Lead with phone shot.", "source_id": "video-segment_02"}],
        {"video-segment_02"},
    )
    assert cleaned_cr == [
        {
            "ad_variant_id": "ad_13",
            "element": "opening",
            "proposed_change": "Lead with phone shot.",
            "reference": "00:03-00:04",
            "source_id": "video-segment_02",
        }
    ]

    cleaned_cmp = _sanitize_comparisons(
        [{"status": "proposed", "arms": ["A", "B"], "varied": ["opening"], "held_fixed": ["copy"], "decision_rule": "Switch if better.", "estimated_cost_usd": 144, "available_for_test_usd": 280, "fits_budget": True, "fits_deadline": True}],
        det_01,
        15,
    )
    assert "estimated_cost_usd" not in cleaned_cmp[0]
    assert "available_for_test_usd" not in cleaned_cmp[0]
    assert "fits_budget" not in cleaned_cmp[0]
    assert "fits_deadline" not in cleaned_cmp[0]
    # Also ensure request_asks_for_proposed_test guarantees a proposed entry even if LLM only emitted analyzed
    only_analyzed = _sanitize_comparisons(
        [{"status": "analyzed", "comparison_id": "ab-test_01", "arms": ["arm_01", "arm_02"], "varied": ["v"], "held_fixed": ["h"], "finding": "f"}],
        det_01,
        15,
    )
    assert any(c.get("status") == "proposed" for c in only_analyzed)
    # Generic analyzed varied and CTA-based proposed decision_rule must be corrected deterministically
    bad_comp = _sanitize_comparisons(
        [
            {"status": "analyzed", "comparison_id": "ab-test_01", "arms": ["arm_01", "arm_02"], "varied": ["Ad variant (ad_13 vs ad_12)"], "held_fixed": ["copy"], "finding": "f"},
            {"status": "proposed", "arms": ["A", "B"], "varied": ["opening"], "held_fixed": ["copy"], "decision_rule": "Switch if CTA click rate per 100 playbacks increases."},
        ],
        det_01,
        15,
    )
    assert "video to text only" in bad_comp[0]["varied"][0].lower()
    assert "cost per" in bad_comp[1]["decision_rule"].lower()
    assert "10" in bad_comp[1]["decision_rule"]

    # Evaluator must flag contradictory "fully utilized" when unallocated > 0, but allow "not fully utilized"
    llm_off = LLMClient(LLMConfig(provider="offline", model="offline-deterministic", api_key=None), UsageTracker())
    row_01, trace_01 = run_single_case(store, samples["case_01"], llm_off, MediaInspector())
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        (tp / "case_01.json").write_text(json.dumps(trace_01), encoding="utf-8")
        bad_row = dict(row_01, rationale="We allocated $165, fully utilizing the $180 budget.")
        assert evaluate_row(store, samples["case_01"], bad_row, tp)["verdict"] == "FAIL"
        bad_row2 = dict(row_01, rationale="Total budget of USD 180 is fully utilized (unallocated USD 0).")
        assert evaluate_row(store, samples["case_01"], bad_row2, tp)["verdict"] == "FAIL"
        ok_row = dict(row_01, rationale="Total budget is $180, with $165 allocated and $15 unallocated, so the budget is not fully utilized.")
        assert evaluate_row(store, samples["case_01"], ok_row, tp)["verdict"] == "PASS"
        ok_row2 = dict(row_01, rationale="Allocated $165, fully utilizing the specified delivery caps (fully utilized = false).")
        assert evaluate_row(store, samples["case_01"], ok_row2, tp)["verdict"] == "PASS"

    # Peer delivery referenced in question passes; fabricated delivery fails
    scored = {r["case_id"]: r for r in store.load_requests(sample=False)}
    row_131, trace_131 = run_single_case(store, scored["case_131"], llm_off, MediaInspector())
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        (tp / "case_131.json").write_text(json.dumps(trace_131), encoding="utf-8")
        peer_ok = dict(row_131, rationale=row_131["rationale"] + " Reference peer delivery_2024 cannot set target.")
        assert evaluate_row(store, scored["case_131"], peer_ok, tp)["verdict"] == "PASS"
        fake_bad = dict(row_131, rationale=row_131["rationale"] + " Also see delivery_999999.")
        assert evaluate_row(store, scored["case_131"], fake_bad, tp)["verdict"] == "FAIL"

    det_03 = evaluate_case_deterministically(store, samples["case_03"])
    s76 = det_03["scope_summaries"]["scope_76"]
    assert s76["highest_volume_overall"]["ad_id"] == "ad_08"
    assert s76["highest_volume_overall"]["meets_limit"] is False
    assert s76["highest_volume_overall"]["limit_threshold_count_in_cohort"] == 1
    assert s76["winning_funded_ads"][0]["ad_id"] == "ad_06"
