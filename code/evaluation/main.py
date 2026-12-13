"""Full-run evaluator checking Evidence, Reasoning, and Decision across all requests."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.config import DEFAULT_OUTPUT_CSV, EVAL_DIR, TRACES_DIR
from campaign_agent.db import CampaignDataStore
from campaign_agent.metrics import evaluate_case_deterministically

EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _parse_json_array(raw: str, col_name: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    try:
        val = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"{col_name} invalid JSON: {exc}"
    if not isinstance(val, list):
        return None, f"{col_name} is not a JSON array"
    for item in val:
        if not isinstance(item, dict):
            return None, f"{col_name} contains non-object element"
    return val, None


def evaluate_row(
    store: CampaignDataStore,
    request: dict[str, str],
    row: dict[str, str],
    traces_dir: Path,
) -> dict[str, Any]:
    """Evaluate a single generated CSV row and its agent trace against raw evidence."""
    case_id = request["case_id"]
    as_of = request["as_of"]
    budget_usd = float(request["budget_usd"] or 0.0)
    det = evaluate_case_deterministically(store, request)

    evidence_issues: list[str] = []
    reasoning_issues: list[str] = []
    decision_issues: list[str] = []

    # 1. Trace & Evidence checks
    trace_file = traces_dir / f"{case_id}.json"
    trace_ok = trace_file.exists()
    if not trace_ok:
        evidence_issues.append("missing agent trace JSON")
    else:
        try:
            trace = json.loads(trace_file.read_text(encoding="utf-8"))
            if trace.get("as_of") != as_of:
                evidence_issues.append(f"trace as_of mismatch ({trace.get('as_of')} != {as_of})")
        except json.JSONDecodeError:
            evidence_issues.append("corrupt agent trace JSON")

    ev_refs, err = _parse_json_array(row["evidence_refs_json"], "evidence_refs_json")
    if err:
        evidence_issues.append(err)
        ev_refs = []
    elif not ev_refs:
        evidence_issues.append("evidence_refs_json is empty")

    # Verify zero date leakage and no fabricated IDs in cited source_ids
    scope_ids = [s["scope_id"] for s in store.get_case_scopes(case_id)]
    valid_deliveries = {d["delivery_id"] for d in store.get_deliveries_for_scopes(scope_ids, as_of)}
    ab_rows = store.get_ab_tests_for_deliveries(list(valid_deliveries), as_of)
    for r in ab_rows:
        if store.get_delivery(r["delivery_id"], as_of):
            valid_deliveries.add(r["delivery_id"])
    # Also recognize valid peer deliveries explicitly referenced in the request question (still strictly enforcing <= as_of)
    for tok in set(re.findall(r"\bdelivery_\d+\b", request.get("question", ""))):
        if tok not in valid_deliveries:
            drow = store.get_delivery(tok, as_of)
            if drow:
                sc = store.get_scope(drow["scope_id"])
                ad = store.get_ad_details(drow["ad_id"])
                if (sc and sc.get("case_id") is None) or (ad and ad.get("ad_source") == "peer"):
                    valid_deliveries.add(tok)

    valid_limits = {l["limit_id"] for l in store.get_visible_ad_limits(scope_ids, as_of)}
    valid_ads = {a["ad_id"] for a in store.get_campaign_ads(request["campaign_id"])}
    valid_ab_ids = {r["comparison_id"] for r in ab_rows}
    valid_seg_ids = {v["segment_report_id"] for v in store.get_video_segments_for_deliveries(list(valid_deliveries), as_of)}
    valid_scope_set = set(scope_ids)

    for ref in ev_refs:
        sid = ref.get("source_id", "")
        if sid.startswith("delivery_") and sid not in valid_deliveries:
            evidence_issues.append(f"cited delivery {sid} not in case or not visible by {as_of}")
        if sid.startswith("ad-limit_") and sid not in valid_limits:
            evidence_issues.append(f"cited limit {sid} not visible by {as_of}")
        if sid.startswith("scope_") and sid not in valid_scope_set:
            evidence_issues.append(f"cited scope {sid} does not belong to {case_id}")
        if sid.startswith("ad_") and sid not in valid_ads:
            evidence_issues.append(f"cited ad {sid} does not belong to {request['campaign_id']}")
        if sid.startswith("ab-test_") and sid not in valid_ab_ids:
            evidence_issues.append(f"cited ab-test {sid} not visible by {as_of}")
        if sid.startswith("video-segment_") and sid not in valid_seg_ids:
            evidence_issues.append(f"cited video segment {sid} not visible by {as_of}")

    # 2. Reasoning & Schema checks
    allocs, err = _parse_json_array(row["allocations_json"], "allocations_json")
    if err:
        reasoning_issues.append(err)
        allocs = []

    dm, err = _parse_json_array(row["decision_metrics_json"], "decision_metrics_json")
    if err:
        reasoning_issues.append(err)
        dm = []

    cr, err = _parse_json_array(row["creative_recommendations_json"], "creative_recommendations_json")
    if err:
        reasoning_issues.append(err)
        cr = []
    else:
        for item in cr:
            if "ad_variant_id" not in item or not item.get("element") or not item.get("proposed_change"):
                reasoning_issues.append("creative_recommendations_json entry missing required keys (ad_variant_id, element, proposed_change)")
            if any(bad in item for bad in ("ad_id", "recommendation_type", "timestamp_range", "rationale")):
                reasoning_issues.append("creative_recommendations_json contains non-contract key")

    comps, err = _parse_json_array(row["comparisons_json"], "comparisons_json")
    if err:
        reasoning_issues.append(err)
        comps = []
    else:
        for comp in comps:
            if comp.get("status") not in ("analyzed", "proposed"):
                reasoning_issues.append(f"comparisons_json invalid status {comp.get('status')}")
            if comp.get("status") == "proposed":
                rule = str(comp.get("decision_rule") or "")
                if re.search(r"\b(cta|click rate|clicks per 100|playback)\b", rule, re.IGNORECASE) and not re.search(
                    r"\b(cost per|cpo|qualifying|fulfilled|confirmed|retained|net value|net contribution|outcomes?)\b",
                    rule,
                    re.IGNORECASE,
                ):
                    reasoning_issues.append("proposed decision_rule uses engagement/CTA rate instead of primary metric")
                if not det["constraints"].get("request_specifies_test_prices"):
                    if "estimated_cost_usd" in comp or "available_for_test_usd" in comp or "fits_budget" in comp:
                        reasoning_issues.append("proposed test includes unrequested estimated_cost_usd/available_for_test_usd")
        if det["constraints"].get("request_asks_for_proposed_test") and not any(
            c.get("status") == "proposed" for c in comps
        ):
            reasoning_issues.append("request asks for a proposed test but comparisons_json lacks status='proposed'")

    if not row.get("rationale", "").strip():
        reasoning_issues.append("rationale is empty")
    else:
        try:
            unalloc_chk = float(row["unallocated_budget_usd"])
        except (TypeError, ValueError):
            unalloc_chk = 0.0
        if unalloc_chk > 1e-6:
            budget_contradiction_patterns = [
                r"(?<!not\s)(?<!never\s)\b(?:the\s+|total\s+)?budget\s+(?:of\s+[^.;,]{1,25}\s+)?(?:is|was|are|has\s+been)\s+(?:fully\s+utiliz(?:ed|ing)|fully\s+spent|exhausted)(?!\s*(?:is|=|:)\s*false)\b",
                r"(?<!not\s)(?<!never\s)\bfully\s+utiliz(?:ed|ing)\s+(?:the\s+)?(?:total\s+)?(?:\$?\d[\d,\.]*\s+)?budget\b",
                r"\bis_fully_utilized\s*[:=]\s*true\b",
                r"(?<!not\s)\b100%\s+of\s+the\s+budget\b",
            ]
            if any(re.search(pat, row["rationale"], re.IGNORECASE) for pat in budget_contradiction_patterns):
                reasoning_issues.append("rationale claims full budget utilization despite positive unallocated_budget_usd")
        # Check for fabricated entity IDs in rationale
        for tok in set(re.findall(r"\b(?:ad_\d+|scope_\d+|delivery_\d+|ab-test_\d+)\b", row["rationale"])):
            if tok.startswith("ad_") and tok not in valid_ads:
                reasoning_issues.append(f"rationale mentions unknown ad ID {tok}")
            elif tok.startswith("scope_") and tok not in valid_scope_set:
                reasoning_issues.append(f"rationale mentions unknown scope ID {tok}")
            elif tok.startswith("delivery_") and tok not in valid_deliveries:
                reasoning_issues.append(f"rationale mentions unknown/future delivery ID {tok}")
            elif tok.startswith("ab-test_") and tok not in valid_ab_ids:
                reasoning_issues.append(f"rationale mentions unknown/future A/B test ID {tok}")

    # Verify decision_metrics_json matches deterministic raw metrics
    expected_dm = {(d["ad_variant_id"], d["scope"]["scope_id"]): d for d in det["decision_metrics_json"]}
    got_dm: dict[tuple[str, str], dict[str, Any]] = {}
    for d in dm:
        ad_v = d.get("ad_variant_id")
        sc = (d.get("scope") or {}).get("scope_id")
        if not ad_v or not sc:
            reasoning_issues.append("decision_metrics entry missing ad_variant_id or scope_id")
            continue
        got_dm[(ad_v, sc)] = d
        exp = expected_dm.get((ad_v, sc))
        if exp is None:
            reasoning_issues.append(f"decision_metrics includes ineligible/unknown pair ({ad_v}, {sc})")
        else:
            gp, ep = d.get("primary", {}), exp["primary"]
            gs, es = d.get("secondary", {}), exp["secondary"]
            if gp.get("value") != ep["value"] or gp.get("status") != ep["status"]:
                reasoning_issues.append(f"primary metric mismatch on ({ad_v}, {sc})")
            if gs.get("value") != es["value"] or gs.get("meets_limit") != es["meets_limit"]:
                reasoning_issues.append(f"secondary metric mismatch on ({ad_v}, {sc})")

    for comp in comps:
        if comp.get("status") == "proposed" and "estimated_cost_usd" in comp and "available_for_test_usd" in comp:
            est = comp.get("estimated_cost_usd")
            avail = comp.get("available_for_test_usd")
            fits = comp.get("fits_budget")
            if isinstance(est, (int, float)) and isinstance(avail, (int, float)) and isinstance(fits, bool):
                if (avail >= est - 1e-9) != fits:
                    reasoning_issues.append("proposed test fits_budget disagrees with available_for_test_usd vs estimated_cost_usd")

    # 3. Decision checks: budget reconciliation, eligibility, caps, secondary limit
    try:
        unalloc = float(row["unallocated_budget_usd"])
    except (TypeError, ValueError):
        decision_issues.append("unallocated_budget_usd is not numeric")
        unalloc = 0.0

    elig_map = {s["scope_id"]: s for s in det["eligible_scopes"]}
    active_limits = store.get_active_ad_limits_map(scope_ids, as_of)
    scope_totals: dict[str, float] = {}
    total_alloc = 0.0

    for a in allocs:
        aid = a.get("ad_variant_id")
        sid = (a.get("scope") or {}).get("scope_id")
        amt = a.get("allocation_usd")
        if not aid or not sid or not isinstance(amt, (int, float)) or amt <= 0:
            decision_issues.append(f"invalid allocation object {a}")
            continue
        total_alloc += float(amt)
        scope_totals[sid] = scope_totals.get(sid, 0.0) + float(amt)

        if sid not in elig_map:
            decision_issues.append(f"allocated to ineligible scope {sid}")
            continue
        lim = active_limits.get((sid, aid))
        if lim and lim["max_spend_usd"] is not None and float(amt) > float(lim["max_spend_usd"]) + 1e-6:
            decision_issues.append(f"allocation ({aid}, {sid})=${amt} exceeds ad_limit ${lim['max_spend_usd']}")

        dm_pair = expected_dm.get((aid, sid))
        if not dm_pair:
            decision_issues.append(f"allocated ({aid}, {sid}) has no delivery metrics")
        else:
            if dm_pair["primary"]["status"] != "confirmed":
                decision_issues.append(f"allocated ({aid}, {sid}) primary status is {dm_pair['primary']['status']}")
            if dm_pair["secondary"]["meets_limit"] is not True:
                decision_issues.append(f"allocated ({aid}, {sid}) fails secondary limit")

    for sid, stot in scope_totals.items():
        smax = elig_map.get(sid, {}).get("max_spend_usd")
        if smax is not None and stot > float(smax) + 1e-6:
            decision_issues.append(f"scope {sid} total ${stot} exceeds cap ${smax}")

    if abs((total_alloc + unalloc) - budget_usd) > 1e-4:
        decision_issues.append(f"budget mismatch: alloc {total_alloc} + unalloc {unalloc} != {budget_usd}")
    if unalloc < -1e-6:
        decision_issues.append(f"negative unallocated budget {unalloc}")

    exp_alloc_set = sorted(
        (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
        for a in det["allocations_json"]
    )
    got_alloc_set = sorted(
        (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
        for a in allocs
        if a.get("ad_variant_id") and (a.get("scope") or {}).get("scope_id") and isinstance(a.get("allocation_usd"), (int, float))
    )
    matches_det = (exp_alloc_set == got_alloc_set) and (abs(float(det["unallocated_budget_usd"]) - unalloc) < 1e-4)

    passed = not (evidence_issues or reasoning_issues or decision_issues)
    all_issues = evidence_issues + reasoning_issues + decision_issues
    return {
        "case_id": case_id,
        "verdict": "PASS" if passed else "FAIL",
        "evidence_ok": not evidence_issues,
        "reasoning_ok": not reasoning_issues,
        "decision_ok": not decision_issues,
        "matches_deterministic": matches_det,
        "issues": all_issues,
        "alloc_count": len(allocs),
        "allocated_usd": round(total_alloc, 2),
        "unallocated_usd": round(unalloc, 2),
        "evidence_refs_count": len(ev_refs),
    }


def run_evaluation(
    csv_path: Path,
    sample: bool = False,
    traces_dir: Path = TRACES_DIR,
    report_path: Path = EVAL_DIR / "evaluation.md",
) -> tuple[int, int]:
    """Evaluate generated CSV rows and write evaluation.md."""
    store = CampaignDataStore()
    try:
        requests = store.load_requests(sample=sample)
        req_map = {r["case_id"]: r for r in requests}

        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != EXPECTED_HEADER:
                raise ValueError(f"CSV header mismatch: {reader.fieldnames} != {EXPECTED_HEADER}")
            rows = list(reader)

        row_map = {r["case_id"]: r for r in rows}
        verdicts: list[dict[str, Any]] = []
        for req in requests:
            cid = req["case_id"]
            if cid not in row_map:
                verdicts.append(
                    {
                        "case_id": cid,
                        "verdict": "FAIL",
                        "evidence_ok": False,
                        "reasoning_ok": False,
                        "decision_ok": False,
                        "issues": ["missing row in output CSV"],
                        "alloc_count": 0,
                        "allocated_usd": 0.0,
                        "unallocated_usd": 0.0,
                        "evidence_refs_count": 0,
                    }
                )
            else:
                verdicts.append(evaluate_row(store, req, row_map[cid], traces_dir))

        pass_cnt = sum(1 for v in verdicts if v["verdict"] == "PASS")
        fail_cnt = len(verdicts) - pass_cnt
        ev_cnt = sum(1 for v in verdicts if v["evidence_ok"])
        rs_cnt = sum(1 for v in verdicts if v["reasoning_ok"])
        dc_cnt = sum(1 for v in verdicts if v["decision_ok"])
        det_cnt = sum(1 for v in verdicts if v.get("matches_deterministic", True))

        lines = [
            "# Agent Evaluation Report",
            "",
            f"- **Evaluated at (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
            f"- **CSV evaluated:** `{csv_path.name}` ({len(rows)} data rows)",
            f"- **Total scored cases:** {len(verdicts)}",
            f"- **Overall PASS:** {pass_cnt}/{len(verdicts)}",
            f"- **Overall FAIL:** {fail_cnt}/{len(verdicts)}",
            f"- **Evidence checks passed:** {ev_cnt}/{len(verdicts)}",
            f"- **Reasoning checks passed:** {rs_cnt}/{len(verdicts)}",
            f"- **Decision checks passed:** {dc_cnt}/{len(verdicts)}",
            f"- **Matches deterministic allocations:** {det_cnt}/{len(verdicts)}",
            "",
            "## Per-Case Verdicts",
            "",
            "| case_id | Verdict | Evidence | Reasoning | Decision | Summary / Reason |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for v in verdicts:
            ev = "PASS" if v["evidence_ok"] else "FAIL"
            rs = "PASS" if v["reasoning_ok"] else "FAIL"
            dc = "PASS" if v["decision_ok"] else "FAIL"
            if v["issues"]:
                note = "; ".join(v["issues"])
            else:
                note = (
                    f"Funded {v['alloc_count']} placement(s) totaling ${v['allocated_usd']} "
                    f"(${v['unallocated_usd']} unallocated); {v['evidence_refs_count']} citations verified against cutoff."
                )
            lines.append(f"| {v['case_id']} | **{v['verdict']}** | {ev} | {rs} | {dc} | {note} |")

        lines.append("")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
        return pass_cnt, fail_cnt
    finally:
        store.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate generated campaign agent output and traces.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_OUTPUT_CSV, help="Path to generated output CSV.")
    parser.add_argument("--sample", action="store_true", help="Evaluate against sample_marketing_requests.csv.")
    parser.add_argument("--traces-dir", type=Path, default=TRACES_DIR, help="Directory with saved traces.")
    parser.add_argument("--report", type=Path, default=EVAL_DIR / "evaluation.md", help="Output markdown report path.")
    args = parser.parse_args()

    pass_cnt, fail_cnt = run_evaluation(
        csv_path=args.csv,
        sample=args.sample,
        traces_dir=args.traces_dir,
        report_path=args.report,
    )
    print(f"Evaluation complete: {pass_cnt} PASS, {fail_cnt} FAIL -> {args.report}")
    return 0 if fail_cnt == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
