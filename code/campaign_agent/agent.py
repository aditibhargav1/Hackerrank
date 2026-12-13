"""Campaign allocation agent orchestrating tools, media inspection, LLM synthesis, and verification."""

from __future__ import annotations

import json
import re
from typing import Any

from .db import CampaignDataStore
from .llm_client import LLMClient
from .media_inspector import MediaInspector
from .metrics import evaluate_case_deterministically


SYSTEM_PROMPT = """You are a senior marketing analytics agent for an ad agency.
Given strictly cutoff-filtered (reported_on <= as_of) SQLite metrics, campaign briefs, A/B test arms, video segment metrics, ad limits, and creative/media details, produce a valid JSON decision matching the agency output contract.

CRITICAL RULES:
1. Never invent numbers, dates, report IDs, ad IDs, scope IDs, test costs, or regions. Only state facts directly present in the provided evidence packet.
2. creative_recommendations_json:
   - Only include entries when the question explicitly asks for a creative edit, opening/timestamp change, copy/CTA edit, image/video recommendation, or new creative brief. Otherwise return [].
   - Each object MUST follow dataset/output_json.md using ONLY these keys:
     {"ad_variant_id": "ad_13" (or null for a brand-new creative), "element": "video opening", "proposed_change": "...", "reference": "00:03–00:04" (exact timestamp/copy/image detail when relevant), "reason": "...", "source_id": "video-segment_02"}
   - NEVER use keys named "ad_id", "scope_id", "recommendation_type", "timestamp_range", or "rationale" inside creative_recommendations_json.
   - When video_segments show a high-CTA-rate segment later in a video and the question asks for an opening-shot test, recommend leading with that high-performing segment (citing its exact timestamp range and segment_report_id) rather than the weak 00:00 opening. Match each video_segment strictly to its own `matched_visual_scenes` (do NOT pull scenes from later segments like 5.90s into 00:03–00:04).
3. comparisons_json:
   - Include entries when completed ab_tests exist OR when test_constraints.request_asks_for_proposed_test is true. Otherwise return [].
   - When ab_tests exist, include status="analyzed" for each relevant completed test: {"status": "analyzed", "comparison_id": "ab-test_01", "arms": ["arm_01", "arm_02"], "varied": ["..."], "held_fixed": ["..."], "finding": "Concise summary with spend, primary outcomes/CPO, secondary counts/rate, and exact limit operator/pass/fail."}
     * IMPORTANT: In `varied`, describe the ACTUAL creative/element difference from `ab_tests.comparison_varied_summary` (e.g., "video attached versus text only", not generic "ad_13 vs ad_12").
   - Whenever test_constraints.request_asks_for_proposed_test is true, you MUST ALSO include a status="proposed" entry: {"status": "proposed", "comparison_id": null, "arms": ["short arm A label", "short arm B label"], "varied": ["..."], "held_fixed": ["..."], "decision_rule": "Exact primary + secondary rule."}
     * IMPORTANT: `decision_rule` MUST judge switching on the client's primary metric (`request.objective` on `request.success_event`, e.g., lower cost per fulfilled order / higher confirmed outcomes / higher net value) AND keeping `request.secondary_metric` `request.secondary_operator` `request.secondary_limit_pct%`. Segment engagement (such as CTA click rate) is only diagnostic for choosing what to test—NEVER make CTA click rate the primary switching criterion in `decision_rule`.
   - ONLY include "estimated_cost_usd", "available_for_test_usd", and "fits_budget" if test_constraints.request_specifies_test_prices is true (using test_constraints.available_for_test_usd, which is the unallocated budget left AFTER rollout—NEVER the campaign brief's total testing allowance!).
   - ONLY include "fits_deadline" if test_constraints.request_specifies_test_result_deadline is true.
4. rationale:
   - Write 2-4 crisp, accurate sentences directly answering every sub-question in the request (exact tolerance counts, percentage-point gaps, pending report settles_on dates, booking order, or why an ineligible/zero-cap scope cannot receive funds).
   - BUDGET RECONCILIATION RULE: Always respect `budget_summary`: state total budget (`total_budget_usd`), total allocated (`total_allocated_usd`), and remaining unallocated (`unallocated_budget_usd`). When `budget_summary.is_fully_utilized` is false (`unallocated_budget_usd > 0`), NEVER claim the budget was "fully utilized", "fully spent", or "exhausted".
   - Use exact region, audience, age_band, scope_id, delivery_id, and ad_id from the packet; never associate a delivery_id with a scope_id unless the packet explicitly pairs them.
   - If a scope has buy_status="ENDED / CLOSED (max_spend_usd=0...)", state clearly that that buy/scope is closed/ended and unallocated funds remain unspent (NOT reserved for that closed scope).
   - Use scope_summaries to distinguish `highest_volume_overall` (which may have FAILED the secondary guardrail in `failed_higher_volume_candidates`) from `winning_funded_ads`! When asked about a volume leader's tolerance under the limit, report the `highest_volume_overall` candidate (including its failing counts) and its exact `limit_threshold_count_in_cohort`.
   - If you disqualify a candidate via `disqualified_pairs`, NEVER describe that disqualified candidate's outcomes as funded results, and align budget figures with the post-disqualification allocations.
5. You MUST include `"disqualified_pairs": [{"ad_id": "...", "scope_id": "...", "reason": "..."}]` whenever a visual media inspection, ad CTA check (e.g., `visible_ad_limits.reason` requires `"Request a demo"` or `"Book Now"` while the ad's `cta` is `"Learn More"`), or an explicit question-only rule disqualifies an otherwise-eligible candidate! Do NOT merely mention that the ad is ineligible in `rationale` without listing it in `disqualified_pairs`. Otherwise return [].

Return STRICT JSON with exactly these keys:
{
  "creative_recommendations_json": [...],
  "comparisons_json": [...],
  "extra_evidence_refs": [{"source_id": "...", "detail": "..."}],
  "disqualified_pairs": [],
  "rationale": "..."
}
"""


def _needs_media_inspection(question: str, det: dict[str, Any]) -> bool:
    if det["video_segments"]:
        return True
    if det["ab_tests"]:
        for ab in det["ab_tests"]:
            for arm in ab.get("arms", []):
                if re.search(
                    r"\b(image|still|photo|video|attachment|scene|cup|flavor|color|shoe|sku|copy|caption|cta|headline)\b",
                    arm.get("changed_element", ""),
                    re.IGNORECASE,
                ):
                    return True
    if re.search(
        r"\b(image|still|photo|video|opening|shot|timestamp|scene|visual|shoe|cup|flavor|color|sku|peer|benchmark|copy|cta|button|headline|wording|sentence|message|new creative|creative edit|creative brief)\b",
        question,
        re.IGNORECASE,
    ):
        return True
    for lim in det.get("visible_ad_limits", []):
        if re.search(r"\b(image|still|video|sku|visibly|media as served)\b", lim.get("reason", ""), re.IGNORECASE):
            return True
    return False


def _sanitize_creative_recommendations(
    raw_items: Any,
    valid_source_ids: set[str],
) -> list[dict[str, Any]]:
    """Enforce exact dataset/output_json.md keys on creative_recommendations_json."""
    if not isinstance(raw_items, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        ad_var = item.get("ad_variant_id")
        if ad_var is None and "ad_id" in item:
            ad_var = item.get("ad_id")
        element = str(item.get("element") or item.get("recommendation_type") or "creative").strip()
        proposed_change = str(item.get("proposed_change") or item.get("rationale") or "").strip()
        if not proposed_change:
            continue
        rec: dict[str, Any] = {
            "ad_variant_id": ad_var,
            "element": element,
            "proposed_change": proposed_change,
        }
        ref = item.get("reference") or item.get("timestamp_range")
        if ref:
            rec["reference"] = str(ref).strip()
        reason = item.get("reason")
        if reason and str(reason).strip() != proposed_change:
            rec["reason"] = str(reason).strip()
        src = item.get("source_id")
        if src and str(src) in valid_source_ids:
            rec["source_id"] = str(src)
        cleaned.append(rec)
    return cleaned


def _sanitize_comparisons(
    raw_items: Any,
    det: dict[str, Any],
    unallocated_usd: float | int,
) -> list[dict[str, Any]]:
    """Enforce schema and prevent invented test cost/budget/deadline fields."""
    if not isinstance(raw_items, list):
        return []
    specifies_prices = bool(det["constraints"].get("request_specifies_test_prices"))
    specifies_deadline = bool(det["constraints"].get("request_specifies_test_result_deadline"))
    cleaned: list[dict[str, Any]] = []

    ab_by_id = {ab["comparison_id"]: ab for ab in det.get("ab_tests", [])}

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        status = item.get("status")
        if status not in ("analyzed", "proposed"):
            continue
        entry: dict[str, Any] = {
            "status": status,
            "comparison_id": item.get("comparison_id") if status == "analyzed" else None,
            "arms": [str(a) for a in (item.get("arms") or [])],
            "varied": [str(v) for v in (item.get("varied") or [])],
            "held_fixed": [str(h) for h in (item.get("held_fixed") or [])],
        }
        if status == "analyzed":
            cid = entry["comparison_id"]
            if cid in ab_by_id:
                varied_txt = " ".join(entry["varied"]).strip()
                if not varied_txt or re.match(r"^(?:ad\s*variant|ad_\d+|variant)\b", varied_txt, re.IGNORECASE):
                    summary = ab_by_id[cid].get("comparison_varied_summary")
                    if summary:
                        entry["varied"] = [summary]
            if item.get("finding"):
                entry["finding"] = str(item["finding"]).strip()
        else:
            rule = str(item.get("decision_rule") or "").strip()
            uses_engagement_as_primary = bool(
                re.search(r"\b(cta|click rate|clicks per 100|playback)\b", rule, re.IGNORECASE)
                and not re.search(
                    r"\b(cost per|cpo|qualifying|fulfilled|confirmed|retained|net value|net contribution|outcomes?)\b",
                    rule,
                    re.IGNORECASE,
                )
            )
            primary_phrase = {
                "cost_per_outcome": f"lowers cost per {det['success_event'].replace('_', ' ')}",
                "max_confirmed_outcomes": f"increases confirmed {det['success_event'].replace('_', ' ')}",
                "net_value": f"increases net value from {det['success_event'].replace('_', ' ')}",
            }.get(det["objective"], f"improves {det['objective']}")
            sec_phrase = f"{det['secondary_metric'].replace('_', ' ')} stays {det['secondary_operator']} {det['secondary_limit_pct']}%"
            if not rule or uses_engagement_as_primary:
                entry["decision_rule"] = f"Switch if the test variant {primary_phrase} and {sec_phrase} after both arms settle."
            else:
                entry["decision_rule"] = rule
            if specifies_prices and isinstance(item.get("estimated_cost_usd"), (int, float)):
                est = float(item["estimated_cost_usd"])
                avail = float(unallocated_usd)
                entry["estimated_cost_usd"] = int(est) if est == int(est) else round(est, 2)
                entry["available_for_test_usd"] = int(avail) if avail == int(avail) else round(avail, 2)
                entry["fits_budget"] = avail >= est - 1e-9
            if specifies_deadline and isinstance(item.get("fits_deadline"), bool):
                entry["fits_deadline"] = item["fits_deadline"]
        cleaned.append(entry)

    # Guarantee a "proposed" entry when explicitly requested in the question
    if det["constraints"].get("request_asks_for_proposed_test") and not any(
        c.get("status") == "proposed" for c in cleaned
    ):
        proposed: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": ["Current creative", "Proposed test variant"],
            "varied": ["proposed creative change"],
            "held_fixed": ["audience", "placement", "copy", "CTA", "offer"],
            "decision_rule": (
                f"Switch if primary {det['objective']} improves and "
                f"{det['secondary_metric']} stays {det['secondary_operator']} {det['secondary_limit_pct']}%."
            ),
        }
        if det["video_segments"]:
            best_seg = max(det["video_segments"], key=lambda x: x["cta_clicks_per_100_playbacks"])
            proposed["arms"] = ["Current opening", f"Lead with {best_seg['timestamp_range']} segment"]
            proposed["varied"] = ["opening scene"]
        per_arm = det["constraints"].get("test_min_per_arm_usd")
        if specifies_prices and per_arm is not None:
            est = round(per_arm * 2, 2)
            avail = float(unallocated_usd)
            proposed["estimated_cost_usd"] = int(est) if est == int(est) else est
            proposed["available_for_test_usd"] = int(avail) if avail == int(avail) else avail
            proposed["fits_budget"] = avail >= est - 1e-9
        cleaned.append(proposed)

    return cleaned


def _attach_visual_scenes_to_segments(
    video_segments: list[dict[str, Any]],
    ads_info: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Align each video_segment_metrics window with scene_timeline entries falling in that window."""
    timeline_by_ad: dict[str, list[str]] = {}
    for ad in ads_info:
        mi = ad.get("media_inspection") or {}
        if mi.get("scene_timeline"):
            timeline_by_ad[ad["ad_id"]] = mi["scene_timeline"]

    enriched: list[dict[str, Any]] = []
    for seg in video_segments:
        s = dict(seg)
        start_s = seg["segment_start_ms"] / 1000.0
        end_s = seg["segment_end_ms"] / 1000.0
        matched: list[str] = []
        for entry in timeline_by_ad.get(seg.get("ad_id") or "", []):
            m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*s\b", entry)
            if m:
                ts = float(m.group(1))
                if start_s - 1e-6 <= ts <= end_s + 1e-6:
                    matched.append(entry)
        s["matched_visual_scenes"] = matched
        enriched.append(s)
    return enriched


def _deterministic_fallback_synthesis(request: dict[str, str], det: dict[str, Any]) -> dict[str, Any]:
    """Build deterministic comparisons, creative recs, and rationale without an LLM."""
    q = request["question"]
    allocs = det["allocations_json"]
    unalloc = det["unallocated_budget_usd"]
    comp_out: list[dict[str, Any]] = []
    creative_out: list[dict[str, Any]] = []

    # Completed A/B tests
    for ab in det["ab_tests"]:
        arm_strs = []
        for a in ab["arms"]:
            cpo_txt = f"${a['cost_per_outcome']}" if a["cost_per_outcome"] is not None else "pending"
            sec_txt = f"{a['secondary_rate_pct']}%" if a["secondary_rate_pct"] is not None else "pending"
            arm_strs.append(
                f"{a['arm_id']} ({', '.join(a['ad_ids'])}): {cpo_txt} CPO, {sec_txt} secondary ({a['secondary_counts']}, meets_limit={a['meets_limit']})"
            )
        comp_out.append(
            {
                "status": "analyzed",
                "comparison_id": ab["comparison_id"],
                "arms": [a["arm_id"] for a in ab["arms"]],
                "varied": [ab["arms"][-1]["changed_element"][:140]] if ab["arms"] else [],
                "held_fixed": [ab["arms"][0]["held_fixed"][:140]] if ab["arms"] else [],
                "finding": "; ".join(arm_strs),
            }
        )

    # Video segment recommendation when question asks for timestamp/opening test
    if det["video_segments"] and re.search(r"\b(test|timestamp|opening|opener|edit|segment)\b", q, re.IGNORECASE):
        best_seg = max(det["video_segments"], key=lambda x: x["cta_clicks_per_100_playbacks"])
        creative_out.append(
            {
                "ad_variant_id": best_seg["ad_id"],
                "element": "video opening",
                "reference": best_seg["timestamp_range"],
                "proposed_change": f"Test opening with the {best_seg['timestamp_range']} segment ({best_seg['cta_clicks']} CTA clicks / {best_seg['playbacks_at_start']} starts).",
                "source_id": best_seg["segment_report_id"],
            }
        )
        if not any(c["status"] == "proposed" for c in comp_out):
            comp_out.append(
                {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": ["Current creative", f"Lead with {best_seg['timestamp_range']} segment"],
                    "varied": ["opening scene"],
                    "held_fixed": ["audience", "placement", "copy", "CTA", "offer"],
                    "decision_rule": f"Switch if primary {det['objective']} improves and {det['secondary_metric']} stays {det['secondary_operator']} {det['secondary_limit_pct']}%.",
                }
            )
    elif re.search(r"\b(propose|draft|sketch|recommend).*?\b(A/B|test|comparison)\b", q, re.IGNORECASE):
        proposed: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": ["Current control creative", "Edited variant"],
            "varied": ["single proposed creative edit"],
            "held_fixed": ["audience", "placement", "offer", "CTA"],
            "decision_rule": f"Switch if primary {det['objective']} improves and {det['secondary_metric']} stays {det['secondary_operator']} {det['secondary_limit_pct']}%.",
        }
        per_arm = det["constraints"].get("test_min_per_arm_usd")
        if per_arm is not None:
            est = round(per_arm * 2, 2)
            avail = float(unalloc)
            proposed["estimated_cost_usd"] = int(est) if est == int(est) else est
            proposed["available_for_test_usd"] = int(avail) if avail == int(avail) else avail
            proposed["fits_budget"] = avail >= est - 1e-9
        comp_out.append(proposed)

    if allocs:
        parts = [f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})" for a in allocs]
        rationale = (
            f"Allocate {', '.join(parts)}, leaving ${unalloc} unallocated. "
            f"Selected placements pass {det['secondary_metric']} {det['secondary_operator']} {det['secondary_limit_pct']}% "
            f"based on reports settled by {det['as_of']}."
        )
    else:
        reasons = []
        for c in det["candidate_rows"][:4]:
            if c["disqualify_reasons"]:
                reasons.append(f"{c['ad_id']} ({c['scope_id']}): {', '.join(c['disqualify_reasons'])}")
        reason_txt = "; ".join(reasons) if reasons else "no eligible placement met all limits"
        rationale = f"Leave ${unalloc} unallocated as of {det['as_of']} because {reason_txt}."

    return {
        "creative_recommendations_json": creative_out,
        "comparisons_json": comp_out,
        "extra_evidence_refs": [],
        "disqualified_pairs": [],
        "rationale": rationale,
    }


def _recompute_allocations_excluding(
    det: dict[str, Any],
    disqualified: set[tuple[str, str]],
) -> tuple[list[dict[str, Any]], float | int]:
    if not disqualified:
        return det["allocations_json"], det["unallocated_budget_usd"]

    budget_usd = float(det["budget_usd"] or 0.0)
    objective = det["objective"]
    sec_op = det["secondary_operator"]
    is_excl = det["constraints"]["is_full_budget_exclusive"]

    fundable = [
        c
        for c in det["candidate_rows"]
        if c["eligible_for_funding"] and (c["ad_id"], c["scope_id"]) not in disqualified
    ]

    def _sort_key(c: dict[str, Any]) -> tuple[Any, ...]:
        sec_tie = (c["secondary_val"] or 0.0) if sec_op == "<=" else -(c["secondary_val"] or 0.0)
        if objective == "cost_per_outcome":
            return (float(c["primary_val"]), -(c["qualifying_outcomes"] or 0), sec_tie, c["scope_id"], c["ad_id"])
        if objective == "max_confirmed_outcomes":
            if is_excl and c["projected_outcomes"] is not None:
                return (-c["projected_outcomes"], -(c["efficiency_per_dollar"] or 0.0), sec_tie, c["scope_id"], c["ad_id"])
            return (-(c["efficiency_per_dollar"] or 0.0), -(c["qualifying_outcomes"] or 0), sec_tie, c["scope_id"], c["ad_id"])
        if is_excl and c["projected_net_value"] is not None:
            return (-c["projected_net_value"], -(c["efficiency_per_dollar"] or 0.0), sec_tie, c["scope_id"], c["ad_id"])
        return (-(c["efficiency_per_dollar"] or 0.0), -float(c["primary_val"] or 0.0), sec_tie, c["scope_id"], c["ad_id"])

    fundable.sort(key=_sort_key)
    allocations: list[dict[str, Any]] = []
    remaining_budget = budget_usd
    remaining_scope_cap = {
        s["scope_id"]: float(s["max_spend_usd"]) if s["max_spend_usd"] is not None else float("inf")
        for s in det["eligible_scopes"]
    }

    for c in fundable:
        if remaining_budget <= 1e-9:
            break
        sid = c["scope_id"]
        avail = remaining_scope_cap.get(sid, 0.0)
        if avail <= 1e-9:
            continue
        amt = min(remaining_budget, avail, c["effective_cap"])
        if amt > 1e-9:
            val = round(amt, 2)
            allocations.append(
                {
                    "ad_variant_id": c["ad_id"],
                    "scope": {"scope_id": sid},
                    "allocation_usd": int(round(val)) if abs(val - round(val)) < 1e-9 else val,
                }
            )
            remaining_budget = round(remaining_budget - val, 2)
            remaining_scope_cap[sid] -= val
            if is_excl:
                break

    unalloc = round(max(0.0, remaining_budget), 2)
    unalloc_clean: float | int = int(round(unalloc)) if abs(unalloc - round(unalloc)) < 1e-9 else unalloc
    return allocations, unalloc_clean


def run_single_case(
    store: CampaignDataStore,
    request: dict[str, str],
    llm: LLMClient,
    media_inspector: MediaInspector,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Process one marketing request end-to-end and return (csv_row, full_trace)."""
    case_id = request["case_id"]
    campaign_id = request["campaign_id"]
    as_of = request["as_of"]

    # Step 1: Deterministic retrieval & calculations
    det = evaluate_case_deterministically(store, request)
    tool_steps: list[dict[str, Any]] = [
        {
            "tool": "retrieve_and_compute_metrics",
            "case_id": case_id,
            "as_of": as_of,
            "eligible_scopes": [s["scope_id"] for s in det["eligible_scopes"]],
            "candidates_evaluated": len(det["candidate_rows"]),
            "deterministic_allocations": det["allocations_json"],
        }
    ]

    # Step 2: Gather ad catalog & inspect media if relevant
    all_campaign_ads = store.get_campaign_ads(campaign_id)
    relevant_ad_ids = {c["ad_id"] for c in det["candidate_rows"]}
    for ab in det["ab_tests"]:
        for a in ab["arms"]:
            relevant_ad_ids.update(a["ad_ids"])
    if re.search(r"\b(peer|competitor|benchmark)\b", request["question"], re.IGNORECASE):
        for ad in all_campaign_ads:
            if ad["ad_source"] == "peer":
                relevant_ad_ids.add(ad["ad_id"])

    ads_info: list[dict[str, Any]] = []
    inspect_media = _needs_media_inspection(request["question"], det)
    seg_windows_by_ad: dict[str, list[tuple[int, int]]] = {}
    for v in det["video_segments"]:
        if v["ad_id"]:
            seg_windows_by_ad.setdefault(v["ad_id"], []).append((v["segment_start_ms"], v["segment_end_ms"]))

    for ad in all_campaign_ads:
        if ad["ad_id"] not in relevant_ad_ids:
            continue
        entry = dict(ad)
        if inspect_media and ad.get("media_path"):
            media_meta = media_inspector.inspect_with_llm(
                ad_row=ad,
                llm=llm,
                case_id=case_id,
                segment_windows_ms=seg_windows_by_ad.get(ad["ad_id"]),
            )
            entry["media_inspection"] = media_meta
            tool_steps.append(
                {
                    "tool": "inspect_media",
                    "ad_id": ad["ad_id"],
                    "media_path": ad["media_path"],
                    "cached": media_meta.get("cached", False),
                    "has_visual_summary": bool(media_meta.get("visual_summary")),
                }
            )
        ads_info.append(entry)

    # Step 3: LLM synthesis (or deterministic offline synthesis)
    valid_known_sources = {e["source_id"] for e in det["evidence_refs_json"]} | {
        a["ad_id"] for a in ads_info
    }
    enriched_video_segments = _attach_visual_scenes_to_segments(det["video_segments"], ads_info)

    total_allocated = round(sum(float(a["allocation_usd"]) for a in det["allocations_json"]), 2)
    total_alloc_clean: float | int = (
        int(round(total_allocated)) if abs(total_allocated - round(total_allocated)) < 1e-9 else total_allocated
    )

    if llm.is_live:
        evidence_packet = {
            "request": request,
            "campaign_brief": det["brief"]["content"],
            "budget_summary": {
                "total_budget_usd": det["budget_usd"],
                "total_allocated_usd": total_alloc_clean,
                "unallocated_budget_usd": det["unallocated_budget_usd"],
                "is_fully_utilized": float(det["unallocated_budget_usd"]) <= 1e-9,
            },
            "eligible_scopes": det["eligible_scopes"],
            "ineligible_scopes": det["ineligible_scopes"],
            "ineligible_deliveries": det["ineligible_deliveries_summary"],
            "scope_summaries": det["scope_summaries"],
            "candidate_evaluations": det["candidate_rows"],
            "deterministic_allocations": det["allocations_json"],
            "deterministic_unallocated_usd": det["unallocated_budget_usd"],
            "test_constraints": {
                "request_asks_for_proposed_test": det["constraints"]["request_asks_for_proposed_test"],
                "request_specifies_test_prices": det["constraints"]["request_specifies_test_prices"],
                "request_specifies_test_result_deadline": det["constraints"]["request_specifies_test_result_deadline"],
                "test_min_per_arm_usd": det["constraints"]["test_min_per_arm_usd"],
                "available_for_test_usd": det["unallocated_budget_usd"],
            },
            "visible_ad_limits": det["visible_ad_limits"],
            "ab_tests": det["ab_tests"],
            "video_segments": enriched_video_segments,
            "ads_catalog_and_media": ads_info,
            "available_source_ids": sorted(valid_known_sources),
        }
        user_prompt = (
            "Analyze this verified evidence packet and produce the required JSON response.\n\n"
            + json.dumps(evidence_packet, ensure_ascii=False, indent=2)
        )
        llm_out = llm.generate_json(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            case_id=case_id,
            call_type="case_synthesis",
        )
        tool_steps.append({"tool": "llm_synthesis", "provider": llm.config.provider, "model": llm.config.model})
    else:
        llm_out = _deterministic_fallback_synthesis(request, det)
        tool_steps.append({"tool": "offline_synthesis"})

    # Step 4: Deterministic post-verification & sanitization
    disq_set: set[tuple[str, str]] = set()
    for item in llm_out.get("disqualified_pairs") or []:
        if isinstance(item, dict) and item.get("ad_id") and item.get("scope_id"):
            disq_set.add((str(item["ad_id"]), str(item["scope_id"])))

    allocations, unallocated_usd = _recompute_allocations_excluding(det, disq_set)

    # If reasoning disqualified any candidate(s), synchronize rationale against post-disqualification state
    if llm.is_live and disq_set:
        post_alloc_total = round(sum(float(a["allocation_usd"]) for a in allocations), 2)
        post_alloc_clean: float | int = (
            int(round(post_alloc_total)) if abs(post_alloc_total - round(post_alloc_total)) < 1e-9 else post_alloc_total
        )
        post_budget_summary = {
            "total_budget_usd": det["budget_usd"],
            "total_allocated_usd": post_alloc_clean,
            "unallocated_budget_usd": unallocated_usd,
            "is_fully_utilized": float(unallocated_usd) <= 1e-9,
        }
        funded_details = [
            c for c in det["candidate_rows"]
            if any(a["ad_variant_id"] == c["ad_id"] and a["scope"]["scope_id"] == c["scope_id"] for a in allocations)
        ]
        disq_details = [
            c for c in det["candidate_rows"]
            if (c["ad_id"], c["scope_id"]) in disq_set
        ]
        sync_prompt = (
            "Rewrite ONLY the rationale (2-4 accurate sentences) so it strictly matches the FINAL post-disqualification "
            "allocations and budget summary below. Preserve all factual evidence from the draft rationale, NEVER claim "
            "the budget is fully utilized if is_fully_utilized is false, and NEVER describe a disqualified ad's outcomes "
            "as funded results.\nReturn STRICT JSON: {\"rationale\": \"...\"}\n\n"
            + json.dumps(
                {
                    "question": request["question"],
                    "final_budget_summary": post_budget_summary,
                    "final_allocations": allocations,
                    "disqualified_pairs": sorted(list(disq_set)),
                    "final_funded_candidate_metrics": funded_details,
                    "disqualified_candidate_metrics": disq_details,
                    "draft_rationale": llm_out.get("rationale", ""),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        sync_out = llm.generate_json(
            system_prompt="You are a meticulous marketing analyst verifying post-disqualification rationale consistency. Return strict JSON {\"rationale\": \"...\"}.",
            user_prompt=sync_prompt,
            case_id=case_id,
            call_type="post_disqualification_rationale_sync",
        )
        if isinstance(sync_out.get("rationale"), str) and sync_out["rationale"].strip():
            llm_out["rationale"] = sync_out["rationale"].strip()
        tool_steps.append({"tool": "post_disqualification_rationale_sync", "disqualified": sorted(list(disq_set))})

    creative_recs = _sanitize_creative_recommendations(
        llm_out.get("creative_recommendations_json"),
        valid_known_sources,
    )
    comparisons = _sanitize_comparisons(
        llm_out.get("comparisons_json"),
        det,
        unallocated_usd,
    )

    # Merge any valid extra evidence refs
    evidence_map = {e["source_id"]: e["detail"] for e in det["evidence_refs_json"]}
    for extra in llm_out.get("extra_evidence_refs") or []:
        if isinstance(extra, dict) and extra.get("source_id") and extra.get("detail"):
            sid = str(extra["source_id"])
            if sid in valid_known_sources and sid not in evidence_map:
                evidence_map[sid] = str(extra["detail"])
    for a in ads_info:
        if any(cr.get("ad_variant_id") == a["ad_id"] for cr in creative_recs if isinstance(cr, dict)):
            evidence_map.setdefault(a["ad_id"], f"Creative copy/media for {a['ad_id']} ({a.get('media_path')}).")

    evidence_refs = [{"source_id": k, "detail": v} for k, v in evidence_map.items()]
    rationale = str(llm_out.get("rationale") or "").strip()
    if not rationale:
        rationale = _deterministic_fallback_synthesis(request, det)["rationale"]

    csv_row = {
        "case_id": case_id,
        "allocations_json": json.dumps(allocations, separators=(",", ":"), ensure_ascii=False),
        "unallocated_budget_usd": str(unallocated_usd),
        "decision_metrics_json": json.dumps(det["decision_metrics_json"], separators=(",", ":"), ensure_ascii=False),
        "creative_recommendations_json": json.dumps(creative_recs, separators=(",", ":"), ensure_ascii=False),
        "comparisons_json": json.dumps(comparisons, separators=(",", ":"), ensure_ascii=False),
        "evidence_refs_json": json.dumps(evidence_refs, separators=(",", ":"), ensure_ascii=False),
        "rationale": rationale,
    }

    case_calls = llm.tracker.records_for_case(case_id)
    trace = {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "as_of": as_of,
        "mode": llm.config.provider,
        "model": llm.config.model,
        "tool_steps": tool_steps,
        "llm_calls": case_calls,
        "deterministic_summary": {
            "budget_usd": det["budget_usd"],
            "allocations": allocations,
            "unallocated_budget_usd": unallocated_usd,
            "disqualified_by_reasoning": sorted(list(disq_set)),
        },
        "output": csv_row,
    }
    return csv_row, trace
