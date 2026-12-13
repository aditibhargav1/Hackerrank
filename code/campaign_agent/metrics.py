"""Deterministic metrics, constraint parsing, A/B test, video segment, and budget allocation engine."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .db import CampaignDataStore


def _clean_num(val: float | int | None) -> float | int | None:
    if val is None:
        return None
    if isinstance(val, int):
        return val
    if abs(val - round(val)) < 1e-9:
        return int(round(val))
    return round(val, 2)


def _format_ms(ms: int) -> str:
    total_s = ms / 1000.0
    mins = int(total_s // 60)
    secs = total_s - mins * 60
    if abs(secs - round(secs)) < 1e-6:
        return f"{mins:02d}:{int(round(secs)):02d}"
    return f"{mins:02d}:{secs:04.1f}"


def _check_operator(value: float | None, operator: str, limit: float) -> bool | None:
    if value is None:
        return None
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    if operator == "<":
        return value < limit - 1e-9
    if operator == ">":
        return value > limit + 1e-9
    return None


@dataclass
class RequestConstraints:
    min_confirmed_outcomes: int | None = None
    is_full_budget_exclusive: bool = False
    is_indivisible_block: bool = False
    hold_rollout: bool = False
    audit_min_pct: float | None = None
    per_ad_contribution: dict[str, float] = field(default_factory=dict)
    test_min_per_arm_usd: float | None = None
    test_fixed_cost_usd: float | None = None


def parse_request_constraints(
    request: dict[str, str],
    visible_limits: list[dict[str, Any]],
    as_of: str,
) -> RequestConstraints:
    """Extract explicit numeric constraints and contribution terms from question and active ad limits."""
    q = request["question"]
    c = RequestConstraints()

    m_min = re.search(
        r"(?:Require at least|minimum of)\s+(\d+)\s+confirmed\s+(?:outcomes|results)",
        q,
        re.IGNORECASE,
    )
    if m_min:
        c.min_confirmed_outcomes = int(m_min.group(1))

    if re.search(
        r"(?:full-budget alternatives|at most one|use at most one|book at most one|one complete block|can reserve only one|which of the two.*reservations|choose one of the two)",
        q,
        re.IGNORECASE,
    ):
        c.is_full_budget_exclusive = True

    if re.search(r"(?:Hold the rollout|already assigned the .* spend)", q, re.IGNORECASE):
        c.hold_rollout = True

    m_audit = re.search(r"audited rate must be at least\s+(\d+(?:\.\d+)?)\s*%", q, re.IGNORECASE)
    if m_audit:
        c.audit_min_pct = float(m_audit.group(1))

    # Per-ad contribution terms stated in question text (e.g. "$22 per qualifying unit for ad_09 and $25 for ad_11")
    for m in re.finditer(
        r"\$(\d+(?:\.\d+)?)\s*(?:per\s+[\w\s]+?)?\s*for\s+(ad_\d+)",
        q,
        re.IGNORECASE,
    ):
        c.per_ad_contribution[m.group(2)] = float(m.group(1))

    # Also check active ad_limits.reason for signed contribution or indivisible block notes
    # Latest active limit per (scope_id, ad_id)
    active_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for lim in visible_limits:
        if lim["reported_on"] <= as_of and lim["effective_on"] <= as_of:
            active_by_pair[(lim["scope_id"], lim["ad_id"])] = lim

    for (_, ad_id), lim in active_by_pair.items():
        reason = lim.get("reason", "")
        if re.search(r"No partial placement|indivisible|full block price", reason, re.IGNORECASE):
            c.is_indivisible_block = True
            c.is_full_budget_exclusive = True
        m_c = re.search(r"Contribution is \$(\d+(?:\.\d+)?)", reason, re.IGNORECASE)
        if m_c and ad_id not in c.per_ad_contribution:
            c.per_ad_contribution[ad_id] = float(m_c.group(1))

    # Test arm minimum budget in question (e.g. "$25 of media for each arm", "$24 of media per arm")
    m_arm = re.search(
        r"\$(\d+(?:\.\d+)?)(?:\s*(?:of media|per-arm|per arm))?\s*(?:for each arm|per arm|per-arm)",
        q,
        re.IGNORECASE,
    )
    if m_arm:
        c.test_min_per_arm_usd = float(m_arm.group(1))

    return c


def evaluate_case_deterministically(
    store: CampaignDataStore,
    request: dict[str, str],
) -> dict[str, Any]:
    """Retrieve all evidence up to as_of and deterministically compute metrics and allocations."""
    case_id = request["case_id"]
    campaign_id = request["campaign_id"]
    as_of = request["as_of"]
    budget_usd = float(request["budget_usd"] or 0.0)
    objective = request["objective"]
    success_event = request["success_event"]
    outcome_value_usd = float(request["outcome_value_usd"]) if request.get("outcome_value_usd") else None
    incentive_cost_usd = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") else 0.0
    secondary_metric = request["secondary_metric"]
    secondary_operator = request["secondary_operator"]
    secondary_limit_pct = float(request["secondary_limit_pct"])

    brief = store.get_campaign_brief(campaign_id)
    scopes = store.get_case_scopes(case_id)
    all_scope_ids = [s["scope_id"] for s in scopes]
    eligible_scopes = {s["scope_id"]: s for s in scopes if s["eligible"] == 1}
    ineligible_scopes = {s["scope_id"]: s for s in scopes if s["eligible"] != 1}

    visible_limits = store.get_visible_ad_limits(all_scope_ids, as_of)
    active_limits_map = store.get_active_ad_limits_map(all_scope_ids, as_of)
    constraints = parse_request_constraints(request, visible_limits, as_of)

    all_deliveries = store.get_deliveries_for_scopes(all_scope_ids, as_of)
    all_delivery_ids = [d["delivery_id"] for d in all_deliveries]
    ab_rows = store.get_ab_tests_for_deliveries(all_delivery_ids, as_of)
    video_segments = store.get_video_segments_for_deliveries(all_delivery_ids, as_of)

    # Expand delivery lookup in case ab_tests references deliveries outside all_delivery_ids
    extra_del_ids = {r["delivery_id"] for r in ab_rows} - set(all_delivery_ids)
    deliveries_by_id: dict[str, dict[str, Any]] = {d["delivery_id"]: d for d in all_deliveries}
    for did in extra_del_ids:
        d = store.get_delivery(did, as_of)
        if d:
            deliveries_by_id[did] = d

    # Group deliveries in eligible scopes by (ad_id, scope_id)
    grouped_eligible: dict[tuple[str, str], list[dict[str, Any]]] = {}
    ineligible_deliveries_summary: list[dict[str, Any]] = []

    # Cache reports by delivery_id
    out_reports_by_del: dict[str, dict[str, dict[str, Any]]] = {}
    sec_reports_by_del: dict[str, dict[str, dict[str, Any]]] = {}
    for did in deliveries_by_id:
        out_reports_by_del[did] = store.get_latest_outcome_reports(did, as_of)
        sec_reports_by_del[did] = store.get_latest_secondary_reports(did, as_of)

    for d in all_deliveries:
        sid = d["scope_id"]
        aid = d["ad_id"]
        if sid in eligible_scopes:
            grouped_eligible.setdefault((aid, sid), []).append(d)
        else:
            out_r = out_reports_by_del[d["delivery_id"]].get(success_event)
            sec_r = sec_reports_by_del[d["delivery_id"]].get(secondary_metric)
            isc = ineligible_scopes[sid]
            ineligible_deliveries_summary.append(
                {
                    "delivery_id": d["delivery_id"],
                    "ad_id": aid,
                    "scope_id": sid,
                    "eligible": 0,
                    "country": isc.get("country"),
                    "region": isc.get("region"),
                    "audience": isc.get("audience"),
                    "age_band": isc.get("age_band"),
                    "os": isc.get("os"),
                    "platform": isc.get("platform"),
                    "channel": isc.get("channel"),
                    "spend_usd": d["spend_usd"],
                    "qualifying_outcomes": out_r["count"] if out_r else None,
                    "secondary_numerator": sec_r["numerator"] if sec_r else None,
                    "secondary_denominator": sec_r["denominator"] if sec_r else None,
                    "note": "Ineligible scope (eligible=0); cannot receive budget.",
                }
            )

    decision_metrics: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    evidence_refs_map: dict[str, str] = {}

    evidence_refs_map[case_id] = (
        f"Objective: {objective} ({success_event}); budget ${ _clean_num(budget_usd) }; "
        f"cutoff {as_of}; secondary limit {secondary_metric} {secondary_operator} {_clean_num(secondary_limit_pct)}%."
    )

    for sid, s in eligible_scopes.items():
        cap_txt = f"${_clean_num(s['max_spend_usd'])}" if s["max_spend_usd"] is not None else "no scope cap"
        evidence_refs_map[sid] = f"Eligible placement in {s.get('region') or s.get('country')}; spend cap {cap_txt}."

    # Evaluate each (ad_id, scope_id) in eligible scopes
    for (ad_id, scope_id), dels in sorted(grouped_eligible.items(), key=lambda x: (x[0][1], x[0][0])):
        scope_row = eligible_scopes[scope_id]
        total_spend = round(sum(float(d["spend_usd"]) for d in dels), 2)

        # Primary outcome aggregation
        out_counts: list[int] = []
        out_statuses: list[str] = []
        out_settles: list[str] = []
        for d in dels:
            rep = out_reports_by_del[d["delivery_id"]].get(success_event)
            if rep is None:
                out_statuses.append("unavailable")
            elif rep["count"] is None:
                out_statuses.append("pending")
                if rep.get("settles_on"):
                    out_settles.append(rep["settles_on"])
            else:
                out_statuses.append("confirmed")
                out_counts.append(int(rep["count"]))
                evidence_refs_map[rep["report_id"]] = (
                    f"{scope_row.get('region') or scope_row.get('country')} {ad_id} logged "
                    f"{rep['count']} {success_event} (reported {rep['reported_on']})."
                )
            evidence_refs_map[d["delivery_id"]] = (
                f"{ad_id} ran in {scope_row.get('region') or scope_row.get('country')} on {d['delivery_date']} "
                f"and spent ${_clean_num(d['spend_usd'])} ({d['impressions']} impr, {d['clicks']} clicks)."
            )

        if all(st == "confirmed" for st in out_statuses) and out_statuses:
            total_outcomes: int | None = sum(out_counts)
            primary_status = "confirmed"
        elif "pending" in out_statuses:
            total_outcomes = None
            primary_status = "pending"
        else:
            total_outcomes = None
            primary_status = "unavailable"

        # Determine unit contribution for net_value if applicable
        unit_contrib = constraints.per_ad_contribution.get(ad_id, outcome_value_usd)

        # Primary value calculation
        primary_val: float | int | None = None
        primary_unit = "USD"
        if objective == "cost_per_outcome":
            primary_unit = "USD"
            if primary_status == "confirmed" and total_outcomes and total_outcomes > 0:
                primary_val = round(total_spend / total_outcomes, 2)
            elif primary_status == "confirmed" and total_outcomes == 0:
                primary_status = "unavailable"
        elif objective == "max_confirmed_outcomes":
            primary_unit = "count"
            if primary_status == "confirmed":
                primary_val = total_outcomes
        elif objective == "net_value":
            primary_unit = "USD"
            if primary_status == "confirmed" and total_outcomes is not None:
                if unit_contrib is not None:
                    primary_val = round(total_outcomes * (unit_contrib - incentive_cost_usd) - total_spend, 2)
                else:
                    primary_val = total_outcomes

        # Secondary metric aggregation
        sec_nums: list[int] = []
        sec_dens: list[int] = []
        sec_statuses: list[str] = []
        sec_settles: list[str] = []
        audit_failures: list[str] = []

        for d in dels:
            all_secs = sec_reports_by_del[d["delivery_id"]]
            srep = all_secs.get(secondary_metric)
            if srep is None:
                sec_statuses.append("unavailable")
            elif srep["numerator"] is None:
                sec_statuses.append("pending")
                if srep.get("settles_on"):
                    sec_settles.append(srep["settles_on"])
                evidence_refs_map[srep["report_id"]] = (
                    f"{secondary_metric} for {ad_id} ({d['delivery_id']}) pending; settles {srep.get('settles_on')}."
                )
            else:
                sec_statuses.append("confirmed")
                sec_nums.append(int(srep["numerator"]))
                sec_dens.append(int(srep["denominator"]))
                evidence_refs_map[srep["report_id"]] = (
                    f"{secondary_metric} for {ad_id} was {srep['numerator']} of {srep['denominator']} "
                    f"over {srep['window_days']} days."
                )

            # Record any additional audit/secondary metric for citation completeness
            for m_name, m_rep in all_secs.items():
                if m_name != secondary_metric and m_rep["numerator"] is not None and m_rep["denominator"]:
                    pct = round(m_rep["numerator"] / m_rep["denominator"] * 100.0, 2)
                    evidence_refs_map[m_rep["report_id"]] = (
                        f"Additional metric {m_name} for {ad_id}: {m_rep['numerator']}/{m_rep['denominator']} ({pct}%)."
                    )

        if all(st == "confirmed" for st in sec_statuses) and sec_statuses and sum(sec_dens) > 0:
            sec_num = sum(sec_nums)
            sec_den = sum(sec_dens)
            sec_val: float | None = round(sec_num / sec_den * 100.0, 2)
            sec_status = "confirmed"
            meets_limit = _check_operator(sec_val, secondary_operator, secondary_limit_pct)
        elif "pending" in sec_statuses:
            sec_num = None
            sec_den = sum(sec_dens) if sec_dens else None
            sec_val = None
            sec_status = "pending"
            meets_limit = None
        else:
            sec_num = None
            sec_den = None
            sec_val = None
            sec_status = "unavailable"
            meets_limit = None

        dm_entry: dict[str, Any] = {
            "ad_variant_id": ad_id,
            "scope": {"scope_id": scope_id},
            "spend_usd": total_spend,
            "qualifying_outcomes": total_outcomes,
            "primary": {
                "name": objective,
                "value": primary_val,
                "unit": primary_unit,
                "status": primary_status,
            },
            "secondary": {
                "name": secondary_metric,
                "value": sec_val,
                "unit": "percent",
                "status": sec_status,
                "operator": secondary_operator,
                "limit": secondary_limit_pct,
                "meets_limit": meets_limit,
            },
        }
        decision_metrics.append(dm_entry)

        # Active ad_limit for this (scope_id, ad_id)
        lim_row = active_limits_map.get((scope_id, ad_id))
        ad_cap = float(lim_row["max_spend_usd"]) if lim_row and lim_row["max_spend_usd"] is not None else None
        if lim_row:
            evidence_refs_map[lim_row["limit_id"]] = (
                f"Active ad limit on ({scope_id}, {ad_id}): max ${_clean_num(ad_cap)} "
                f"(effective {lim_row['effective_on']}). {lim_row['reason']}"
            )

        scope_cap = float(scope_row["max_spend_usd"]) if scope_row["max_spend_usd"] is not None else None
        effective_cap_candidates = [v for v in (budget_usd, scope_cap, ad_cap) if v is not None]
        effective_cap = min(effective_cap_candidates) if effective_cap_candidates else 0.0

        # Calculate efficiency score and projected value for full-budget / indivisible quotes
        projected_outcomes = None
        projected_net_value = None
        efficiency_per_dollar = None
        if primary_status == "confirmed" and total_outcomes is not None and total_spend > 0:
            if objective == "net_value" and unit_contrib is not None:
                net_v = total_outcomes * (unit_contrib - incentive_cost_usd) - total_spend
                efficiency_per_dollar = net_v / total_spend
                if constraints.is_full_budget_exclusive:
                    quote_price = ad_cap if ad_cap is not None else (scope_cap if scope_cap is not None else budget_usd)
                    if quote_price <= budget_usd + 1e-9:
                        projected_outcomes = math.floor(quote_price * (total_outcomes / total_spend))
                        projected_net_value = round(
                            projected_outcomes * (unit_contrib - incentive_cost_usd) - quote_price, 2
                        )
            elif objective == "max_confirmed_outcomes":
                efficiency_per_dollar = total_outcomes / total_spend
                if constraints.is_full_budget_exclusive:
                    quote_price = ad_cap if ad_cap is not None else (scope_cap if scope_cap is not None else budget_usd)
                    if quote_price <= budget_usd + 1e-9:
                        projected_outcomes = math.floor(quote_price * (total_outcomes / total_spend))

        # Check eligibility to receive funding
        disqualify_reasons: list[str] = []
        if meets_limit is not True:
            disqualify_reasons.append(f"secondary={sec_status} (meets_limit={meets_limit})")
        if primary_status != "confirmed" or primary_val is None:
            disqualify_reasons.append(f"primary={primary_status}")
        if effective_cap <= 0:
            disqualify_reasons.append("cap<=0")
        if constraints.min_confirmed_outcomes is not None:
            if total_outcomes is None or total_outcomes < constraints.min_confirmed_outcomes:
                disqualify_reasons.append(
                    f"outcomes={total_outcomes} < min_required={constraints.min_confirmed_outcomes}"
                )
        if audit_failures:
            disqualify_reasons.extend(audit_failures)
        if constraints.is_full_budget_exclusive and objective == "net_value":
            if projected_net_value is None or projected_net_value <= 0:
                disqualify_reasons.append(f"projected_net_value={projected_net_value} <= 0")
        if constraints.is_indivisible_block and ad_cap is not None and ad_cap > budget_usd + 1e-9:
            disqualify_reasons.append(f"indivisible block ${ad_cap} > budget ${budget_usd}")

        candidate_rows.append(
            {
                "ad_id": ad_id,
                "scope_id": scope_id,
                "region": scope_row.get("region") or scope_row.get("country"),
                "delivery_ids": [d["delivery_id"] for d in dels],
                "spend_usd": total_spend,
                "qualifying_outcomes": total_outcomes,
                "primary_val": primary_val,
                "secondary_val": sec_val,
                "secondary_num": sec_num,
                "secondary_den": sec_den,
                "meets_limit": meets_limit,
                "scope_cap": scope_cap,
                "ad_cap": ad_cap,
                "effective_cap": effective_cap,
                "projected_outcomes": projected_outcomes,
                "projected_net_value": projected_net_value,
                "efficiency_per_dollar": efficiency_per_dollar,
                "disqualify_reasons": disqualify_reasons,
                "eligible_for_funding": len(disqualify_reasons) == 0 and not constraints.hold_rollout and budget_usd > 0,
            }
        )

    # Sort fundable candidates by objective
    fundable = [c for c in candidate_rows if c["eligible_for_funding"]]

    def _sort_key(c: dict[str, Any]) -> tuple[Any, ...]:
        sec_tie = (c["secondary_val"] or 0.0) if secondary_operator == "<=" else -(c["secondary_val"] or 0.0)
        if objective == "cost_per_outcome":
            return (float(c["primary_val"]), -(c["qualifying_outcomes"] or 0), sec_tie, c["scope_id"], c["ad_id"])
        if objective == "max_confirmed_outcomes":
            if constraints.is_full_budget_exclusive and c["projected_outcomes"] is not None:
                return (-c["projected_outcomes"], -(c["efficiency_per_dollar"] or 0.0), sec_tie, c["scope_id"], c["ad_id"])
            return (-(c["efficiency_per_dollar"] or 0.0), -(c["qualifying_outcomes"] or 0), sec_tie, c["scope_id"], c["ad_id"])
        # net_value
        if constraints.is_full_budget_exclusive and c["projected_net_value"] is not None:
            return (-c["projected_net_value"], -(c["efficiency_per_dollar"] or 0.0), sec_tie, c["scope_id"], c["ad_id"])
        return (-(c["efficiency_per_dollar"] or 0.0), -float(c["primary_val"] or 0.0), sec_tie, c["scope_id"], c["ad_id"])

    fundable.sort(key=_sort_key)

    allocations: list[dict[str, Any]] = []
    remaining_budget = budget_usd
    remaining_scope_cap: dict[str, float] = {
        sid: float(s["max_spend_usd"]) if s["max_spend_usd"] is not None else float("inf")
        for sid, s in eligible_scopes.items()
    }

    if constraints.is_full_budget_exclusive and fundable:
        best = fundable[0]
        amt = min(remaining_budget, remaining_scope_cap[best["scope_id"]], best["effective_cap"])
        if amt > 1e-9:
            allocations.append(
                {
                    "ad_variant_id": best["ad_id"],
                    "scope": {"scope_id": best["scope_id"]},
                    "allocation_usd": _clean_num(round(amt, 2)),
                }
            )
            remaining_budget = round(remaining_budget - amt, 2)
    else:
        for c in fundable:
            if remaining_budget <= 1e-9:
                break
            sid = c["scope_id"]
            avail_scope = remaining_scope_cap[sid]
            if avail_scope <= 1e-9:
                continue
            amt = min(remaining_budget, avail_scope, c["effective_cap"])
            if amt > 1e-9:
                alloc_val = round(amt, 2)
                allocations.append(
                    {
                        "ad_variant_id": c["ad_id"],
                        "scope": {"scope_id": sid},
                        "allocation_usd": _clean_num(alloc_val),
                    }
                )
                remaining_budget = round(remaining_budget - alloc_val, 2)
                remaining_scope_cap[sid] = remaining_scope_cap[sid] - alloc_val

    unallocated_budget_usd = _clean_num(round(max(0.0, remaining_budget), 2))

    # Reconstruct visible A/B tests
    ab_summary: list[dict[str, Any]] = []
    ab_by_comp: dict[str, list[dict[str, Any]]] = {}
    for row in ab_rows:
        ab_by_comp.setdefault(row["comparison_id"], []).append(row)

    for comp_id, rows in sorted(ab_by_comp.items()):
        arms_info: dict[str, dict[str, Any]] = {}
        for r in rows:
            arm_id = r["arm_id"]
            did = r["delivery_id"]
            d = deliveries_by_id.get(did)
            if not d:
                continue
            arm = arms_info.setdefault(
                arm_id,
                {
                    "arm_id": arm_id,
                    "ad_ids": set(),
                    "delivery_ids": [],
                    "spend_usd": 0.0,
                    "outcomes": 0,
                    "outcomes_confirmed": True,
                    "sec_num": 0,
                    "sec_den": 0,
                    "sec_confirmed": True,
                    "changed_element": r["changed_element"],
                    "held_fixed": r["held_fixed"],
                    "assignment_method": r["assignment_method"],
                },
            )
            arm["ad_ids"].add(d["ad_id"])
            arm["delivery_ids"].append(did)
            arm["spend_usd"] = round(arm["spend_usd"] + float(d["spend_usd"]), 2)
            rep = out_reports_by_del.get(did, {}).get(success_event)
            if rep and rep["count"] is not None:
                arm["outcomes"] += int(rep["count"])
                evidence_refs_map[rep["report_id"]] = (
                    f"AB arm {arm_id} ({did}) outcome {rep['count']} {success_event}."
                )
            else:
                arm["outcomes_confirmed"] = False
            srep = sec_reports_by_del.get(did, {}).get(secondary_metric)
            if srep and srep["numerator"] is not None and srep["denominator"]:
                arm["sec_num"] += int(srep["numerator"])
                arm["sec_den"] += int(srep["denominator"])
                evidence_refs_map[srep["report_id"]] = (
                    f"AB arm {arm_id} ({did}) {secondary_metric}: {srep['numerator']}/{srep['denominator']}."
                )
            else:
                arm["sec_confirmed"] = False

        formatted_arms = []
        for arm_id, arm in sorted(arms_info.items()):
            cpo = round(arm["spend_usd"] / arm["outcomes"], 2) if arm["outcomes_confirmed"] and arm["outcomes"] > 0 else None
            srate = round(arm["sec_num"] / arm["sec_den"] * 100.0, 2) if arm["sec_confirmed"] and arm["sec_den"] > 0 else None
            formatted_arms.append(
                {
                    "arm_id": arm_id,
                    "ad_ids": sorted(arm["ad_ids"]),
                    "delivery_ids": arm["delivery_ids"],
                    "spend_usd": arm["spend_usd"],
                    "qualifying_outcomes": arm["outcomes"] if arm["outcomes_confirmed"] else None,
                    "cost_per_outcome": cpo,
                    "secondary_rate_pct": srate,
                    "secondary_counts": f"{arm['sec_num']}/{arm['sec_den']}" if arm["sec_confirmed"] else "pending",
                    "meets_limit": _check_operator(srate, secondary_operator, secondary_limit_pct),
                    "changed_element": arm["changed_element"],
                    "held_fixed": arm["held_fixed"],
                }
            )
        raw_changed = formatted_arms[0]["changed_element"] if formatted_arms else ""
        m_var = re.search(r"Arm B contains the change\.\s*(.+)$", raw_changed, re.IGNORECASE)
        varied_summary = m_var.group(1).strip() if m_var else raw_changed
        ab_summary.append(
            {
                "comparison_id": comp_id,
                "comparison_varied_summary": varied_summary,
                "arms": formatted_arms,
            }
        )
        evidence_refs_map[comp_id] = f"Completed A/B comparison {comp_id} across {len(formatted_arms)} arms."

    # Reconstruct video segment metrics
    vid_summary: list[dict[str, Any]] = []
    for v in video_segments:
        d = deliveries_by_id.get(v["delivery_id"])
        ad_id = d["ad_id"] if d else None
        starts = int(v["playbacks_at_start"])
        clicks = int(v["cta_clicks"]) if v["cta_clicks"] is not None else 0
        rate = round(clicks / starts * 100.0, 2) if starts > 0 else 0.0
        ts_label = f"{_format_ms(v['segment_start_ms'])}–{_format_ms(v['segment_end_ms'])}"
        vid_summary.append(
            {
                "segment_report_id": v["segment_report_id"],
                "delivery_id": v["delivery_id"],
                "ad_id": ad_id,
                "timestamp_range": ts_label,
                "segment_start_ms": v["segment_start_ms"],
                "segment_end_ms": v["segment_end_ms"],
                "playbacks_at_start": starts,
                "playbacks_at_end": v["playbacks_at_end"],
                "cta_clicks": clicks,
                "cta_clicks_per_100_playbacks": rate,
            }
        )
        evidence_refs_map[v["segment_report_id"]] = (
            f"Segment {ts_label} for {ad_id} ({v['delivery_id']}): {clicks} CTA clicks / {starts} starts ({rate}%)."
        )

    evidence_refs = [{"source_id": sid, "detail": detail} for sid, detail in evidence_refs_map.items()]

    eligible_scopes_enriched = []
    for s in eligible_scopes.values():
        se = dict(s)
        if s["max_spend_usd"] is not None and float(s["max_spend_usd"]) == 0.0:
            se["buy_status"] = "ENDED / CLOSED (max_spend_usd=0; cannot be booked)"
        else:
            se["buy_status"] = "OPEN"
        eligible_scopes_enriched.append(se)

    q_text = request["question"]
    request_specifies_test_prices = bool(
        constraints.test_min_per_arm_usd is not None
        or re.search(
            r"(?:\$\d+.*?\b(?:per arm|per-arm|for each arm|test slot|experiment|fee|setup)\b|\b(?:test prices?|test cost|arm cost)\b)",
            q_text,
            re.IGNORECASE,
        )
    )
    request_specifies_test_result_deadline = bool(
        re.search(
            r"(?:\b(?:review date|result by|results? (?:must |need to )?settle|by \d{4}-\d{2}-\d{2}|use the result by)\b)",
            q_text,
            re.IGNORECASE,
        )
    )

    request_asks_for_proposed_test = bool(
        re.search(
            r"(?:\b(?:propose|draft|sketch|design|recommend|specify)\b.{0,50}\b(?:A/B|test|experiment|comparison|follow-up)\b|\b(?:opening-shot test|follow-up test)\b)",
            q_text,
            re.IGNORECASE,
        )
    )

    # Deterministic per-scope summaries: clearly distinguish highest-volume overall (incl. failing) from funded winner(s)
    funded_pairs = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
    scope_summaries: dict[str, dict[str, Any]] = {}
    for sid, s in eligible_scopes.items():
        sc_cands = [c for c in candidate_rows if c["scope_id"] == sid]
        with_outcomes = [c for c in sc_cands if c["qualifying_outcomes"] is not None]
        highest_overall = max(with_outcomes, key=lambda c: c["qualifying_outcomes"]) if with_outcomes else None
        winners = [c for c in sc_cands if (c["ad_id"], c["scope_id"]) in funded_pairs]
        max_winner_out = max((w["qualifying_outcomes"] or 0 for w in winners), default=0)
        failed_higher = [
            {
                "ad_id": c["ad_id"],
                "qualifying_outcomes": c["qualifying_outcomes"],
                "secondary_num": c["secondary_num"],
                "secondary_den": c["secondary_den"],
                "secondary_val": c["secondary_val"],
                "meets_limit": c["meets_limit"],
            }
            for c in with_outcomes
            if c["meets_limit"] is False and (not winners or c["qualifying_outcomes"] > max_winner_out)
        ]

        hv_summary = None
        if highest_overall is not None:
            den = highest_overall["secondary_den"]
            tolerable = None
            if den is not None and secondary_operator == "<=":
                tolerable = math.floor(secondary_limit_pct / 100.0 * den + 1e-9)
            elif den is not None and secondary_operator == ">=":
                tolerable = math.ceil(secondary_limit_pct / 100.0 * den - 1e-9)
            hv_summary = {
                "ad_id": highest_overall["ad_id"],
                "qualifying_outcomes": highest_overall["qualifying_outcomes"],
                "secondary_num": highest_overall["secondary_num"],
                "secondary_den": den,
                "secondary_val": highest_overall["secondary_val"],
                "meets_limit": highest_overall["meets_limit"],
                "limit_threshold_count_in_cohort": tolerable,
            }

        scope_summaries[sid] = {
            "region": s.get("region") or s.get("country"),
            "audience": s.get("audience"),
            "age_band": s.get("age_band"),
            "max_spend_usd": s.get("max_spend_usd"),
            "buy_status": "ENDED / CLOSED (max_spend_usd=0)" if s["max_spend_usd"] == 0 else "OPEN",
            "highest_volume_overall": hv_summary,
            "winning_funded_ads": [
                {
                    "ad_id": w["ad_id"],
                    "qualifying_outcomes": w["qualifying_outcomes"],
                    "secondary_num": w["secondary_num"],
                    "secondary_den": w["secondary_den"],
                    "secondary_val": w["secondary_val"],
                    "meets_limit": w["meets_limit"],
                }
                for w in winners
            ],
            "failed_higher_volume_candidates": failed_higher,
        }

    return {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "as_of": as_of,
        "decision_deadline": request.get("decision_deadline", ""),
        "budget_usd": _clean_num(budget_usd),
        "objective": objective,
        "success_event": success_event,
        "secondary_metric": secondary_metric,
        "secondary_operator": secondary_operator,
        "secondary_limit_pct": _clean_num(secondary_limit_pct),
        "brief": brief,
        "constraints": {
            "min_confirmed_outcomes": constraints.min_confirmed_outcomes,
            "is_full_budget_exclusive": constraints.is_full_budget_exclusive,
            "is_indivisible_block": constraints.is_indivisible_block,
            "hold_rollout": constraints.hold_rollout,
            "audit_min_pct": constraints.audit_min_pct,
            "per_ad_contribution": constraints.per_ad_contribution,
            "test_min_per_arm_usd": constraints.test_min_per_arm_usd,
            "request_specifies_test_prices": request_specifies_test_prices,
            "request_specifies_test_result_deadline": request_specifies_test_result_deadline,
            "request_asks_for_proposed_test": request_asks_for_proposed_test,
        },
        "eligible_scopes": eligible_scopes_enriched,
        "ineligible_scopes": list(ineligible_scopes.values()),
        "ineligible_deliveries_summary": ineligible_deliveries_summary,
        "scope_summaries": scope_summaries,
        "candidate_rows": candidate_rows,
        "allocations_json": allocations,
        "unallocated_budget_usd": unallocated_budget_usd,
        "decision_metrics_json": decision_metrics,
        "ab_tests": ab_summary,
        "video_segments": vid_summary,
        "visible_ad_limits": visible_limits,
        "evidence_refs_json": evidence_refs,
    }
