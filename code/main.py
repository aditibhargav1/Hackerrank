"""CLI entry point for running the campaign allocation agent."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.agent import run_single_case
from campaign_agent.config import DEFAULT_OUTPUT_CSV, TRACES_DIR, get_llm_config
from campaign_agent.db import CampaignDataStore
from campaign_agent.llm_client import LLMClient, UsageTracker
from campaign_agent.media_inspector import MediaInspector
from campaign_agent.trace_logger import save_case_trace, write_usage_report

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the HackerRank Orchestrate December 2026 campaign agent.")
    parser.add_argument("--sample", action="store_true", help="Run on the 37 sample requests instead of the 500 scored requests.")
    parser.add_argument("--limit", type=int, default=None, help="Optionally process only the first N requests.")
    parser.add_argument("--provider", type=str, default=None, help="Override LLM provider: gemini, openai, or offline.")
    parser.add_argument("--model", type=str, default=None, help="Override model name.")
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent worker threads for API calls.")
    parser.add_argument("--min-interval", type=float, default=4.2, help="Minimum seconds between live API calls (Free Tier pacing).")
    parser.add_argument("--resume", action="store_true", help="Reuse completed traces in --traces-dir matching the active provider.")
    parser.add_argument("--refresh-cases", type=str, default="", help="Comma-separated case_ids to re-run even when --resume is set.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV, help="Output CSV path.")
    parser.add_argument("--traces-dir", type=Path, default=TRACES_DIR, help="Directory for scored agent traces.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    llm_cfg = get_llm_config(provider_override=args.provider, model_override=args.model)
    tracker = UsageTracker()
    llm = LLMClient(llm_cfg, tracker=tracker, min_interval_s=args.min_interval)
    media_inspector = MediaInspector()

    main_store = CampaignDataStore()
    try:
        requests = main_store.load_requests(sample=args.sample)
    finally:
        main_store.close()

    if args.limit is not None:
        requests = requests[: args.limit]

    if not args.resume and args.traces_dir.exists():
        shutil.rmtree(args.traces_dir)
    args.traces_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    results_by_id: dict[str, dict[str, str]] = {}
    pending_requests: list[dict[str, str]] = []

    refresh_set = {c.strip() for c in args.refresh_cases.split(",") if c.strip()}

    if args.resume:
        for req in requests:
            cid = req["case_id"]
            if cid in refresh_set:
                pending_requests.append(req)
                continue
            tfile = args.traces_dir / f"{cid}.json"
            if tfile.exists():
                try:
                    t = json.loads(tfile.read_text(encoding="utf-8"))
                    if t.get("mode") == llm_cfg.provider and isinstance(t.get("output"), dict):
                        results_by_id[cid] = t["output"]
                        tracker.ingest_trace_calls(t)
                        continue
                except json.JSONDecodeError:
                    pass
            pending_requests.append(req)
    else:
        pending_requests = list(requests)

    if args.resume and results_by_id:
        print(f"Resuming: {len(results_by_id)} cached cases reused, {len(pending_requests)} remaining.")

    thread_local = threading.local()
    stores_lock = threading.Lock()
    all_stores: list[CampaignDataStore] = []
    progress_lock = threading.Lock()
    done_count = len(results_by_id)

    def _get_thread_store() -> CampaignDataStore:
        s = getattr(thread_local, "store", None)
        if s is None:
            s = CampaignDataStore()
            thread_local.store = s
            with stores_lock:
                all_stores.append(s)
        return s

    def _process_one(req: dict[str, str]) -> tuple[str, dict[str, str]]:
        store = _get_thread_store()
        row, trace = run_single_case(store, req, llm, media_inspector)
        save_case_trace(req["case_id"], trace, traces_dir=args.traces_dir)
        return req["case_id"], row

    try:
        workers = max(1, int(args.workers))
        if workers == 1 or len(pending_requests) <= 1:
            for req in pending_requests:
                cid, row = _process_one(req)
                results_by_id[cid] = row
                done_count += 1
                if done_count % 25 == 0 or done_count == len(requests):
                    print(f"[{done_count}/{len(requests)}] processed {cid} (mode={llm_cfg.provider})")
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_process_one, req): req["case_id"] for req in pending_requests}
                for fut in as_completed(futures):
                    cid, row = fut.result()
                    with progress_lock:
                        results_by_id[cid] = row
                        done_count += 1
                        if done_count % 25 == 0 or done_count == len(requests):
                            print(f"[{done_count}/{len(requests)}] processed {cid} (mode={llm_cfg.provider})")

        ordered_rows = [results_by_id[req["case_id"]] for req in requests]
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(ordered_rows)

        wall_s = time.perf_counter() - t_start
        usage_path = write_usage_report(
            tracker,
            num_requests=len(requests),
            run_mode=llm_cfg.provider,
            wall_clock_s=wall_s,
        )
        print(f"Wrote {len(ordered_rows)} rows to {args.output} in {round(wall_s, 1)}s")
        print(f"Wrote usage report to {usage_path}")
        return 0
    finally:
        for s in all_stores:
            s.close()


if __name__ == "__main__":
    raise SystemExit(main())
