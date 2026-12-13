# Campaign Allocation Agent & Evaluator (`code/`)

Solution for the **HackerRank Orchestrate — December 2026 ("Are the Campaigns Working?")** challenge.

## Architecture

1. **Deterministic Data & Metric Layer (`campaign_agent/db.py`, `campaign_agent/metrics.py`)**
   - Queries all 7 SQLite databases (`case_scopes.sqlite`, `ads.sqlite`, `ad_limits.sqlite`, `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ab_tests.sqlite`, `video_segment_metrics.sqlite`) and reads `dataset/campaign_briefs/*.md`.
   - Enforces the `as_of` cutoff on every `delivery_date`, `reported_on`, and `effective_on` field.
   - Takes the latest visible report per `(delivery_id, event/metric)` and latest active `ad_limits` entry.
   - Computes `cost_per_outcome`, `max_confirmed_outcomes`, `net_value`, secondary limit checks (`<=` and `>=`), A/B test arm totals, and video segment CTA rates deterministically in Python.
   - Allocates budget greedily across eligible placements up to `budget_usd`, `scope.max_spend_usd`, and `ad_limits.max_spend_usd`.

2. **Multimodal Media Inspector (`campaign_agent/media_inspector.py`)**
   - Inspects `.jpg` images (Pillow) and `.mp4` videos (OpenCV frame sampling at key timestamps / `video_segment_metrics` windows).
   - Uses the configured multimodal LLM (`gemini` or `openai`) when visual inspection is relevant and caches media descriptions at `evaluation/cache/media_cache.json` to minimize token usage.

3. **LLM Reasoning & Post-Verification (`campaign_agent/llm_client.py`, `campaign_agent/agent.py`)**
   - Supports `gemini` (`GEMINI_API_KEY` / `GOOGLE_API_KEY`) and `openai` (`OPENAI_API_KEY`) via environment variables or `.env`, plus an `offline` deterministic mode for local verification without API credentials.
   - Synthesizes `creative_recommendations_json`, `comparisons_json` (both `analyzed` and `proposed`), and `rationale`, then validates all JSON structures, source citations, eligibility, and budget totals.
   - Tracks all model calls, input/output tokens, and estimated USD costs (`evaluation/usage_report.md`) and saves per-case traces (`evaluation/traces/<case_id>.json`).

4. **Full-Run Evaluator (`evaluation/main.py`)**
   - Independently verifies every generated row and agent trace across **Evidence** (cutoff adherence, citations), **Reasoning** (exact metric match, JSON schema, test budget feasibility), and **Decision** (eligibility, spend caps, secondary limits, budget reconciliation).
   - Outputs one verdict per scored `case_id` to `evaluation/evaluation.md`.

## Setup

From the repository root:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r code/requirements.txt
```

Configure API credentials using environment variables or a `.env` file (see `code/.env.example`):

```bash
# Example (do not commit .env)
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

## Reproduce `output.csv` and Evaluator Reports

Run the unit tests:

```bash
pytest code/tests
```

Run the agent on the 500 scored requests to generate `output.csv` at the repository root, scored traces, and `evaluation/usage_report.md`:

```bash
python code/main.py
```

Run the evaluator to generate `evaluation/evaluation.md`:

```bash
python code/evaluation/main.py
```

## Notes on Comparisons & Nondeterminism

- **Comparisons (`ab_tests.sqlite`)**: Completed A/B tests visible by `as_of` are aggregated per arm in deterministic Python (summing spend, outcomes, and secondary numerators/denominators across multi-delivery arms). Proposed A/B tests specify what varies, what is held fixed, the switching decision rule, and budget/deadline feasibility when stated.
- **Reproducibility & Nondeterminism**: All database filtering, metric calculations, secondary limit checks, and budget allocations are 100% deterministic. When running with a live LLM (`temperature=0.1`), natural-language `rationale`, `creative_recommendations_json`, and `comparisons_json` phrasing may vary slightly across runs, and total token/cost figures reflect actual API usage in that run.
