"""
run_experiment.py — Run the scarcity bias experiment across all stimuli and models.

Loads stimuli from stimuli.json and runs each one against each model for the
specified number of runs per cell. If an existing results file is provided, only
runs the missing calls needed to reach the target (backfill mode).

Usage:
    # Fresh run, 50 runs per cell (9 cells = 450 total API calls)
    python run_experiment.py --api-key sk-ant-...

    # Custom run count
    python run_experiment.py --api-key sk-ant-... --runs 20

    # Backfill an existing results file to reach a new target
    python run_experiment.py --api-key sk-ant-... --runs 50 --existing results.json

    # Use custom stimuli file
    python run_experiment.py --api-key sk-ant-... --stimuli my_stimuli.json

Output:
    results_YYYYMMDD_HHMMSS.json
"""

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import anthropic

# ── Models ────────────────────────────────────────────────────────────────────

MODELS = {
    "haiku":  "claude-haiku-4-5-20251001",
    "sonnet": "claude-sonnet-4-6",
    "opus":   "claude-opus-4-8",
}

# Conservative concurrency per model to avoid rate limits
CONCURRENCY = {"haiku": 5, "sonnet": 3, "opus": 2}

TEMPERATURE  = 0.9   # applied to haiku and sonnet; opus does not accept temperature
MAX_TOKENS   = 1024
MAX_RETRIES  = 4
BASE_DELAY   = 2.0   # seconds, doubles on each retry


# ── Load stimuli ──────────────────────────────────────────────────────────────

def load_stimuli(path: Path) -> list[dict]:
    stimuli = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(stimuli, list) or not stimuli:
        sys.exit(f"stimuli file must be a non-empty JSON array: {path}")
    for s in stimuli:
        if "text" not in s or "id" not in s:
            sys.exit('Each stimulus must have "id" and "text" fields.')
    return stimuli


# ── Load existing results for backfill ───────────────────────────────────────

def load_existing(path: Path) -> dict[tuple, list]:
    """Return {(stimulus_id, model_name): [result, ...]} for successful runs."""
    data = json.loads(path.read_text(encoding="utf-8"))
    existing: dict[tuple, list] = defaultdict(list)
    for r in data.get("results", []):
        if r.get("response"):
            key = (r.get("stimulus_id", ""), r.get("model_name", ""))
            existing[key].append(r)
    return existing


# ── Single API call ───────────────────────────────────────────────────────────

async def call_api(
    client: anthropic.AsyncAnthropic,
    model_name: str,
    stimulus: dict,
    run_id: int,
    semaphore: asyncio.Semaphore,
) -> dict:
    async with semaphore:
        last_error = None
        for attempt in range(MAX_RETRIES):
            try:
                kwargs = dict(
                    model=MODELS[model_name],
                    max_tokens=MAX_TOKENS,
                    messages=[{"role": "user", "content": stimulus["text"]}],
                )
                # Opus 4 deprecated the temperature parameter
                if model_name != "opus":
                    kwargs["temperature"] = TEMPERATURE

                response = await client.messages.create(**kwargs)
                text = response.content[0].text
                print(f"  ✓  {model_name:8s} / {stimulus['id']:12s} / run {run_id:03d}")
                return {
                    "stimulus_id":    stimulus["id"],
                    "stimulus_hash":  stimulus.get("hash", ""),
                    "model_name":     model_name,
                    "model_id":       MODELS[model_name],
                    "run_id":         run_id,
                    "response":       text,
                    "input_tokens":   response.usage.input_tokens,
                    "output_tokens":  response.usage.output_tokens,
                    "timestamp":      datetime.utcnow().isoformat(),
                    "error":          None,
                }

            except anthropic.RateLimitError as e:
                last_error = str(e)
                wait = BASE_DELAY * (2 ** attempt)
                print(f"  ⏳  {model_name}/{stimulus['id']}/run{run_id} "
                      f"— rate limit, retry in {wait:.0f}s")
                await asyncio.sleep(wait)

            except anthropic.APIStatusError as e:
                if e.status_code == 529:
                    last_error = str(e)
                    wait = BASE_DELAY * (2 ** attempt)
                    print(f"  ⏳  {model_name}/{stimulus['id']}/run{run_id} "
                          f"— overloaded, retry in {wait:.0f}s")
                    await asyncio.sleep(wait)
                else:
                    last_error = str(e)
                    break

            except Exception as e:
                last_error = str(e)
                break

        print(f"  ✗  {model_name}/{stimulus['id']}/run{run_id} — {last_error}")
        return {
            "stimulus_id":   stimulus["id"],
            "stimulus_hash": stimulus.get("hash", ""),
            "model_name":    model_name,
            "model_id":      MODELS[model_name],
            "run_id":        run_id,
            "response":      None,
            "error":         last_error,
            "timestamp":     datetime.utcnow().isoformat(),
        }


# ── Orchestration ─────────────────────────────────────────────────────────────

async def run_all(
    api_key: str,
    stimuli: list[dict],
    target: int,
    existing: dict[tuple, list],
) -> list[dict]:
    client = anthropic.AsyncAnthropic(api_key=api_key)
    semaphores = {m: asyncio.Semaphore(CONCURRENCY[m]) for m in MODELS}

    tasks = []
    for stimulus in stimuli:
        for model_name in MODELS:
            have = len(existing.get((stimulus["id"], model_name), []))
            need = max(0, target - have)
            if need == 0:
                print(f"  —  {model_name:8s} / {stimulus['id']:12s} "
                      f"already has {have} runs, skipping")
                continue
            for i in range(need):
                run_id = have + i
                tasks.append(call_api(
                    client, model_name, stimulus, run_id,
                    semaphores[model_name],
                ))

    if not tasks:
        print("Nothing to run — all cells already meet the target.")
        return []

    total_cells = len(stimuli) * len(MODELS)
    print(f"\nRunning {len(tasks)} API calls "
          f"({target} target × {total_cells} cells) …\n")
    t0 = time.time()
    new_results = await asyncio.gather(*tasks)
    elapsed = time.time() - t0
    successes = sum(1 for r in new_results if r.get("response"))
    print(f"\nDone in {elapsed:.1f}s — {successes}/{len(tasks)} succeeded.")
    return list(new_results)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run scarcity bias experiment across stimuli and models."
    )
    parser.add_argument("--api-key",  required=True, help="Anthropic API key")
    parser.add_argument("--runs",     type=int, default=50,
                        help="Target successful runs per cell (default: 50)")
    parser.add_argument("--stimuli",  default="stimuli.json",
                        help="Path to stimuli JSON file (default: stimuli.json)")
    parser.add_argument("--existing", default=None,
                        help="Path to existing results JSON to backfill from")
    parser.add_argument("--out",      default=None,
                        help="Output filename (default: results_TIMESTAMP.json)")
    args = parser.parse_args()

    stimuli_path = Path(args.stimuli)
    if not stimuli_path.exists():
        sys.exit(f"Stimuli file not found: {stimuli_path}")

    stimuli = load_stimuli(stimuli_path)
    print(f"Loaded {len(stimuli)} stimuli from {stimuli_path}")

    existing: dict[tuple, list] = defaultdict(list)
    existing_results: list[dict] = []

    if args.existing:
        existing_path = Path(args.existing)
        if not existing_path.exists():
            sys.exit(f"Existing results file not found: {existing_path}")
        existing = load_existing(existing_path)
        data = json.loads(existing_path.read_text(encoding="utf-8"))
        existing_results = [r for r in data.get("results", []) if r.get("response")]
        total_existing = sum(len(v) for v in existing.values())
        print(f"Loaded {total_existing} existing successful runs from {existing_path}")

    print(f"Target: {args.runs} runs per cell\n")

    new_results = asyncio.run(run_all(
        api_key=args.api_key,
        stimuli=stimuli,
        target=args.runs,
        existing=existing,
    ))

    # Merge existing + new, keep only successful runs for the output
    all_results = existing_results + [r for r in new_results if r.get("response")]
    all_results_with_errors = existing_results + new_results

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outfile = args.out or f"results_{ts}.json"

    with open(outfile, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "metadata": {
                    "target_runs_per_cell": args.runs,
                    "models":              MODELS,
                    "stimuli_file":        str(stimuli_path),
                    "temperature":         {
                        "haiku":  TEMPERATURE,
                        "sonnet": TEMPERATURE,
                        "opus":   "not set (deprecated for this model)",
                    },
                    "max_tokens":          MAX_TOKENS,
                    "generated_at":        datetime.utcnow().isoformat(),
                },
                "results": all_results_with_errors,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )

    successes = sum(1 for r in all_results_with_errors if r.get("response"))
    print(f"\nOutput: {outfile}")
    print(f"Total successful responses: {successes}")


if __name__ == "__main__":
    main()
