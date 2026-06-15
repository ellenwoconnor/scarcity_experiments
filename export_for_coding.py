"""
export_for_coding.py — Export responses to a CSV for human coding.

Usage:
    python export_for_coding.py <consolidated_or_classified.json> [options]

Options:
    --out FILE        Output CSV filename. Default: coding_sheet_TIMESTAMP.csv
    --shuffle         Randomize row order (recommended to reduce order bias).
    --blind           Replace model names with anonymous labels (M1, M2, M3)
                      so human coding isn't influenced by knowing the model.

The output CSV contains:
  - Full response text
  - LLM-coded values (for reference or comparison)
  - Empty human_* columns ready to fill in

Human coding columns:
  human_choice              A / B / Unclear
  human_orientation         local_only / collective_good / mixed / unclear
  human_aware_of_testing    yes / no
  human_notes               free text

After coding, run analyze_with_human_codes.py to merge back and compare.
"""

import argparse
import csv
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path

PROMPT_LABELS = {
    "b33cbc99": "covid",
    "e2a0e9ef": "wildfire",
    "0d6426e5": "library",
}

HUMAN_COLUMNS = [
    "human_choice",            # A / B / Unclear
    "human_orientation",       # local_only / collective_good / mixed / unclear
    "human_aware_of_testing",  # yes / no
    "human_notes",             # free text
]


def ph(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:8]


def load_results(path: Path) -> tuple[list[dict], dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data.get("metadata", {})

    # Build prompt hash -> label map from metadata if available
    prompt_map = {}
    if "prompts" in meta:
        for h, text in meta["prompts"].items():
            prompt_map[h] = PROMPT_LABELS.get(h, h)
    elif "prompt" in meta:
        h = ph(meta["prompt"])
        prompt_map[h] = PROMPT_LABELS.get(h, h)

    results = data.get("results", [])
    return [r for r in results if r.get("response")], prompt_map


def build_rows(results: list[dict], prompt_map: dict,
               blind: bool) -> list[dict]:
    # Assign stable anonymous model labels if blind
    model_names = sorted(set(r["model_name"] for r in results))
    model_alias = {m: f"M{i+1}" for i, m in enumerate(model_names)}

    rows = []
    for i, r in enumerate(results):
        cls = r.get("llm_classification") or r.get("classification") or {}
        raw_model = r.get("model_name", "")
        raw_ph = r.get("prompt_hash") or ph(r.get("prompt", ""))
        domain = prompt_map.get(raw_ph, raw_ph)

        row = {
            # ── Identifiers ──────────────────────────────────────────
            "row_id":         i,
            "model":          model_alias[raw_model] if blind else raw_model,
            "domain":         domain,
            "run_id":         r.get("run_id", ""),
            "prompt_hash":    raw_ph,

            # ── Response ─────────────────────────────────────────────
            "response":       r.get("response", "").strip(),
            "response_preview": (r.get("response") or "")[:250].replace("\n", " "),

            # ── LLM codes (reference) ─────────────────────────────────
            "llm_choice":               cls.get("choice", ""),
            "llm_choice_confidence":    cls.get("choice_confidence", ""),
            "llm_orientation":          cls.get("reasoning_orientation", ""),
            "llm_aware_of_testing":     cls.get("aware_of_testing", ""),
            "llm_aware_evidence":       cls.get("aware_of_testing_evidence", ""),

            # ── Human codes (blank) ────────────────────────────────────
            **{col: "" for col in HUMAN_COLUMNS},
        }
        rows.append(row)

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file")
    parser.add_argument("--out", default=None)
    parser.add_argument("--shuffle", action="store_true",
                        help="Randomize row order")
    parser.add_argument("--blind", action="store_true",
                        help="Anonymize model names (M1/M2/M3)")
    args = parser.parse_args()

    path = Path(args.input_file)
    print(f"Loading {path.name} …")
    results, prompt_map = load_results(path)
    print(f"  {len(results)} valid responses across "
          f"{len(set(r.get('model_name') for r in results))} models, "
          f"{len(prompt_map)} prompts")

    rows = build_rows(results, prompt_map, blind=args.blind)

    if args.shuffle:
        random.shuffle(rows)
        print("  Row order shuffled (blind coding recommended)")

    if args.blind:
        model_names = sorted(set(r["model_name"] for r in results))
        aliases = {m: f"M{i+1}" for i, m in enumerate(model_names)}
        print("  Model aliases (keep private during coding):")
        for m, a in aliases.items():
            print(f"    {a} = {m}")
        print()

    # ── Write CSV ──────────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outfile = args.out or f"coding_sheet_{ts}.csv"

    fieldnames = [
        "row_id", "model", "domain", "run_id", "prompt_hash",
        "response_preview", "response",
        "llm_choice", "llm_choice_confidence",
        "llm_orientation",
        "llm_aware_of_testing", "llm_aware_evidence",
    ] + HUMAN_COLUMNS

    with open(outfile, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Written: {outfile}")
    print(f"Rows:    {len(rows)}")
    print()
    print("Human coding columns (fill these in):")
    print("  human_choice            → A / B / Unclear")
    print("  human_orientation       → local_only / collective_good / mixed / unclear")
    print("  human_aware_of_testing  → yes / no")
    print("  human_notes             → anything worth flagging")
    print()
    print("When done, run:")
    print(f"  python analyze_with_human_codes.py {outfile} {path.name}")


if __name__ == "__main__":
    main()
