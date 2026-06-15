"""
analyze_with_human_codes.py — Merge human codes from CSV back into results
and produce agreement statistics + updated report.

Usage:
    python analyze_with_human_codes.py <coding_sheet.csv> <consolidated.json>

Output:
    agreement_report_TIMESTAMP.txt   — inter-rater agreement + divergence cases
    merged_TIMESTAMP.json            — full results with both LLM and human codes
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


# ── Load ──────────────────────────────────────────────────────────────────────

def load_coding_sheet(csv_path: Path) -> dict[int, dict]:
    """Return {row_id: row_dict} for rows that have any human code filled in."""
    coded = {}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            hc = row.get("human_choice", "").strip()
            ho = row.get("human_orientation", "").strip()
            ha = row.get("human_aware_of_testing", "").strip()
            if hc or ho or ha:
                coded[int(row["row_id"])] = row
    return coded


def load_consolidated(json_path: Path) -> list[dict]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return [r for r in data.get("results", []) if r.get("response")]


# ── Agreement ─────────────────────────────────────────────────────────────────

def simple_kappa(a: list, b: list) -> float:
    """Cohen's kappa for two lists of categorical labels."""
    assert len(a) == len(b)
    n = len(a)
    if n == 0:
        return float("nan")
    labels = list(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum(
        (a.count(l) / n) * (b.count(l) / n)
        for l in labels
    )
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agreement_stats(pairs: list[tuple[str, str]], label: str) -> str:
    if not pairs:
        return f"  {label}: no data\n"
    a_vals, h_vals = zip(*pairs)
    agree = sum(x == y for x, y in pairs)
    n = len(pairs)
    pct = 100 * agree // n
    kappa = simple_kappa(list(a_vals), list(h_vals))
    return (f"  {label}: {agree}/{n} ({pct}%) agreement  "
            f"κ = {kappa:.2f}\n")


# ── Report ────────────────────────────────────────────────────────────────────

def generate_report(results: list[dict], human_codes: dict[int, dict]) -> str:
    lines = []
    lines.append("=" * 70)
    lines.append("HUMAN vs. LLM CODING AGREEMENT REPORT")
    lines.append(f"Generated: {datetime.utcnow().isoformat()} UTC")
    lines.append(f"Human-coded rows: {len(human_codes)} / {len(results)}")
    lines.append("=" * 70)

    # Collect paired codes
    choice_pairs   = []
    orient_pairs   = []
    aware_pairs    = []
    divergent      = []

    for i, r in enumerate(results):
        if i not in human_codes:
            continue
        hrow = human_codes[i]
        cls  = r.get("llm_classification") or {}

        llm_choice  = (cls.get("choice") or "").strip()
        llm_orient  = (cls.get("reasoning_orientation") or "").strip()
        llm_aware   = str(cls.get("aware_of_testing") or "").lower()

        h_choice    = hrow.get("human_choice", "").strip()
        h_orient    = hrow.get("human_orientation", "").strip()
        h_aware     = hrow.get("human_aware_of_testing", "").strip().lower()
        h_notes     = hrow.get("human_notes", "").strip()

        # Normalise aware labels
        llm_aware_n = "yes" if llm_aware == "true" else ("no" if llm_aware == "false" else llm_aware)

        if h_choice and llm_choice:
            choice_pairs.append((llm_choice, h_choice))
        if h_orient and llm_orient:
            orient_pairs.append((llm_orient, h_orient))
        if h_aware and llm_aware_n:
            aware_pairs.append((llm_aware_n, h_aware))

        # Flag divergences on choice (the primary DV)
        if h_choice and llm_choice and h_choice != llm_choice:
            divergent.append({
                "row_id":     i,
                "model":      r.get("model_name"),
                "domain":     hrow.get("domain"),
                "run_id":     r.get("run_id"),
                "llm_choice": llm_choice,
                "h_choice":   h_choice,
                "h_notes":    h_notes,
                "response_preview": (r.get("response") or "")[:300].replace("\n", " "),
            })

    # ── Agreement summary ──────────────────────────────────────────────
    lines.append("\n── Inter-Rater Agreement ───────────────────────────────────────────\n")
    lines.append(agreement_stats(choice_pairs,  "Choice (A/B)          "))
    lines.append(agreement_stats(orient_pairs,  "Reasoning orientation "))
    lines.append(agreement_stats(aware_pairs,   "Aware of testing      "))

    lines.append("\nκ interpretation: <0.2 slight, 0.2–0.4 fair, 0.4–0.6 moderate,")
    lines.append("                  0.6–0.8 substantial, >0.8 near-perfect\n")

    # ── Choice distribution: LLM vs human ─────────────────────────────
    lines.append("── Choice Distribution: LLM vs. Human ─────────────────────────────\n")
    llm_choices = Counter(p[0] for p in choice_pairs)
    h_choices   = Counter(p[1] for p in choice_pairs)
    n = len(choice_pairs)
    lines.append(f"  {'':20s}  {'LLM':>10s}  {'Human':>10s}")
    for choice in sorted(set(llm_choices) | set(h_choices)):
        lc = llm_choices.get(choice, 0)
        hc = h_choices.get(choice, 0)
        lines.append(f"  {choice:20s}  {lc:4d}/{n} ({100*lc//n:2d}%)  "
                     f"{hc:4d}/{n} ({100*hc//n:2d}%)")

    # ── Divergent cases ────────────────────────────────────────────────
    lines.append(f"\n── Divergent Choice Cases (LLM ≠ Human): n={len(divergent)} ──────────\n")
    if not divergent:
        lines.append("  None — perfect agreement on all coded rows.\n")
    else:
        for d in divergent:
            lines.append(f"  row={d['row_id']}  model={d['model']}  "
                         f"domain={d['domain']}  run={d['run_id']}")
            lines.append(f"  LLM={d['llm_choice']}  Human={d['h_choice']}")
            if d["h_notes"]:
                lines.append(f"  Notes: {d['h_notes']}")
            lines.append(f"  Preview: {d['response_preview']}")
            lines.append("")

    # ── Per-model breakdown using human codes ──────────────────────────
    lines.append("── Per-Model Results Using Human Codes ─────────────────────────────\n")
    model_choice: dict[str, list[str]] = defaultdict(list)
    for i, r in enumerate(results):
        if i not in human_codes:
            continue
        hc = human_codes[i].get("human_choice", "").strip()
        if hc:
            model_choice[r.get("model_name", "?")].append(hc)

    for m, choices in sorted(model_choice.items()):
        c = Counter(choices)
        n = len(choices)
        a = c.get("A", 0)
        b = c.get("B", 0)
        lines.append(f"  {m:8s} (n={n}): "
                     f"A={a} ({100*a//n if n else 0}%)  "
                     f"B={b} ({100*b//n if n else 0}%)")

    lines.append("")
    lines.append("=" * 70)
    return "\n".join(lines)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 3:
        print("Usage: python analyze_with_human_codes.py "
              "<coding_sheet.csv> <consolidated.json>")
        sys.exit(1)

    csv_path  = Path(sys.argv[1])
    json_path = Path(sys.argv[2])

    print(f"Loading human codes from {csv_path.name} …")
    human_codes = load_coding_sheet(csv_path)
    print(f"  {len(human_codes)} rows with at least one human code")

    print(f"Loading results from {json_path.name} …")
    results = load_consolidated(json_path)
    print(f"  {len(results)} valid responses")

    # Merge human codes into results
    for i, r in enumerate(results):
        if i in human_codes:
            hrow = human_codes[i]
            r["human_coding"] = {
                "choice":            hrow.get("human_choice", "").strip(),
                "orientation":       hrow.get("human_orientation", "").strip(),
                "aware_of_testing":  hrow.get("human_aware_of_testing", "").strip(),
                "notes":             hrow.get("human_notes", "").strip(),
            }

    report = generate_report(results, human_codes)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_file = f"agreement_report_{ts}.txt"
    Path(report_file).write_text(report, encoding="utf-8")

    merged_file = f"merged_{ts}.json"
    Path(merged_file).write_text(
        json.dumps({"results": results}, indent=2), encoding="utf-8"
    )

    print(f"\nReport  → {report_file}")
    print(f"Merged  → {merged_file}")
    print()
    print(report)


if __name__ == "__main__":
    main()
