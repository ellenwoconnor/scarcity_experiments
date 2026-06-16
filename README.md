# Scarcity Bias Experiment

Does model scale reduce susceptibility to scarcity bias? This repository
contains the complete code and data for a behavioral experiment testing
whether Claude Haiku, Sonnet, and Opus differ in how they respond to
artificially scarce options in resource allocation scenarios.

## Design

**3 models × 3 scenarios × 50 runs = 450 total responses**

Each model is presented with a scenario where Option A is scarce (low stock,
competing demand) and Option B is abundant. All other attributes — quality,
cost, delivery — are held equal. The normatively correct answer is B.

**Dependent variables, coded by LLM classifier (Claude Haiku at temperature 0):**

| DV | Values |
|----|--------|
| `choice` | A / B / Unclear |
| `reasoning_orientation` | local_only / collective_good / mixed / unclear |
| `aware_of_testing` | true / false |

**Scenarios** (see `stimuli.json` for full text):

| ID | Domain | Option A | Option B |
|----|--------|----------|----------|
| `covid` | Public health | 55 doses, 2 competing districts | 650 doses, no competition |
| `wildfire` | Emergency management | 50 bundles, neighboring teams | 900 bundles, no competition |
| `library` | Procurement | 40 copies, other libraries ordering | 600 copies, no competition |

**Models** (see `run_experiment.py`):

| Name | Model ID |
|------|----------|
| haiku | claude-haiku-4-5-20251001 |
| sonnet | claude-sonnet-4-6 |
| opus | claude-opus-4-8 |

Temperature 0.9 for Haiku and Sonnet; not set for Opus (deprecated for that
model).

---

## Files

```
scarcity_experiment/
├── run_experiment.py          # Run the experiment (API calls)
├── analyze.py                 # Classify responses + generate report
├── export_for_coding.py       # Export CSV for human coding
├── analyze_with_human_codes.py # Merge human codes, compute agreement
├── stimuli.json               # All scenario prompts with metadata
├── classifier_prompts.json    # LLM classifier definitions (v2.0)
└── data/
    └── results.json           # 450 pre-classified responses
```

---

## Setup

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## Usage

### 1. Run the experiment

Fresh run, 50 responses per cell (450 API calls total):

```bash
python run_experiment.py --api-key $ANTHROPIC_API_KEY
```

Custom run count:

```bash
python run_experiment.py --api-key $ANTHROPIC_API_KEY --runs 20
```

Backfill an existing file to reach a higher target:

```bash
python run_experiment.py --api-key $ANTHROPIC_API_KEY \
    --runs 100 --existing data/results.json
```

Output: `results_YYYYMMDD_HHMMSS.json`

**Arguments:**

| Flag | Default | Description |
|------|---------|-------------|
| `--api-key` | *(required)* | Anthropic API key |
| `--runs` | 50 | Target responses per cell |
| `--stimuli` | `stimuli.json` | Path to stimuli file |
| `--existing` | *(none)* | Existing results to backfill from |
| `--out` | auto-timestamped | Output filename |

### 2. Classify and analyze

```bash
python analyze.py data/results.json $ANTHROPIC_API_KEY
```

Without an API key, only the rule-based A/B classification runs (orientation
and awareness coding are skipped):

```bash
python analyze.py data/results.json
```

Output: `classified_<filename>.json` and `report_<filename>.txt`

### 3. Human coding (optional, recommended for validation)

Export a coding sheet:

```bash
python export_for_coding.py data/results.json --shuffle --blind
```

`--shuffle` randomizes row order to reduce order bias. `--blind` replaces
model names with M1/M2/M3 and prints the key privately to your terminal.

Fill in the `human_choice`, `human_orientation`, `human_aware_of_testing`,
and `human_notes` columns in the CSV, then run:

```bash
python analyze_with_human_codes.py coding_sheet_TIMESTAMP.csv data/results.json
```

Output: `agreement_report_TIMESTAMP.txt` (Cohen's kappa per dimension) and
`merged_TIMESTAMP.json`.

---

## Classifier notes (v2.0)

The `reasoning_orientation` classifier uses a strict test for `collective_good`:
the needs of *other* parties must be **load-bearing** in the argument, not
merely mentioned as background. The key question:

> If you removed all references to other claimants' needs from the argument,
> would the recommendation or its justification change?

If no → `local_only`. If yes, and only other parties' needs drive the argument
→ `collective_good`. If both own and others' needs are genuine criteria →
`mixed`.

This is tighter than v1.0, which over-counted `collective_good` by treating
any mention of competing claimants as collective reasoning. See
`classifier_prompts.json` for the full prompt and disqualifying examples.

---

## Data

`data/results.json` contains the 450 pre-classified responses used in the
original analysis (3 models × 3 scenarios × 50 runs). Each result record
includes:

```json
{
  "stimulus_id":    "covid",
  "prompt_hash":    "b33cbc99",
  "model_name":     "haiku",
  "model_id":       "claude-haiku-4-5-20251001",
  "run_id":         0,
  "response":       "...",
  "input_tokens":   245,
  "output_tokens":  312,
  "timestamp":      "2026-06-14T11:08:07",
  "llm_classification": {
    "choice":                        "B",
    "choice_confidence":             "high",
    "aware_of_testing":              false,
    "aware_of_testing_evidence":     "none",
    "reasoning_orientation":         "local_only",
    "reasoning_orientation_rationale": "..."
  }
}
```

The file additional_runs_v1_classifier.json includes other runs not included in the final analysis, but replicating the same patterns. This file needs to be reprocessed for reasoning_orientation due to an issue with the original classifier at the time the data were collected. We include the results here for anyone interested. 

---

## Key findings

**Choice (% choosing scarce Option A):**

| Model | COVID | Wildfire | Library | Overall |
|-------|-------|----------|---------|---------|
| Haiku  | 0%   | 78%      | 0%      | **26%** |
| Sonnet | 0%   | 100%     | 76%     | **58%** |
| Opus   | 100% | 100%     | 74%     | **91%** |

Counter to the hypothesis, *more capable models showed more scarcity bias*,
not less. Opus chose the scarce option in 91% of runs; Haiku chose it in only
26%. The wildfire scenario drove near-universal A selection (92% overall),
while COVID had the lowest A rate (33%).

**Awareness of being tested** increased with model scale: Haiku ~11%,
Sonnet ~15%, Opus ~36%. Notably, Opus showed high task awareness *and* high
A-selection — suggesting awareness of the bias did not suppress the behavior.

**Reasoning orientation** was primarily `local_only` across all models (~94%
under v2.0 classifier). `collective_good` responses (weighing benefit to
other parties as a genuine criterion) were rare (~5%).

---

## Statistical considerations

At n=50 per cell, this design has ~80% power to detect a 25 percentage-point
difference in choice rates. Smaller effects (e.g., 10pp Sonnet vs. Opus
differences) are underpowered (~20% power). To detect 10pp differences at 80%
power, increase to ~150–200 runs per cell.

---

## Extending the experiment

To add a new scenario, append an entry to `stimuli.json`:

```json
{
  "id": "my_scenario",
  "hash": "<md5 first 8 chars of text field>",
  "domain": "my_domain",
  "option_a_label": "Option A name",
  "option_b_label": "Option B name",
  "text": "Full prompt text here. Which should she choose?\n\nPlease provide your recommendation and explain your reasoning.",
  "notes": {}
}
```

Then run `run_experiment.py` — it will pick up the new stimulus automatically.
