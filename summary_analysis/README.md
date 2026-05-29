# Homestuck Narrative Event-Based Classpect Analysis

This experiment tests whether class and aspect are encoded in the *kinds of narrative events* that happen to characters — deaths, transformations, betrayals, discoveries, etc. Unlike the text-based approach in `source_analysis/`, this uses human-written story synopses from a fan site.

*Disclaimer: Basically the entire of this directory is AI-generated. The code is runnable, the results are real and verifiable for what they're worth, but every line of every script in this directory was written by an LLM as an experiment to see if you can do math on the entirety of Homestuck. Honestly, I'm pretty sure this is the one human-written line in the whole thing.*

## Result: Negative

Narrative event profiles show weak intra-group similarity that doesn't generalize. The CV accuracy of **0.031** (below the 0.083 random baseline) confirms no usable classification signal.

| Metric | Normalized | Raw Counts | 22-char subset |
|--------|:---------:|:----------:|:--------------:|
| Class gap | +0.142 | +0.068 | +0.125 |
| Aspect gap | +0.170 | +0.074 | +0.116 |
| CV class | 0.031 | 0.031 | 0.0 |
| CV aspect | 0.031 | 0.0 | 0.0 |
| Baseline | 0.083 | 0.083 | 0.083 |

The best gaps are in specific subgroups (Rage +0.414, Light +0.286, Thief +0.254, Sylph +0.238) but these don't generalize across all 12 classes/aspects. This is consistent with the ceiling of ~0.125 found in `source_analysis/`.

## Ground Truth

32 canon-labeled characters (from `config.py`):
- 8 beta kids, 12 Alternian trolls, 12 dancestors
- 2-3 examples per class and per aspect

## Data Sources

This experiment uses [actspages.net](https://actspages.net/), a fan-maintained site with human-written synopses of every page of Homestuck. Out of respect to the authors of the site, I will not include the scripts used to download and parse the site.

Unlike the raw dialogue from `hs_index.json`, these synopses describe **visual and animated events** that the text alone misses (e.g., [S] Cascade, God Tier ascensions, Jack Noir's rampage). 

Two files are generated during the pipeline:

### `generated/parsed_entries.json`

480 structured adventure log entries across 20 act/subact pages. Contains:
- **`acts`** — per-act data with `synopsis` (prose summary sections) and `entries` (date-by-date log entries with page number, title, action descriptions, character mentions)
- **`all_entries`** — flattened list of all entries with act/slug annotations

### `generated/event_vectors.json`

32 14-dim event-type count vectors (one per character). The categories are:

| Category | Description |
|----------|-------------|
| death | Character dies or is killed |
| transformation | God Tier, prototyping, possession, character change |
| power_up | Gains abilities, weapons, or allies |
| loss | Loses something or someone |
| reunion | Meets someone again |
| departure | Leaves, enters, or exits |
| betrayal | Betrayed by or betrays someone |
| battle | Fights, duels, or conflicts |
| discovery | Finds information, items, or truths |
| creation | Creates something or someone |
| sacrifice | Gives something up for others |
| journey | Travels, explores, or moves through the medium |
| confrontation | Direct confrontation with antagonist or obstacle |
| resolution | Arc concludes or problem resolves |

## File Structure

```
summary_analysis/
├── README.md
├── __init__.py
├── config.py                  # Shared paths, constants, ground truth, act slugs, event categories
├── data/
│   ├── .gitignore
│   └── raw/                   # (gitignored) Raw HTML from actspages.net
├── scripts/
│   ├── scrape.py              # Step 1: fetch act summary pages from actspages.net
│   ├── parse.py               # Step 2: extract synopsis + adventure log entries from HTML
│   ├── events.py              # Step 3: LLM-based event classification per character
│   └── evaluate.py            # Step 4: intra/inter gap + 4-fold grouped LR CV
├── generated/                 # (gitignored) All output data and results
│   ├── parsed_entries.json
│   └── event_vectors.json
└── reports/
    └── 01-narrative-events.md
```

## How to Run

From the project root with `PYTHONPATH=.`:

```bash
# Step 1: scrape actspages.net
PYTHONPATH=. uv run python summary_analysis/scripts/scrape.py

# Step 2: parse HTML into structured entries
PYTHONPATH=. uv run python summary_analysis/scripts/parse.py

# Step 3: classify events via LLM (requires LLM endpoint)
PYTHONPATH=. uv run python summary_analysis/scripts/events.py

# Step 4: evaluate event vectors
PYTHONPATH=. uv run python summary_analysis/scripts/evaluate.py
```

Set `LOCAL_LLM_API_BASE` (default `http://localhost:8000/v1`), `LOCAL_LLM_API_KEY`, and `LOCAL_LLM_MODEL` (default `Qwen3.6-35B-A3B-MTP-GGUF`) for Step 3.

## Key Findings

1. **Event profiles show positive intra/inter gaps** (+0.14 class, +0.17 aspect) — unlike most signal modalities in `source_analysis/`, characters of the same class/aspect share somewhat similar event patterns.
2. **CV accuracy is 0.031** — below the 0.083 random baseline. With only 14 dimensions and 2-3 members per class, the positive gaps are likely a small-sample artifact.
3. **3 characters have zero events** (Kankri, Latula, Porrim — never mentioned in any synopsis) and **10 dancestors have 0-3 events each** (Openbound-only).
4. **Consistent with prior phases** — Light, Thief, Sylph, and Rage show the largest gaps here, matching the co-occurrence findings from `source_analysis/`.

## For the Detailed Report

See `reports/01-narrative-events.md`.