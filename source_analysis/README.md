# Homestuck Source-Based Classpect Signal Discovery

This experiment systematically tests whether class and aspect are computable from the text of Homestuck. It uses the full canon as source material and 32 canon-labeled characters as ground truth, testing every plausible signal modality.

*Disclaimer: Basically the entire of this directory is AI-generated. The code is runnable, the results are real and verifiable for what they're worth, but every line of every script in this directory was written by an LLM as an experiment to see if you can do math on the entirety of Homestuck. Honestly, I'm pretty sure this is the one human-written line in the whole thing.*

## Result: Negative

After 8 analysis phases across 5 distinct signal modalities, **class and aspect are not encoded in any text-derived feature of Homestuck.** The ceiling is ~0.125 for 12-way classification (baseline 0.083). This is insufficient for a production classifier.

| Modality | Method | Best Result | Baseline | Verdict |
|----------|--------|:-----------:|:--------:|:-------:|
| Word semantics | 4096-dim embeddings, intra/inter gap | gap -0.018 | — | No clustering |
| Linguistic features | 66 features (pronouns, modals, tense, etc.) | CV 0.125 | 0.083 | Near-random |
| LLM description | DSPy few-shot with feature profiles | CV 0.125 | 0.083 | Confirms ceiling |
| Co-occurrence | 32×32 page-sharing matrix | gap -0.085 | — | No signal |
| Act prominence | 18-dim per-character act curves | MI 0.0 | — | Story-arc artifact |
| Turn-taking | First/last speaker on multi-char pages | MI 0.0 | — | Character-level |
| Graph embeddings | Spectral + SVD on co-occurrence graph | CV 0.04-0.10 | 0.083 | At/below baseline |
| LLM narrative profiles | Free-form role descriptions → embed | hallucinates | — | Model doesn't know Homestuck |

The only positive finding: Light aspect (+0.256), Thief class (+0.127), and Sylph class (+0.363) show co-occurrence signal in specific subgroups — but this doesn't generalize.

## Ground Truth

32 canon-labeled characters (from `config.py`):
- 8 beta kids, 12 Alternian trolls, 12 dancestors
- 2-3 examples per class and per aspect

## Data Sources

The data for this project was sourced from the search page on https://homestuck.com. Out of respect to the authors of the story and website, I will not add these files to the repository. Three JSON files are required in `data/`:

### `data/hs_index.json`

The core corpus — 74,393 entries, every line of Homestuck parsed by act/page/line. Each entry is an object with these fields:

| Field | Meaning |
|-------|---------|
| `id` | Sequential entry number |
| `a` | Act identifier (e.g. `"actOne"`, `"actSixA6"`) |
| `p` | Page number on the Homestuck website |
| `l` | Line number within that page |
| `h` | Speaker name (e.g. `"john"`, `"karkat"`) for dialogue, or metadata type (`"narration"`, `"title"`, `"prompt-lock"`) |
| `c` | Content — the actual text of the line |

Lines where `h` is not a metadata type are character dialogue. The speaker is stored directly in `h`.

This data was sourced using the Homestuck search page on https://homestuck.com. I will not include the full JSON file here out of respect to the authors of the story and website.

### `data/hs_char_aliases.json`

Maps character handles, pesterchum names, and abbreviations to canonical names. Each key is an alias (e.g. `"egbert"`, `"eb"`, `"turntechgodhead"`, `"cg"`) and its value is the canonical name (`"john"`, `"dave"`, `"karkat"`, etc.). All aliases for a given character point to the same canonical key. This is used by `corpus.py` to normalize speaker references.

### `data/hs_act_aliases.json`

Maps act abbreviations and shorthand forms to canonical act IDs. For example, `"1"` → `"actOne"`, `"5.1"` → `"actFiveA1"`, `"i"` → `"intOne"`. Compound acts like `"5"` map to a list `["actFiveA1", "actFiveA2"]`. Used to resolve act references from `hs_index.json` entries.

## File Structure

```
experiments/source_analysis/
├── README.md
├── config.py                  # Shared paths, constants, ground truth (32 characters)
├── __init__.py
├── data/                      # (gitignored) Homestuck source data
│   ├── hs_index.json
│   ├── hs_char_aliases.json
│   └── hs_act_aliases.json
├── scripts/
│   ├── corpus.py              # Original: extract character dialogue from source
│   ├── features.py            # Original: TF-IDF + LLM trait feature extraction
│   ├── models.py              # Original: classifier training + grouped CV
│   ├── report.py              # Original: metrics, confusion matrices
│   └── signal_discovery/      # All 8 phases of analysis
│       ├── embeddings.py          # Phase 1: embedding cluster analysis
│       ├── feature_mining.py      # Phase 2: 66 linguistic features + de-quirk
│       ├── definitions.py         # Phase 3: per-class/per-aspect centroids
│       ├── predict_description.py # Phase 4: DSPy description classifier
│       ├── cooccurrence.py        # Phase 5: co-occurrence graph
│       ├── prominence.py          # Phase 6: act prominence + turn-taking
│       ├── graph_embeddings.py    # Option A: spectral graph embeddings
│       └── narrative_profiles.py  # Option B: LLM narrative profiles
├── generated/                 # (gitignored) All output data and results
└── reports/
    └── signal_discovery/      # Per-phase reports + final report
        ├── 00-final-report.md
        ├── 01-embedding-clusters.md
        ├── 02-feature-mining.md
        ├── 03-definitions.md
        ├── 04-description-classifier.md
        ├── 05-cooccurrence-results.md
        └── 06-prominence-results.md
```

## How to Run

All commands from `engine/` with `PYTHONPATH=.`:

```bash
# Original pipeline (corpus → features → models)
PYTHONPATH=. uv run python -m experiments.source_analysis.scripts.corpus
PYTHONPATH=. uv run python -m experiments.source_analysis.scripts.features
PYTHONPATH=. uv run python -m experiments.source_analysis.scripts.models

# Signal discovery phases
PYTHONPATH=. uv run python experiments/source_analysis/scripts/signal_discovery/embeddings.py
PYTHONPATH=. uv run python experiments/source_analysis/scripts/signal_discovery/feature_mining.py
PYTHONPATH=. uv run python experiments/source_analysis/scripts/signal_discovery/cooccurrence.py
PYTHONPATH=. uv run python experiments/source_analysis/scripts/signal_discovery/prominence.py
PYTHONPATH=. uv run python experiments/source_analysis/scripts/signal_discovery/graph_embeddings.py
PYTHONPATH=. uv run python experiments/source_analysis/scripts/signal_discovery/narrative_profiles.py
```

Set `LOCAL_LLM_API_BASE` (default `http://localhost:8000/v1`) and `LOCAL_LLM_API_KEY` for any script that calls the LLM.

## Key Findings

1. **De-quirk correction is essential.** Pre-correction `pron_first_sg` MI was 0.53 (artifact from leetspeak characters having zero "i" counts); post-correction it dropped to 0.26.
2. **10/32 dancestors have no structural data** (Openbound only) — they're excluded from co-occurrence and turn-taking analyses.
3. **The ceiling is 0.125** — every method converges to this value. It's not that we haven't found the right feature; there is no signal to find.
4. **Classpect is purely authorial assignment.** The 32 characters were written as individuals, not templates. Their labels have no necessary relationship to their text.

## For the Detailed Report

See `reports/signal_discovery/00-final-report.md`.