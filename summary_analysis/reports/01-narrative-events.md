# Narrative Event Analysis

**Question:** Do characters of the same class/aspect share similar patterns of narrative events — the kinds of things that happen to them over the course of the story?

This is a fundamentally different signal modality from everything tested in `source_analysis/`. Instead of words, syntax, co-occurrence, or timing, it captures *what happens to a character*: deaths, transformations, betrayals, discoveries, etc.

## Data Source

[actspages.net](https://actspages.net/) — a fan-maintained site with human-written synopses of every page of Homestuck. Unlike the raw dialogue (`hs_index.json`), these synopses describe **visual and animated events** that the text alone misses (e.g., [S] Cascade, God Tier ascensions, Jack Noir's rampage).

20 act/subact pages were scraped, yielding 480 date-by-date log entries with structured "adventure log" descriptions of what happens on each page.

## Method

### Event Extraction

For each of the 32 canon characters, collected:
- **Prose synopsis** from each act the character appears in (the narrative summary paragraphs)
- **Adventure log entries** (the page-level action descriptions mentioning the character)

These were sent to Qwen3.6-35B-A3B-MTP-GGUF with a prompt asking to classify the character's events into 14 categories:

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

### Feature Vectors

Per character: a **14-dim vector** of event-type counts. Two variants tested: normalized (proportions summing to 1) and raw counts.

### Evaluation

Same protocol as all prior phases:
- Intra/inter-class and intra/inter-aspect cosine similarity
- 4-fold grouped LR CV

## Results

| Metric | Normalized | Raw Counts | 22-char subset |
|--------|:---------:|:----------:|:--------------:|
| Class gap | **+0.142** | +0.068 | +0.125 |
| Aspect gap | **+0.170** | +0.074 | +0.116 |
| CV class | **0.031** | 0.031 | 0.0 |
| CV aspect | **0.031** | 0.0 | 0.0 |
| Baseline | 0.083 | 0.083 | 0.083 |

### Best groups (normalized vectors)

| Group | Type | Gap | Members |
|-------|------|:---:|---------|
| Rage | Aspect | **+0.414** | Gamzee, Kurloz |
| Light | Aspect | **+0.286** | Rose, Aranea, Vriska |
| Thief | Class | **+0.254** | Vriska, Meenah |
| Sylph | Class | **+0.238** | Kanaya, Aranea |
| Prince | Class | **+0.230** | Dirk, Eridan, Kurloz |
| Life | Aspect | **+0.248** | Jane, Feferi, Meenah |

### Quality

- 1,926 total events classified across 32 characters (60 avg/char)
- 21/32 characters have events in most categories
- 3 characters (Kankri, Latula, Porrim) have no events — not mentioned in any synopsis
- 10 dancestors have 0-3 events each (Openbound-only)

## Interpretation

The intra/inter gaps are **positive** (+0.14 class, +0.17 aspect) — unlike most prior phases (which were near-zero or negative). This means characters of the same class/aspect *do* share more similar event profiles than characters of different classes/aspects.

However, the CV accuracy of **0.031** (below the 0.083 random baseline) means this similarity does not generalize to held-out characters. Given only 14 dimensions and 2-3 members per class, the positive gaps are likely an artifact of small sample sizes rather than true signal.

The specific groups with large gaps are consistent with findings from Phase 5 (co-occurrence):
- **Light** (+0.286): Rose, Aranea, Vriska all share "seeker of knowledge" narrative patterns
- **Thief** (+0.254): Vriska and Meenah both "take" from others
- **Rage** (+0.414): Gamzee and Kurloz are both juggalo characters with very similar event arcs

These are interpretable but don't generalize across all 12 classes/aspects.

## Conclusion

Narrative event profiles (9th signal modality tested) show the same pattern as every prior approach: **weak intra-group similarity that doesn't generalize.** The 0.031 CV confirms no usable classification signal.

This closes the final plausible signal source. The ceiling of 0.125 (from Phase 2/4 TF-IDF + LR) remains the best result across all 9 modalities.

## Files

- `scripts/scrape.py` — Fetch 20 act pages from actspages.net
- `scripts/parse.py` — Extract adventure log entries + prose synopses
- `scripts/events.py` — LLM-based event classification (14 categories per character)
- `scripts/evaluate.py` — Intra/inter gap + 4-fold CV
- `data/raw/` — Raw HTML from actspages.net
- `generated/parsed_entries.json` — 480 structured log entries across 32 characters
- `generated/event_vectors.json` — Per-character 14-dim event vectors
