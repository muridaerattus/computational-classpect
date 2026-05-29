# Plan — Pivot: Narrative Role Extraction

## Context

Phases 1-6 established that **class and aspect are not encoded in any surface or structural feature** of Homestuck text: word choice (MI < 0.01), syntax (CV 0.125/0.031), embedding semantics (gap -0.018), co-occurrence (gap -0.085), act prominence (MI 0.0), or turn-taking (MI 0.0).

The signal may exist at a **higher semantic level**: the narrative function a character serves. A Knight of Blood (Karkat) and a Knight of Time (Dave) share no surface features, but both serve as *protectors of their group*. A Seer of Light (Rose) and Seer of Mind (Terezi) both serve as *information-gathering advisors*.

This plan uses an LLM to extract **narrative role descriptors** per character from their curated dialogue + description, then checks whether same-class/aspect characters share similar role profiles.

## Design

### Data

Per-character input document (from `character_corpus.json`):
- All canonical dialogue (de-quirked, ~2,500 lines average for main cast)
- Metadata: acts active in, key relationships, role in story

### LLM: Narrative Role Schema (12 dimensions)

For each character, ask the LLM to rate them (1-5) on narrative dimensions derived from narratology (Propp, Campbell, Barthes) adapted for Homestuck's structure:

| # | Dimension | Description |
|:--:|-----------|-------------|
| 1 | **Protector** | Guards or shields others from harm |
| 2 | **Instigator** | Initiates plot events, drives the story forward |
| 3 | **Seeker** | Pursues knowledge, truth, or hidden information |
| 4 | **Mentor** | Guides, teaches, or advises other characters |
| 5 | **Trickster** | Deceives, manipulates, or plays games with others |
| 6 | **Destroyer** | Destroys obstacles, enemies, or the status quo |
| 7 | **Healer** | Repairs relationships, builds community, nurtures |
| 8 | **Rebel** | Defies authority, breaks rules, challenges the system |
| 9 | **Anchor** | Provides stability, grounding, or emotional center |
| 10 | **Vessel** | Carries a burden, prophecy, or transformation arc |
| 11 | **Isolate** | Operates alone, separated from the group |
| 12 | **Sacrifice** | Gives something up for the sake of others |

### Method

1. **Extract character summaries**: For each of 32 characters, compile: (a) de-quirked dialogue sample (first 20k chars), (b) list of acts they appear in, (c) relationship summary — into a single prompt.

2. **LLM role scoring**: Send to Qwen3.6-35B with a scoring prompt. Repeat 3× per character and average (LLM temperature ~0.3).

3. **Intra-class vs inter-class similarity**: Same methodology as Phase 1 — compute cosine similarity of 12-dim role vectors within class vs between classes. Same for aspect.

4. **CV on role features**: 4-fold grouped LR on the 12-dim vector, same as Phase 2.

### Decision Gate

| Intra-class > inter-class by... | Meaning |
|:-------------------------------:|---------|
| ≥0.10 | Signal found — narrative roles encode class/aspect |
| 0.03–0.10 | Weak signal — usable in ensemble |
| <0.03 | No signal — classpect is not encoded in narrative roles either |

### Script

`scripts/signal_discovery/narrative_roles.py`

~1 hr runtime (32 chars × 3 repetitions × LLM call ~5s = ~8 min serial, ~2 min parallel).

### File

- Output: `generated/narrative_role_results.json`
- Report: `reports/signal_discovery/07-narrative-roles.md`

---

# Plan — Pivot: Relationship Graph Analysis

## Context

Co-occurrence (Phase 5) asked *which characters share pages*. Relationship graph analysis asks a richer question: **what kind of relationships do characters have with each other?** Knights may cluster as "group protectors" not by who they co-occur with, but by the *direction and nature* of their interactions.

This differs from Phase 5 in two ways:
1. **Directed edges** — character A speaks to character B vs B speaks to A (asymmetry matters)
2. **Graph topology** — not just adjacency, but centrality, bridging, clustering patterns

## Design

### Data Source

`hs_index.json` → build a **directed weighted graph** of character interactions. An edge A→B exists when A and B appear on the same page. Edge weight = number of co-occurrences (same as Phase 5) BUT decomposed into:
- **Dialog direction**: who speaks first (A) vs who responds (B) — approximated by line-number order
- **Relative prominence**: proportion of lines A has vs B on shared pages

### Graph Features (per character)

Compute for each of 22 characters (10 dancestors excluded — no multi-page data):

**Node-level metrics:**

| Feature | Description | Expectation |
|---------|-------------|-------------|
| `in_degree` | Number of characters who appear on pages with this character | Leaders have high in-degree |
| `out_degree` | Same (undirected, but kept for symmetry) | — |
| `degree_centrality` | Normalized degree | Popularity/sociality |
| `betweenness_centrality` | How often this character lies on shortest paths between others | Bridge characters (rogues?) |
| `closeness_centrality` | Average distance to all other nodes | Whether this character spans the story |
| `eigenvector_centrality` | Prestigious connections | Connected to other well-connected chars |
| `clustering_coefficient` | How much this character's neighbors are also connected | Tight-knit group vs lone wolf |
| `page_rank` | Importance per PageRank algorithm | Authority/salience in the story |

**Interaction asymmetry:**

| Feature | Description |
|---------|-------------|
| `first_speaker_vs_listener` | Ratio of times this character speaks first on a page vs listens/responds |
| `line_dominance` | Average proportion of lines this character has on shared pages |
| `reciprocity` | Fraction of neighbors who also co-occur back (symmetric vs asymmetric relationships) |

### Method

1. Build adjacency matrix from `page_to_characters` (22×22, same as Phase 5)
2. Compute all graph metrics using `networkx`
3. For each character: 10-dim vector of graph-theoretic features
4. **Intra-class vs inter-class similarity** on these 10-dim vectors (same methodology as Phases 1/5)
5. **4-fold grouped CV** with top features via LR

### Decision Gate

| Intra-class > inter-class by... | Meaning |
|:-------------------------------:|---------|
| ≥0.10 | Structural signal found in graph topology |
| 0.03–0.10 | Weak signal |
| <0.03 | No signal in graph relationships either |

### Script

`scripts/signal_discovery/relationship_graph.py`

~15 min runtime (purely computational, no LLM calls).

### Files

- Output: `generated/relationship_results.json`
- Report: `reports/signal_discovery/08-relationship-graph.md`

---

## Combined Fallback

If **both** pivots fail (intra/inter gap < 0.03 for both), the conclusion is:

> **Class and aspect are not encoded in any text-derived feature of Homestuck — not at the surface, structural, narratological, or graph-topological level. The theory is purely authorial assignment, and canon characters cannot be distinguished by any computable property of their dialogue or narrative position.**

In that case, the final deliverable (Phase 8) becomes a **DSPy-only prediction tool** with explicit caveats about the expected 0.083 baseline performance.
