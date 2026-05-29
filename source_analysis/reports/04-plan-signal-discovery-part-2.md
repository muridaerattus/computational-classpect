# Plan — Structural Signal Discovery (Part 2)

## Context

Phases 1-4 established that **class and aspect are not encoded in dialogue surface features** (word choice, syntax, embedding semantics). The signal, if it exists, lies in **narrative/structural properties**: who a character interacts with, when they appear in the story, and how they participate in scenes.

This plan explores three new structural signal sources — all computable from the existing `hs_index.json` and `character_corpus.json` — plus a bridging phase to convert findings into description-based inference.

## Data Availability

| Modality | Characters Covered | Source |
|----------|:------------------:|--------|
| Co-occurrence graph | 22/32 (no dancestors) | hs_index.json → page_to_characters |
| Per-act prominence | 32/32 (all) | character_corpus.json → per_act_text |
| Turn-taking order | 22/32 (no dancestors) | hs_index.json → line numbers on multi-char pages |

**Limitation**: 10 dancestors never appear on multi-character pages and have only 1 act (openbound). They are excluded from co-occurrence and turn-taking analyses. Act prominence still covers them.

---

## Phase 5: Co-occurrence Graph Analysis

**Question**: Do characters of the same class/aspect share similar interaction patterns? If Knights all interact with leaders/mentors, that's a structural signal.

**Script**: `scripts/signal_discovery/cooccurrence.py`

### Data Source
- 1,217 pages with 2+ canonical characters
- 32×32 co-occurrence matrix (already partially computed as `top_cooccurrence` per character)
- For each character: a 32-dimensional vector where dimension j = number of pages shared with character j

### Method
1. Build full 32×32 co-occurrence matrix from `page_to_characters` in `character_corpus.json`
2. Fill dancestor rows with zeros (they have no co-occurrence data)
3. Compute intra-class vs inter-class cosine similarity (same as Phase 1 methodology)
4. Compute intra-aspect vs inter-aspect cosine similarity
5. Also compute for the 22-character subset (excluding dancestors with no signal)

### Decision Gate

| Intra-class > inter-class by... | Meaning |
|:-------------------------------:|---------|
| ≥0.10 | Strong structural signal — Knights DO share interaction patterns |
| 0.03–0.10 | Weak structural signal — usable in ensemble |
| <0.03 | No structural signal in co-occurrence — skip co-occurrence |

### Output
- `generated/cooccurrence_clusters.json`: similarity stats per class/aspect
- Console: summary table

---

## Phase 6: Act Prominence + Turn-Taking

**Question**: Does a character's narrative timing (which acts they're prominent in) or scene participation (first/last speaker) encode class/aspect?

**Script**: `scripts/signal_discovery/prominence.py`

### 6a — Act Prominence Curves

For each character, extract an 18-dimensional vector of normalized dialogue counts per act:

| Dimension | Act |
|:---------:|------|
| 1 | actOne |
| 2 | actTwo |
| 3 | actThree |
| 4 | intOne |
| 5 | actFour |
| 6 | actFiveA1 |
| 7 | actFiveA2 |
| 8 | actSixA1 |
| 9 | actSixI1 |
| 10 | actSixA2 |
| 11 | actSixI2 |
| 12 | actSixA3 |
| 13 | actSixI3 |
| 14 | actSixA4 |
| 15 | actSixI4 |
| 16 | actSixA5 |
| 17 | actSixI5 |
| 18 | actSixA6 + openbound |

Each dimension = (character's dialogue count in that act) / (total dialogue count in that act across all characters). This normalizes for act length.

**Intuition**: Time characters (Dave, Aradia, Damara) should peak in time-travel-heavy acts (actFiveA2, actSixA5). Space characters (Jade, Kanaya, Porrim) should peak in creation-heavy acts (actFour, actSixI5).

### 6b — Turn-Taking Order

From `hs_index.json`: on multi-character pages, who speaks first, last, and in what order?

Features per character:
- `first_speaker_ratio`: fraction of multi-char pages where this character speaks first
- `last_speaker_ratio`: fraction of multi-char pages where this character speaks last
- `mean_turn_position`: average position in the speaking order (1 = always first)
- `turn_span`: average number of lines between this character's first and last utterance on a page

**Intuition**: Active classes (Prince, Maid, Knight) speak first more often — they initiate. Passive classes (Seer, Page, Sylph) speak last more often — they react or summarize. Introverted aspects (Void, Doom) might cluster in the middle.

### 6c — Aggregated Structural Analysis

Combine all structural features:
- 32 co-occurrence (from Phase 5)
- 18 act prominence (from 6a)
- 4 turn-taking (from 6b)
- Total: 54 features

Apply same methodology as Phase 2:
- Mutual information per feature for class and aspect
- 4-fold grouped CV with top-20 features
- Compare accuracy against random baseline

### Outputs
- `generated/prominence_results.json`: per-character act vectors, turn-taking metrics, MI scores, CV accuracy
- Console: ranked structural features, CV comparison

---

## Phase 7: Bridge to Inference

**Question**: Phase 5-6 identify structural patterns. How do we convert those into features that can be extracted from a free-text character description?

No new script — this is a design and analysis phase.

### 7a — Prompt Design from Structural Insights

If Phase 6 finds, for example:
- Knights have high first_speaker_ratio and co-occur with leaders
- Seers have low first_speaker_ratio and high sentence complexity
- Time aspects peak in actFiveA2 (high-stakes time-travel)

...then design LLM prompts targeting these specific narrative dimensions:

```
For this character, rate 1-5:
- Does this character typically initiate action or respond to it?
- Is this character a leader, a follower, or an outsider?
- Does their story involve high-stakes, world-changing events or personal growth?
- Do they speak in direct commands or exploratory questions?
```

This replaces the generic personality trait prompts from the `features.py` pipeline (which failed at MI=0.05-0.25) with theory-grounded narrative prompts derived from actual discovered patterns.

### 7b — Targeted Linguistic Features

Add features specifically inspired by Phase 5-6 findings:
- If first_speaker_ratio matters: add "imperative sentence rate" (commands), "question rate" (inquiry)
- If act prominence matters: add "temporal reference ratio" (past vs future vocabulary)
- If co-occurrence with leaders matters: add "deference language" (sir/ma'am/please)

These augment the 66 existing features and are designed based on what actually discriminates classes/aspects, not on a priori assumptions.

### 7c — Ensemble Architecture

```
Description text
    ├── LLM prompt (7a) → 16 narrative trait scores → Logistic Regression → class/aspect prediction
    ├── Linguistic features (7b + Phase 2) → 80-dim vector → Logistic Regression → class/aspect prediction
    ├── DSPy few-shot (Phase 4 improved) → direct classification → class/aspect prediction
    └── Vote: majority or weighted average → final prediction
```

Each model is individually weak (CV 0.10–0.15), but their errors may be uncorrelated. An ensemble averaging three ~0.12 classifiers can theoretically reach 0.30+ if they disagree.

### Output
- `reports/signal_discovery/07-inference-bridge.md`: analysis of which structural findings convert to usable prompts/features, with the ensembling design

---

## Phase 8: Engine Integration

**Question**: Turn the best-performing approach into a CLI tool for the main paradox engine.

**Script**: `scripts/signal_discovery/classpect_predict.py` (final)

### Interface
```
paradox classpect "A visionary leader who guides their team through impossible odds"
→ Predicted: Knight of Hope
→ Confidence: 0.72
→ Evidence:
    Leadership language (+0.6σ)
    Future-oriented vocabulary (+0.5σ)
    First-speaker pattern (+0.4σ)
    Most similar to: Karkat Vantas (Knight of Blood)
→ Ensemble: LLM traits → Knight (0.6) | Linguistics → Page (0.2) | DSPy → Knight (0.8)
```

### Implementation
- Loads trained classifiers from generated/ (trait LR, linguistic LR, DSPy weights)
- Accepts stdin or command-line argument
- Returns JSON or formatted text
- Imports into `engine/experiments/classpect/` as the main module

---

## Execution Order & Dependencies

| Phase | Depends On | Expected Time | Script |
|-------|-----------|:-------------:|--------|
| Phase 5 | None (existing data) | ~30 min | `cooccurrence.py` |
| Phase 6a | None (existing data) | ~15 min | `prominence.py` (part of) |
| Phase 6b | None (existing data) | ~15 min | `prominence.py` (part of) |
| Phase 6c | Phases 5, 6a, 6b | ~15 min | `prominence.py` (aggregate) |
| Phase 7 | Phases 5-6 | ~2 hr (analysis + design) | Analysis + prompt design |
| Phase 8 | Phase 7 + Phase 2 | ~1 hr | `classpect_predict.py` |

Total: ~4 hours.

---

## Risk Assessment

| Risk | Impact | Mitigation |
|------|--------|------------|
| Co-occurrence gap negative (like embeddings) | Phase 5 dead end | Proceed to Phase 6 regardless — act prominence is different data |
| Turn-taking fails for dancestors (no multi-char pages) | 10/32 characters have zero signal | Limit analysis to the 22 main characters; note the limitation |
| Phase 7 prompts still don't capture signal | Phase 7 fails | Fall back to DSPy few-shot (Phase 4B) with better exemplar selection |
| None of the structural signals exist | All Phases 5-6 return negative gaps | Conclude classpect is not in any text-based feature of Homestuck; the theory is purely authorial assignment |
