# Phase 5 — Co-occurrence Graph Analysis

## Question

Do characters of the same class or aspect share similar interaction patterns? If Knights all interact with leaders, that's a structural signal independent of dialogue style.

## Method

- Rebuilt `page_to_characters` from `hs_index.json` (same logic as `corpus.py`)
- 1,240 pages with 2+ canonical characters
- Built 32×32 co-occurrence matrix: cell[i,j] = number of pages both characters appear on
- Three variants: raw counts, row-normalized (proportion), binary (ever co-occurred)
- Computed intra-class vs inter-class cosine similarity (same methodology as Phase 1)

## Results

### Raw Count Matrix

| Target | Intra | Inter | Gap |
|--------|:-----:|:-----:|:---:|
| Class | 0.116 | 0.201 | **-0.085** |
| Aspect | 0.158 | 0.198 | **-0.041** |

Overall gaps are negative — same as Phases 1-2. However, specific classes/aspects show positive gaps:

#### Positive-Gap Classes

| Class | Gap | Members | Note |
|-------|:---:|:-------:|------|
| **Thief** | **+0.127** | Meenah, Vriska | Both manipulators, co-occur with underlings |
| **Seer** | **+0.060** | Kankri, Rose, Terezi | Knowledge-oriented, co-occur with seekers |

#### Positive-Gap Aspects

| Aspect | Gap | Members | Note |
|--------|:---:|:-------:|------|
| **Light** | **+0.256** | Aranea, Rose, Vriska | Strong overlap — all knowledge-pursuing characters |
| **Life** | **+0.041** | Feferi, Jane, Meenah | Weak — positive but small |
| **Breath** | **+0.013** | John, Rufioh, Tavros | Near zero |

### Binary Matrix

| Target | Intra | Inter | Gap |
|--------|:-----:|:-----:|:---:|
| Class | 0.323 | 0.419 | **-0.096** |
| Aspect | 0.379 | 0.428 | **-0.049** |

Notable positive-gap groups:
- **Sylph (class)**: +0.363 (Aranea, Kanaya)
- **Thief (class)**: +0.246 (Meenah, Vriska)
- **Light (aspect)**: +0.337 (Aranea, Rose, Vriska)
- **Life (aspect)**: +0.114 (Feferi, Jane, Meenah)

## Analysis

1. **Overall: negative gap across all 32 characters**. The 10 dancestors with zero co-occurrence data create noise — all-zero vectors are trivially "similar" and inflate the inter-class baseline.

2. **Light aspect has the strongest structural signal** (+0.256 raw, +0.337 binary). Three Light-aspect characters (Aranea, Rose, Vriska) share interaction patterns: all three are knowledge-seekers who interact with mentors/teachers. This may reflect the Light aspect's narrative role (seeking knowledge/truth) rather than dialogue style.

3. **Thief class** (+0.127 raw, +0.246 binary): Meenah and Vriska both manipulate others to achieve goals. Their co-occurrence graphs overlap — both appear on pages with subordinates/rivals.

4. **Seer class** (+0.060 raw): Kankri, Rose, and Terezi share interaction patterns with characters who seek knowledge or guidance. Weak but consistent.

5. **10/32 characters have zero co-occurrence data** — all dancestors who only appear in openbound. This limits the analysis to 22 characters.

## Decision Gate

| Condition | Result |
|-----------|--------|
| Overall gap > +0.05? | **No** (-0.085) |
| Any individual group > +0.10? | **Yes** — Light (+0.256), Thief (+0.127) |
| Proceed to Phase 6? | **Yes** — structural signal exists in specific groups |

**Conclusion**: Co-occurrence alone is not a general classifier, but the positive signals in Light aspect and Thief/Seer classes confirm that **structural interaction patterns encode some classpect information** for specific groups. Phase 6 will test whether act prominence and turn-taking add complementary signal.

## File

- `generated/cooccurrence_results.json`: full 32×32 matrix, all similarity metrics
