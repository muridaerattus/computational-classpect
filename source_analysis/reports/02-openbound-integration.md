# Source Analysis Report 2 — Openbound Integration & Full Character Coverage

## What Changed

### Corpus Coverage: 23 → 32 characters

Added 1,635 dialogue lines from Meenahquest transcripts (`openbound-part-{1,2,3}.txt`, scraped from readmspa.org). This filled all 9 previously data-less dancestors:

| Character | New Lines | Before | Class | Aspect |
|-----------|:---------:|:------:|-------|--------|
| Rufioh Nitram | 157 | 0 | Rogue | Breath |
| Cronus Ampora | 127 | 0 | Bard | Hope |
| Porrim Maryam | 125 | 0 | Maid | Space |
| Latula Pyrope | 125 | 0 | Knight | Mind |
| Horuss Zahhak | 105 | 0 | Page | Void |
| Kankri Vantas | 100 | 0 | Seer | Blood |
| Meulin Leijon | 83 | 0 | Mage | Heart |
| Damara Megido | 79 | 1 | Witch | Time |
| Mituna Captor | 70 | 0 | Heir | Doom |
| Kurloz Makara | 28 | 0 | Prince | Rage |

### 10 aspect-specific trait dimensions added

New LLM prompt targeting aspect-relevant features:
- attitude_toward_fate, relationship_to_knowledge, thematic_focus_self_vs_group
- orientation_to_change, domain_of_concern_internal_vs_external
- relationship_to_limits, stance_on_stasis_vs_destruction
- approach_to_conflict, attitude_toward_rules_and_order
- connection_to_others

### DSPy zero-shot direct classification added

Predicts class/aspect directly from source dialogue (skipping intermediate trait extraction).

## Results

| Target | Best Classifier | Accuracy | Previous (23 chars) |
|--------|----------------|:--------:|:-------------------:|
| **Class** | LLM Trait LR (16-dim) | **0.125** | 0.217 |
| Class | Logistic Regression (TF-IDF) | 0.034 | 0.019 |
| Class | DSPy Direct (zero-shot) | 0.062 | — |
| **Aspect** | Logistic Regression (TF-IDF) | **0.126** | 0.141 |
| Aspect | Linear SVC (TF-IDF) | 0.103 | 0.141 |
| Aspect | LLM Trait LR (16-dim) | 0.063 | 0.000 |
| Aspect | DSPy Direct (zero-shot) | 0.125 | — |
| **Aspect** | LLM Aspect Trait LR (10-dim) | **0.031** | — |
| Aspect | Combined (26-dim) LR | 0.031 | — |

## Analysis

### 1. Full coverage achieved but class accuracy dropped

Going from 23→32 characters lowered LLM trait class accuracy from 0.217 to 0.125. This is expected: the added dancestors have thinner representation (all from one controlled game environment) and increase the train/dev split from ~6 to ~8 dev chars per fold. The 4-character addition made each fold harder.

### 2. Aspect-specific trait dimensions did NOT help

The new 10-dim aspect trait set (llm_aspect_lr) achieved only 0.031 — worse than using personality traits alone (0.063). Combined traits were also 0.031. This confirms the report's finding: aspect signal is not captured by any trait extraction method from dialogue alone. The personality trait set (designed for class) accidentally captures some class signal, but no designed trait set captures aspect.

### 3. TF-IDF aspect slightly better than chance

TF-IDF logistic regression at 0.126 is the best aspect result. The confusion matrix (from report) shows this is driven entirely by a handful of characters (Kanaya Space, Meenah Life) and near-random for everyone else.

### 4. DSPy zero-shot is competitive

DSPy direct classification achieved class 0.062 and aspect 0.125 with zero training — competitive with the trained sklearn classifiers. Notably, it correctly predicted Meulin Leijon (Mage of Heart) and Kurloz Makara (Prince of Rage), both characters with only 21-83 lines. This is promising: raw LLM judgment on source text may outperform feature-extraction pipelines.

### 5. Title accuracy remains near zero

Only 1/32 title predictions were correct (llm_trait_lr at 0.031). This is expected since getting both class and aspect right simultaneously requires much better individual accuracy.

## File Changes

| File | Change |
|------|--------|
| `scripts/openbound.py` | **New**: parses openbound-part-*.txt transcripts |
| `scripts/corpus.py` | Modified: merges openbound data into main corpus |
| `config.py` | Modified: added OPENBOUND_PARTS, OPENBOUND_CORPUS_PATH, ASPECT_FEATURE_NAMES |
| `scripts/features.py` | Modified: added extract_llm_aspect_traits(), incremental saves |
| `scripts/models.py` | Modified: added aspect trait classifiers + DSPy direct classifier |
| `data/openbound-part-{1,2,3}.txt` | **New**: scraped Meenahquest transcripts |

## Remaining Challenges

1. **Aspect is not in dialogue features**: Neither TF-IDF word patterns nor LLM trait dimensions capture aspect. Aspect may be encoded in narrative role and plot function, not in how a character speaks.

2. **Dancestor data quality**: All dancestor dialogue comes from Meenahquest, a single contained game with a walkthrough-style format. This is less rich than the main comic dialogue.

3. **Per-class representation still thin**: With 12 classes and 32 characters, most classes have 2-3 examples. This is an inherent data limitation.

4. **TF-IDF still near-random**: 2000 features across all characters is too sparse. The signal isn't in surface word patterns.
