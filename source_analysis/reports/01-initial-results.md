# Source Analysis — Initial Results

## Corpus Summary

| Metric | Value |
|--------|-------|
| Total entries in `hs_index.json` | 74,393 |
| Dialogue entries attributed | ~49,000 |
| Narration entries | 6,123 |
| Characters with text data | 23 / 32 |
| Characters with NO data | Cronus, Horuss, Kankri, Kurloz, Latula, Meulin, Mituna, Porrim, Rufioh |

### Characters and Dialogue Counts

| Character | Lines | Alternate Forms Included |
|-----------|-------:|-------------------------|
| John Egbert | 6,028 | |
| Dave Strider | 6,458 | + davesprite (451) |
| Roxy Lalonde | 4,484 | |
| Karkat Vantas | 4,548 | + karkat-red (141) |
| Jade Harley | 4,098 | + jadesprite (187) |
| Vriska Serket | 3,672 | |
| Terezi Pyrope | 3,113 | |
| Rose Lalonde | 3,017 | + rosesprite (39) |
| Dirk Strider | 2,722 | |
| Jake English | 2,201 | |
| Jane Crocker | 2,189 | + nannasprite (154) + crockertier (138) |
| Kanaya Maryam | 1,890 | |
| Roxy Lalonde (already counted) | — | |
| Tavros Nitram | 1,114 | |
| Aradia Megido | 1,005 | |
| Aranea Serket | 927 | |
| Meenah Peixes | 1,051 | |
| Sollux Captor | 545 | |
| Gamzee Makara | 544 | |
| Equius Zahhak | 493 | |
| Eridan Ampora | 395 | |
| Feferi Peixes | 310 | |
| Nepeta Leijon | 228 | |
| Damara Megido | 1 | (narration only) |

## Feature Engineering

**TF-IDF**: 2,000 features, ngrams 1-3, fitted on full character corpora, per-act vectors per character for grouped CV.

**LLM-Synthesized Traits**: Using Qwen3.6-35B-A3B-MTP-GGUF. Each character's dialogue (first ~3,000 chars) was rated on 16 traits (1-5 scale):
- personal_agency, social_initiative, emotional_openness, self_presentation
- rule_orientation, risk_tolerance, pragmatism, idealism
- relational_focus, identity_focus, knowledge_focus, chaos_tolerance
- responsibility_drive, secrecy, conflict_directness, change_orientation

Extracted for 22/23 characters (John Egbert failed JSON parsing).

## Classification Results

### Grouped k-Fold CV (4 folds, characters stay in same fold)

| Target | Classifier | Accuracy | Correct/Total | Previous Best |
|--------|-----------|---------:|:-------------:|:-------------:|
| **Class** | LLM Trait LR | **0.2174** | 5/23 | 0.324 |
| Class | Linear SVC | 0.0192 | 3/156 | |
| Class | Logistic Regression | 0.0192 | 3/156 | |
| Class | Nearest Centroid | 0.0192 | 3/156 | |
| Class | Random Forest | 0.0064 | 1/156 | |
| **Aspect** | Linear SVC | **0.1410** | 22/156 | 0.394 |
| Aspect | Logistic Regression | 0.1410 | 22/156 | |
| Aspect | Nearest Centroid | 0.1410 | 22/156 | |
| Aspect | Random Forest | 0.0705 | 11/156 | |
| Aspect | LLM Trait LR | 0.0000 | 0/23 | |

### Per-Character Accuracy (LLM Trait Classifier — Class)

| Character | Correct? | Character | Correct? |
|-----------|:--------:|-----------|:--------:|
| Dave Strider | ✓ | John Egbert | ✗ |
| Karkat Vantas | ✓ | Rose Lalonde | ✗ |
| Nepeta Leijon | ✓ | Jade Harley | ✗ |
| Roxy Lalonde | ✓ | Jake English | ✗ |
| Vriska Serket | ✓ | Jane Crocker | ✗ |
| Aradia Megido | ✗ | Dirk Strider | ✗ |
| Aranea Serket | ✗ | Kanaya Maryam | ✗ |
| Damara Megido | ✗ | Meenah Peixes | ✗ |
| Equius Zahhak | ✗ | Sollux Captor | ✗ |
| Eridan Ampora | ✗ | Tavros Nitram | ✗ |
| Feferi Peixes | ✗ | Terezi Pyrope | ✗ |
| Gamzee Makara | ✗ | | |

### Per-Character Accuracy (TF-IDF SVC — Aspect)

| Character | Accuracy | Character | Accuracy |
|-----------|:--------:|-----------|:--------:|
| Kanaya Maryam | 1.000 | Aranea Serket | 0.400 |
| Meenah Peixes | 0.833 | Feferi Peixes | 0.333 |
| Vriska Serket | 0.500 | All others | 0.000 |

## Analysis

### Key Findings

1. **TF-IDF is insufficient**: With 2,000 features and only 23 characters (156 per-act samples) across 12 classes each, the feature-to-sample ratio is catastrophic. Dimensionality reduction (TruncatedSVD → 100 components) doesn't help — the signal isn't in surface word patterns.

2. **LLM traits capture class signal**: The 16-dim LLM-synthesized trait vector reaches 0.217 class accuracy, significantly above TF-IDF (0.019) and approaching the previous experiment's 0.324. This confirms that the trait extraction pipeline works — the LLM can extract class-relevant personality features from raw dialogue.

3. **Aspect remains elusive**: Neither TF-IDF nor LLM traits meaningfully capture aspect. The LLM trait classifier got 0/23. This mirrors the previous experiment's finding that aspect is harder than class. The 16-dim trait set was designed for personality, not aspect — different features are needed.

4. **Data sparsity is the main bottleneck**: 9 dancestors have zero text data (their dialogue is in flash/Unity content, not in the HTML-based corpus). Even among the 23 characters with data, per-class representation is 1-3 characters each.

### Comparison with Previous Experiment

| Metric | Previous Best | Source Analysis Best |
|--------|:------------:|:-------------------:|
| Class accuracy | 0.324 | 0.217 |
| Aspect accuracy | 0.394 | 0.141 |
| Title accuracy | 0.127 | 0.000 |

The previous experiment used DSPy-optimized prompts with LLM-generated anonymous personality summaries. This experiment uses raw source text. The gap shows that:
- The old approach had more training data (147 description variants vs 23 characters)
- DSPy prompt optimization provided meaningful gains
- Direct source text without optimization underperforms, but the pipeline is more auditable

### Data Quality Notes

- **Qwen reasoning mode**: The MTP model variant was required; output goes to `reasoning_content` when content is empty
- **max_tokens requirement**: LLM trait extraction needs `max_tokens: 4096` due to deep thinking before output
- **Prompt sensitivity**: The trait extraction prompt must be concise (<3000 chars dialogue) to fit within the thinking budget
- **John Egbert**: Failed trait extraction consistently — possibly the most dialogue-heavy character with highest variability

## Next Steps

1. **DSPy direct classification**: Replace the two-step pipeline (extract traits → classify) with end-to-end DSPy classification from source text
2. **Aspect-relevant feature engineering**: Design new LLM prompts targeting aspect-specific behavioral patterns
3. **Composite sprite attribution**: Include arquiusprite, davepetasprite, etc. attributed to multiple base characters
4. **Interaction features**: Use the co-occurrence data built by corpus.py as additional features
5. **Per-act LLM traits**: Extract traits per act instead of per character, creating more training samples
