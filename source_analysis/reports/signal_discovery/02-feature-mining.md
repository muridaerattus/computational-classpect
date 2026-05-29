# Phase 2 — Linguistic Feature Mining

## Question

Which specific linguistic features carry class and aspect signal across the 32 canonical characters?

## Method

- **Text preprocessing**: Applied leet quirk reversal before feature extraction (4→a, 1→i, 3→e, 8→b, 2→i). Characters like Terezi write "1" instead of "I" — without correcting this, pronoun counts are systematically wrong. Quirks are **only** used for correction, not as features.
- **Features**: 66 interpretable per-character features from function word frequencies (34), pronoun ratios (6), tense markers (3), negation rate, modal verbs (10), punctuation rates (5), and meta-linguistic features (hedges, fillers, intensifiers, sentence length, TTR, capital ratio)
- **Selection**: Mutual information between each feature and the 12-class/12-aspect label
- **CV**: 4-fold grouped (character-level), top-20 features via logistic regression

## Results

### Top Features for Class

| Feature | MI Score | Interpretation |
|---------|:--------:|----------------|
| `freq_which` | **0.365** | Relative clause use — complex subordination |
| `freq_this` | **0.337** | Deixis — pointing to nearby referents |
| `freq_on` | 0.270 | Prepositional phrase density |
| `freq_or` | 0.222 | Disjunction — offering alternatives |
| `freq_has` | 0.221 | Present perfect / possession |
| `modal_might` | 0.208 | Epistemic possibility |
| `freq_was` | 0.185 | Past tense copula |
| `freq_as` | 0.182 | Comparative / subordination |
| `pron_first_pl` | 0.149 | "we/us/our" — inclusive group reference |
| `freq_all` | 0.114 | Universal quantifier |

### Top Features for Aspect

| Feature | MI Score | Interpretation |
|---------|:--------:|----------------|
| `pron_third_n` | **0.321** | "it/its/itself" — impersonal reference |
| `freq_it` | **0.285** | Impersonal/abstract reference |
| `pron_first_sg` | **0.256** | Self-reference ("I/me/my") — corrected for leet |
| `intensifier_rate` | **0.253** | "very/really/so/extremely" |
| `freq_to` | 0.204 | Infinitive marker / direction preposition |
| `freq_or` | 0.187 | Disjunction |
| `freq_have` | 0.163 | Possession/experience verb |
| `pron_third_m` | 0.156 | "he/him/his/himself" |
| `freq_but` | 0.133 | Contrastive conjunction |
| `freq_at` | 0.116 | Location/time preposition |

### Cross-Validation Accuracy

| Target | Top-20 Features CV | Random Baseline |
|--------|:------------------:|:---------------:|
| Class | **0.125** | 0.083 |
| Aspect | **0.031** | 0.083 |

**Note**: The leet correction (de-quirking) removed an artifact: before correction, `pron_first_sg` had MI=0.53 (inflated by Terezi/Latula/Mituna having near-zero "i" counts). After correction, actual self-reference signal is MI=0.26. This is more honest but weaker.

### Per-Class and Per-Aspect Centroid Analysis

View the full structured definitions at `generated/class_definitions.json` and `generated/aspect_definitions.json`.

#### Example: Knight

```
Canonical characters: Dave Strider, Latula Pyrope, Karkat Vantas
Above-average: freq_or (+1.3σ), pron_first_pl (+1.0σ), freq_this (+0.8σ)
Below-average: freq_was (-1.1σ), freq_in (-0.8σ), freq_and (-0.7σ)
Most similar to: Prince, Heir, Thief
Most dissimilar from: Seer, Sylph, Bard
```

#### Example: Time

```
Canonical characters: Dave Strider, Aradia Megido, Damara Megido
Above-average: freq_very (+1.5σ), pron_third_n (+1.1σ), pron_second (+1.0σ)
Below-average: freq_it (-1.0σ), freq_to (-0.8σ), freq_have (-0.8σ)
Most similar to: Void, Space, Life
Most dissimilar from: Doom, Blood, Breath
```

## Key Findings

1. **Class signal is weak but measurable**: Top features (MI 0.2-0.37) relate to sentence complexity — characters in active/assertive classes (Knight, Prince) use more complex syntax than passive classes (Seer, Sylph). The gap is real but small.

2. **Aspect signal is near-random**: CV accuracy of 0.031 is below random (0.083). The top features (pron_third_n, freq_it, pron_first_sg) reflect individual character voice, not aspect-consistent patterns. Aspect may genuinely not be encoded in dialogue form.

3. **The leet correction was critical**: Pre-correction, `pron_first_sg` appeared to be the strongest feature (MI=0.53) — but this was an artifact. Terezi writes "1" for "I", so her first-person pronoun count was near zero, creating a spurious separation. After correction, the real self-reference signal is MI=0.26.

4. **Sentence complexity** (measured by `freq_which`, `freq_this`, subordination markers) is the strongest class signal. Characters who use more subordinate clauses tend toward Seer/Knight; those who use simpler syntax tend toward Bard/Page. This is consistent with the characters' speech registers but may not reflect class essence.

5. **No single feature or small set explains aspect**. Even the strongest features (MI 0.25-0.32) fail in CV. Aspect signal, if it exists in text, requires either a different feature space or more data per character.

## Comparison with Phase 1

| Approach | Class Signal | Aspect Signal |
|----------|:-----------:|:-------------:|
| Dense embeddings (Phase 1) | None (gap -0.018) | None (gap -0.014) |
| Linguistic features (Phase 2) | Weak (MI up to 0.37, CV 0.125) | None (CV 0.031) |

Neither approach finds usable class or aspect signal. The definitions in Phase 3 will capture what little exists — honest, data-grounded, and acknowledged as weak.

## Conclusion

1. **Class has weak signal** in function word patterns (sentence complexity, subordination, deixis). Top features reach MI 0.37 and CV 0.125 — better than random but not useful for prediction.

2. **Aspect has no signal** in surface linguistic features. The top feature (`pron_third_n` MI=0.32) fails in CV (0.031 below random). Aspect, if it exists as a textual property, requires a fundamentally different analytic approach.

3. **Quirks are for correction, not prediction**. The leet reversal fixed pronoun counts for leetspeak characters (Terezi, Latula, Mituna, Vriska). Quirks encode character identity, not class or aspect, and should not be used as features.

4. **Limitation acknowledged**: 66 features across 32 characters, with 12 classes each having 2-3 members, is extremely thin. The lack of signal may be a data problem, not necessarily evidence that classpect doesn't exist in text.

## Next Steps

Proceed to Phase 3 (definitions) to produce data-grounded per-class and per-aspect evidence. The definitions will be honest about what signal exists (very little) and what doesn't. Phase 4 will attempt to apply these definitions to arbitrary character descriptions.
