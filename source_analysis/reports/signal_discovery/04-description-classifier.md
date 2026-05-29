# Phase 4 — Description Classifier

## Question

Given a free-text linguistic profile of a character, can class and aspect be predicted using the Phase 3 definitions?

## Method

- **Test setup**: Leave-one-character-out cross-validation across all 32 canonical characters
- **Input**: Each held-out character's linguistic profile (66 features from Phase 2, expressed as "above/below average" statements)
- **Reference**: Phase 3 centroid definitions and few-shot examples (1 canonical character per class) from the 31 training characters
- **Classifier**: DSPy `dspy.LM` on the local Qwen3.6-35B-A3B-MTP-GGUF model
- **Prompt**: "Given a character's linguistic profile, predict their Homestuck class and aspect" + reference characters + profile

## Results

| Target | Accuracy | Correct/Total | Random Baseline |
|--------|:--------:|:-------------:|:---------------:|
| Class | **0.125** | 4/32 | 0.083 |
| Aspect | **0.031** | 1/32 | 0.083 |
| Title | **0.000** | 0/32 | 0.007 |

### Predictions by Character

| Character | Expected | Predicted | Result |
|-----------|----------|-----------|:------:|
| Dirk Strider | Prince of Heart | Prince of Hope | class ✓ |
| Eridan Ampora | Prince of Hope | Prince of Heart | class ✓ |
| Latula Pyrope | Knight of Mind | Knight of Time | class ✓ |
| Terezi Pyrope | Seer of Mind | Seer of Blood | class ✓ |
| Karkat Vantas | Knight of Blood | Seer of Blood | aspect ✓ |

All other predictions incorrect. The LLM shows strong biases toward Seer/Blood (10/32), Knight/Time (7/32), and Prince/Heart (8/32).

## Analysis

1. **LLM bias dominates**: The model defaults to a small set of class/aspect pairs regardless of input. The linguistic features from Phase 2 provide insufficient signal to shift it away from these priors.

2. **The feature descriptions are too weak**: "Above average in freq_which" and "Below average in freq_it" are abstract and noisy. The LLM cannot reliably map these to class/aspect concepts.

3. **The definitions don't help**: Phase 3 centroids showed all classes are cos_sim 0.997-1.000. The few-shot examples in the prompt are essentially indistinguishable in feature space, giving the LLM no discriminative reference.

4. **The 0.125 class accuracy matches Phase 2 CV**: The DSPy result (0.125) is identical to the logistic regression CV on top-20 features (0.125). This confirms the signal ceiling is real — not a modeling issue.

## Conclusion

**The description-to-classpect pipeline does not work with the current approach.** The signal is too weak at every stage:

| Phase | Finding |
|-------|---------|
| Phase 1: Embeddings | No clustering (gap -0.018) |
| Phase 2: Features | Weak signal (class CV 0.125, aspect CV 0.031) |
| Phase 3: Definitions | All centroids nearly identical |
| Phase 4: Classifier | Near-random performance |

The problem is fundamental: **class and aspect are not encoded in surface linguistic features of dialogue**. The signal, if it exists, requires a different data modality — narrative structure, interaction graphs, or plot function.

## File Output

- `generated/description_predictions.json`: per-character predictions with raw LLM responses
