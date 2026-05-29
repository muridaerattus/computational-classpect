# Plan — Discovering Classpect Signal in Source Text

## Goal

Build a **description-to-classpect** system: given a free-text description of any character from any media, predict their Homestuck class and aspect.

The approach is purely data-driven: we **discover** the features that encode class and aspect from the 32 canonical characters' dialogue, without imposing any external classpect theory. The discovered features become **interpretable definitions** that can be applied to arbitrary text.

---

## Architecture

```
dialogue (32 chars) ──→ Phase 1: can embeddings cluster by class/aspect?
                     ──→ Phase 2: which linguistic features carry signal?
                     ──→ Phase 3: definitions per class/aspect
                     ──→ Phase 4: apply definitions to arbitrary descriptions
```

---

## Phase 1: Embedding Cluster Analysis

**Question**: Does class or aspect signal exist in the text at all? If same-class characters don't cluster in semantic space, no feature engineering will work.

**Script**: `scripts/signal_discovery/embeddings.py`

### Method
1. Ping the local LLM server's `/v1/embeddings` endpoint via the installed `openai` package
2. Generate dense embeddings for each character's full text (all dialogue concatenated)
3. Also generate per-act embeddings (for robustness)
4. Compute intra-class vs inter-class cosine similarity for all 12 classes and 12 aspects
5. Generate t-SNE projection plots for visualization

### Output
- `generated/embeddings.json`: embedding vectors + metadata
- `generated/embedding_clusters.json`: intra/inter similarity stats per class/aspect
- `generated/embeddings_tsne_class.png` and `generated/embeddings_tsne_aspect.png`
- Console: summary of whether clustering exists

### Decision Gate
| If intra-class similarity... | Then... |
|------------------------------|---------|
| > inter-class by ≥0.05 | Signal exists → proceed to Phase 2 |
| Between 0.02 and 0.05 | Weak signal → proceed but with lower expectations |
| < inter-class by any amount | No signal in semantics → pivot to Phase 2 features only, skip embedding-based classification |

### Implementation Details
- Use `openai.OpenAI()` client pointed at local server
- Model: same as chat (`Qwen3.6-35B-A3B-MTP-GGUF`) — check if embeddings endpoint supports it. If not, `Qwen3-Embedding-8B-GGUF`
- Fallback: use the chat model with a "summarize the following in 30 words" prompt and embed the summary (last hidden state approximation)
- Normalize embeddings before computing cosine similarity

---

## Phase 2: Linguistic Feature Mining

**Question**: What specific linguistic features differentiate classes and aspects?

**Script**: `scripts/signal_discovery/feature_mining.py`

### Method
Extract ~80 interpretable features per character (full-text and per-act), then run feature selection to find which ones carry class/aspect signal. No priors — cast a wide net and let the data choose.

### Feature Categories

| # | Category | Features | Count |
|---|----------|----------|-------|
| 1 | **Function word ratios** | the, and, of, to, a, in, is, that, it, not, but, with, as, for, on, are, was, been, have, has, at, by, or, from, be, this, which, who, what, will, can, all, more, very | ~34 |
| 2 | **POS tag frequencies** | noun, verb, adj, adv, prep, pron, det, conj ratio per utterance | ~8 |
| 3 | **Pronoun breakdown** | 1sg, 1pl, 2nd, 3rd-m, 3rd-f, 3rd-n, possessive, reflexive | ~8 |
| 4 | **Verb tense markers** | past (was/ed words), present (is/am/are), future (will/gonna/shall) | ~3 |
| 5 | **Negation** | no, not, never, nothing, nobody, none, neither, nor | ~8 |
| 6 | **Modal verbs** | can, could, will, would, shall, should, may, might, must | ~9 |
| 7 | **Punctuation** | !, ?, ..., —— or --, " | ~5 |
| 8 | **Meta-linguistic** | avg sentence length, type-token ratio, hedges (maybe/perhaps/probably), fillers (uh/um/like/well), intensifiers (very/really/so) | ~6 |

### Feature Selection
- For each target (class / aspect):
  - Compute mutual information between each feature and the 12-class label
  - Also run L1-regularized logistic regression (multinomial) and inspect coefficients
  - Report top-20 features per target
  - Group by category to see which categories are most informative

### Cross-Validation
- Same 4-fold grouped CV as existing pipeline
- Train a logistic regression using only the top-K selected features
- Compare accuracy vs full set and vs random features (permutation test)

### Output
- `generated/feature_mining_results.json`:
  - Mutual information scores per feature (class + aspect)
  - L1 regression coefficients per class (what makes a Knight a Knight?)
  - L1 regression coefficients per aspect (what makes Breath different from Blood?)
  - Per-fold accuracy using selected features
- Console: ranked features per category, accuracy comparison

### Key Design Principle
We are NOT asking "what is a Knight?" We are asking "what linguistic features distinguish the Knight-characters from non-Knight characters in the source text?" The features may correspond to known classpect theory or may reveal something new.

---

## Phase 3: Definitions

**Question**: What defines each class/aspect, grounded in source evidence?

**Script**: `scripts/signal_discovery/definitions.py`

### Problem with raw centroid-to-text synthesis

Translating "high 1st-person pronouns, low hedges" into "Knights are assertive protectors" is a **speculative leap**. The linguistic features at best correlate with class — they don't explain *why* a character is a Knight. A Prince might have similar surface features but a completely different narrative role. The synthesis step would be inventing theory, which is exactly what we're trying not to do.

### Approach: Two tracks

#### Track A — Grounded Definitions (mandatory)

Data-only, no synthesis. The "definition" of a class is structured evidence:

```
## {Class}
Canonical characters: {set of characters sharing this class}

Centroid offset (top-10 distinguishing features vs corpus mean):
  {feature}: +{z-score}σ   {feature}: -{z-score}σ

Most representative character: {name closest to centroid in embedding space}
Most distinctive character: {name furthest from other classes' centroids}

Top-3 closest dialogue excerpts (closest to class centroid in embedding space):
  [{character}, act {act}]: "{excerpt}"
  [{character}, act {act}]: "{excerpt}"
  [{character}, act {act}]: "{excerpt}"

Most confused with: {class most often predicted instead of this one}
```

This is the **honest definition**: no interpretation, just the data. A future reader can look at the excerpts and feature offsets and form their own understanding. The Phase 4 classifier can use centroid matching directly.

#### Track B — Abductive Inference (exploratory, optional)

Give the LLM Track A's output plus the full dialogue of the most representative character, and ask it to hypothesize a unifying narrative role for the class. The key constraint: the output must **cite evidence** and is explicitly marked as **speculative**.

**Prompt structure**:
```
Three characters — {list} — share the class "{class}".
Here are their distinguishing linguistic features compared to non-{class} characters:
{feature z-scores}

Here is the most representative {class} character's full dialogue:
{full text}

Given that these characters share a class but differ in aspect,
what narrative role might unify them? What do they have in common
in terms of their position in the story, their function, their arc?
Cite specific dialogue that supports your hypothesis.
This is speculative — label uncertain inferences as such.
```

**Output format**:
```
## {class} — Abductive Hypothesis
Evidence:
  - "{quote}" ({character}) — [specific linguistic or narrative observation]
  - "{quote}" ({character}) — [specific linguistic or narrative observation]
Hypothesis: [tentative synthesis, marked as speculative]
Confidence: {low/medium/high} — [justification for confidence level]
```

### Output
- `generated/class_definitions.json` — Track A (structured evidence per class)
- `generated/aspect_definitions.json` — Track A (structured evidence per aspect)
- `generated/class_abductions.json` — Track B (speculative hypotheses, if run)
- `generated/aspect_abductions.json` — Track B (speculative hypotheses, if run)
- Console: full definitions for review

### Phase 4 implications

The Phase 4 description classifier **does not need natural-language definitions**. It uses Track A centroids directly (embedding + linguistic feature similarity). Track B definitions are for human consumption / interpretability, and can optionally be included in the DSPy prompt as supplemental context.

---

## Phase 4: Description Classifier

**Question**: Given a free-text description of a character from any media, what class and aspect are they?

**Script**: `scripts/signal_discovery/predict_description.py`

### Method — Two Paths

#### Path A — Embedding + Feature Centroid Matching (recommended)
1. Generate dense embedding for the description text (same model as Phase 1)
2. Extract the same ~80 linguistic features from the description
3. Compute cosine similarity against each class/aspect's **Track A centroid** (embedding + features)
4. Return top-3 class/aspect predictions with similarity scores
5. No natural-language definitions needed — purely geometric matching
6. Works well because the description doesn't need to be dialogue; embedding captures thematic similarity

#### Path B — LLM Few-Shot with Source Excerpts
1. Use direct few-shot classification: for each class, include 1-2 representative dialogue excerpts (from Track A) in the prompt
2. Input: 1-3 sentence character description
3. DSPy `Predict` with signature: `description → class, aspect, reasoning`
4. Handles short descriptions and can optionally reference Track B abductive hypotheses
5. The source excerpts ground the LLM in actual data rather than synthetic definitions

### Evaluation
- **Leave-one-character-out CV**: For each of the 32 characters:
  1. Hold out the character entirely (no dialogue of theirs in the centroid/excerpt pool)
  2. Recompute centroids from the remaining 31 characters
  3. Generate a description from the held-out character's own linguistic centroid
  4. Run both Path A and Path B
  5. Measure class/aspect accuracy
- This tests generalization: can the system classify a character it has never seen?

### Output
- `generated/description_predictions.json`: all predictions + reasoning
- Console: accuracy summary

---

## Files to Create / Modify

| File | Status | Purpose |
|------|--------|---------|
| `scripts/signal_discovery/embeddings.py` | **New** | Phase 1: embedding cluster analysis |
| `scripts/signal_discovery/feature_mining.py` | **New** | Phase 2: linguistic feature extraction + selection |
| `scripts/signal_discovery/definitions.py` | **New** | Phase 3: prototype definitions |
| `scripts/signal_discovery/predict_description.py` | **New** | Phase 4: description classifier |
| `config.py` | Minor | Add embedding model name, feature mining paths |
| `reports/03-plan-signal-discovery.md` | **This file** | Plan documentation |
| `reports/signal_discovery/01-embedding-clusters.md` | Future | Phase 1 results |
| `reports/signal_discovery/02-feature-mining.md` | Future | Phase 2 results |
| `reports/signal_discovery/03-definitions.md` | Future | Phase 3 definitions |
| `reports/signal_discovery/04-description-classifier.md` | Future | Phase 4 results |

---

## Execution Order

1. Phase 1 first (quick: ~5 minutes for 32 embeddings + analysis)
2. Phase 2 second (fast: no LLM calls, pure text processing)
3. Phase 3 third (synthesis from Phase 2 output)
4. Phase 4 last (depends on Phase 3 definitions)

Each phase produces a report and a decision gate for the next.
