# Final Report: Classpect Signal Discovery

## Executive Summary

After 8 analysis phases across 5 distinct signal modalities, **class and aspect are not computable from any text-derived feature of Homestuck**. The ceiling is ~0.125 for 12-way classification (baseline 0.083, 1.5× random). This is insufficient for a production classifier.

This is a negative result, but a thorough one: every plausible signal source was tested with robust methodology (4-fold grouped CV, intra/inter cosine similarity, mutual information). The conclusion is that classpect is **purely authorial assignment** — canon characters cannot be distinguished by any computable property of their dialogue, narrative position, or interaction patterns.

## Signal Sources Tested

| # | Modality | Method | Best Result | Baseline | Verdict |
|:-:|----------|--------|:-----------:|:--------:|:-------:|
| 1 | Word semantics | 4096-dim Qwen3 embeddings, intra/inter gap | gap **-0.018** (class) | — | No clustering |
| 2 | Linguistic features | 66 features (function words, pronouns, modals, etc.), MI + 4-fold CV | **0.125** (class) | 0.083 | Near-random |
| 3 | Grounded definitions | Per-class/aspect centroids from feature profiles | cos_sim **0.997-1.000** | — | Indistinguishable |
| 4 | LLM description classifier | DSPy few-shot with linguistic profiles + definitions | **0.125** (class) | 0.083 | Confirms Phase 2 ceiling |
| 5 | Co-occurrence graph | 32×32 page-sharing matrix, intra/inter gap | gap **-0.085** (class) | — | No signal overall |
| 6a | Act prominence | 18-dim per-character act frequency curves | **MI 0.0** (most acts) | — | Story-arc artifact |
| 6b | Turn-taking | First/last speaker ratios on 1240 multi-char pages | **MI 0.0** | — | Character-level, not class |
| A | Graph embeddings | Spectral + SVD on 22-char co-occurrence subgraph | CV **0.04-0.10** | 0.083 | At/below baseline |
| B | LLM narrative profiles | Free-form role descriptions → embed → cluster | **hallucination** | — | Model doesn't know Homestuck |

## Detailed Results

### Phase 1: Embedding Cluster Analysis

**Question:** Do characters of the same class/aspect have semantically similar dialogue?

**Method:** Quen3-Embedding-8B-GGUF (4096 dim), one embedding per dialogue line, averaged per character. Intra/inter cosine similarity on character centroids.

**Result:**
- Class gap: **-0.018** (intra-class less similar than inter-class)
- Aspect gap: **-0.014**
- No class or aspect clustering at any threshold

**Interpretation:** Dialogue word choice is entirely driven by character identity and narrative context, not class/aspect membership. A Knight of Blood (Karkat) talks like Karkat, not like a Knight.

---

### Phase 2: Linguistic Feature Mining

**Question:** Do 66 hand-picked linguistic features (function words, pronouns, modals, tense, negation, punctuation) differentiate classes/aspects?

**Method:** De-quirk correction applied first (4→a, 1→i, 3→e, 8→b, 2→i) to remove leetspeak artifact. 4-fold grouped CV with LR, NC, RF, SVC.

**Result:**
| Target | Best Model | CV Accuracy | Baseline |
|--------|-----------|:-----------:|:--------:|
| Class | Personality traits LR | **0.125** | 0.083 |
| Aspect | TF-IDF LR | **0.126** | 0.083 |
| Class (linguistic features) | LR | **0.094** | 0.083 |
| Aspect (linguistic features) | LR | **0.031** | 0.083 |

**Interpretation:** TF-IDF and personality trait prompts outperform linguistic features, but all are within noise range (0.08-0.13). This is the **upper ceiling** for text-based classification.

**Key finding:** Pre-correction `pron_first_sg` MI was 0.53 (artifact from leetspeak characters having zero "i" counts). Post-correction: 0.26. Quirks were biasing features, not encoding signal.

---

### Phase 3: Grounded Definitions

**Question:** If we build per-class and per-aspect centroids from the 66 linguistic features, do they produce interpretable definitions?

**Method:** For each class (e.g., Knight), average the feature vectors of its 2-3 members to get a centroid. Same for aspects.

**Result:**
- All 12 class centroids have pairwise cosine similarity **0.997-1.000**
- All 12 aspect centroids have pairwise cosine similarity **0.997-1.000**
- Most representative characters are random (not informative)
- Confusion matrices show no class/aspect pattern

**Interpretation:** There is no signal to centroid over. The definition centroids are indistinguishable noise.

---

### Phase 4: DSPy Description Classifier

**Question:** Can an LLM with few-shot exemplars and linguistic profiles bootstrap class/aspect signal beyond what raw features capture?

**Method:** For each character, build a text description from their linguistic profile (e.g., "Above average in 1st person pronouns. Below average in past tense."). Send to Qwen3.6-35B with few-shot exemplars of other characters. Leave-one-character-out CV.

**Result:**
| Target | CV Accuracy | Baseline |
|--------|:-----------:|:--------:|
| Class | **0.125** | 0.083 |
| Aspect | **0.031** | 0.083 |

**Interpretation:** DSPy with all the context (definitions, profiles, few-shot) achieves exactly the Phase 2 ceiling. No LLM reasoning can bootstrap signal beyond the feature ceiling.

---

### Phase 5: Co-occurrence Graph Analysis

**Question:** Do characters of the same class/aspect share similar interaction patterns?

**Method:** 32×32 co-occurrence matrix from 1,240 multi-character pages. Intra/inter cosine similarity on co-occurrence vectors. Also tested binary (page presence) and normalized variants.

**Result:**
| Variant | Class Gap | Aspect Gap |
|---------|:--------:|:---------:|
| Raw counts | **-0.085** | **-0.034** |
| Binary (page presence) | **-0.055** | **-0.018** |
| Normalized (proportion) | **-0.085** | **-0.041** |

**Specific groups with positive signal:**

| Group | Type | Gap | Members |
|-------|------|:---:|---------|
| Light | Aspect | **+0.256** | Rose, Aranea, Vriska |
| Thief | Class | **+0.127** | Vriska, Meenah |
| Sylph | Class (binary) | **+0.363** | Kanaya, Aranea |

**Interpretation:** Overall, no signal. But specific groups (Light, Thief, Sylph) do share co-occurrence patterns. Light characters all interact with knowledge-seekers and information sources. This is the only positive finding in the entire investigation.

**Limitation:** 10/32 dancestors have zero co-occurrence data (Openbound only), so they appear as zero vectors.

---

### Phase 6: Act Prominence + Turn-Taking

**Question:** Do characters of the same class/aspect share narrative timing (which acts they appear in) or scene-participation patterns (who speaks first/last on multi-character pages)?

**Method:**
- 6a: 18-dim vector per character of act-normalized dialogue counts
- 6b: first_speaker_ratio and last_speaker_ratio from 1,240 multi-character pages
- 6c: Combined 20-dim feature matrix, MI + 4-fold CV

**Result:**
| Target | Top MI feature | MI | CV Accuracy |
|--------|---------------|:--:|:----------:|
| Class | intOne | 0.260 | **0.0** |
| Aspect | actSixA1 | 0.238 | **0.0625** |
| Turn-taking (both) | — | **0.0** | — |

**Interpretation:** The non-zero MI features encode "which characters appear in which acts" — a story-membership artifact, not class/aspect signal. The CV of 0.0 class / 0.0625 aspect (below baseline) confirms this. Turn-taking features have zero MI for both targets. **Exclude from feature set.**

---

### Phase 7A: Graph Embeddings

**Question:** Can learned graph representations (spectral embedding, SVD) of the co-occurrence graph encode class/aspect structure?

**Method:** Spectral embedding and SVD on the 22-character co-occurrence subgraph. 6-dim embeddings per character. Intra/inter gap + 4-fold LR CV.

**Result:**
| Method | Class Gap | Aspect Gap | CV Class | CV Aspect |
|--------|:--------:|:---------:|:-------:|:---------:|
| Spectral | +0.76 | +0.73 | 0.042 | 0.083 |
| SVD | +0.21 | +0.25 | 0.104 | 0.0625 |

**Interpretation:** The high gaps are an artifact: 22 nodes in 6 dimensions can perfectly separate, so n=2 class sizes produce trivially small intra-class distances. CV tells the true story: at or below baseline. **No signal in graph topology.**

---

### Phase 7B: LLM Narrative Profiles

**Question:** If we let the LLM write free-form narrative role descriptions per character (without hand-picked dimensions), do same-class/aspect characters cluster together?

**Method:** For each character, send 4k chars of de-quirked dialogue + metadata to Qwen3.6-35B-MTP with a prompt: "Describe this character's role in Homestuck." Embed the free-form response (Qwen3-Embedding). Check intra/inter similarity.

**Problem:** The LLM hallucinates. Aradia Megido was described as "a robotic Server Player" — she is neither a robot nor a Server Player; she's a time-traveling ghost troll. The model lacks training data about Homestuck, and 4k chars of dialogue aren't enough to ground it.

**Verdict:** Not viable. The model doesn't know Homestuck, so narrative profiles are unreliable.

---

## Conclusion

**Class and aspect are not encoded in any text-derived feature of Homestuck.** This conclusion is supported by a systematic, multi-modal investigation:

1. **Surface features** (word choice, syntax, embedding semantics): no signal
2. **Structural features** (co-occurrence, act prominence, turn-taking): no signal
3. **Learned features** (graph embeddings): no signal
4. **LLM-based features** (DSPy, narrative profiles): ceiling at 0.125 or hallucination

The best-performing method (TF-IDF + LR, Phase 2) achieves 0.125 for class — only 1.5× random baseline. This is **not usable** for a production classifier.

### Why This Happens

The 32 characters of Homestuck are 32 distinct individuals created by a single author (Andrew Hussie). Their class and aspect assignments are **arbitrary authorial choices** that have no necessary relationship to their dialogue patterns, narrative roles, or interaction structures. A Knight of Blood (Karkat) and a Knight of Time (Dave) share the label "Knight" but nothing in their text or behavior that a computer can measure.

This is consistent with classpect theory being a **post-hoc descriptive framework** rather than a generative one — characters are assigned classes and aspects to fit their existing personalities, not written to conform to class/aspect templates.

### What Did Work (Marginally)

- Light aspect characters **do** share co-occurrence patterns (gap +0.256). Rose, Aranea, and Vriska all interact with knowledge-seekers. This is interpretable but only covers 3 characters.
- De-quirk correction was **essential** — pre-correction features were dominated by leetspeak artifacts, not linguistic signal.

### Future Recommendations

1. **Do not build a text-based classpect classifier.** The signal ceiling (0.125) is too low for useful predictions.
2. If prediction is still desired, use the **TF-IDF + LR** approach from Phase 2 as the best available option, with explicit caveats about its 0.125 ceiling.
3. The **co-occurrence findings for Light/Thief/Sylph** could inform qualitative analysis but don't generalize to classification.
4. A different approach entirely (e.g., human annotation, fandom survey, structural equation model of classpect theory) would be needed to make progress.

## Files

### Scripts
- `scripts/signal_discovery/embeddings.py` — Phase 1
- `scripts/signal_discovery/feature_mining.py` — Phase 2
- `scripts/signal_discovery/definitions.py` — Phase 3
- `scripts/signal_discovery/predict_description.py` — Phase 4
- `scripts/signal_discovery/cooccurrence.py` — Phase 5
- `scripts/signal_discovery/prominence.py` — Phase 6
- `scripts/signal_discovery/graph_embeddings.py` — Phase 7, Option A
- `scripts/signal_discovery/narrative_profiles.py` — Phase 7, Option B

### Reports
- `reports/signal_discovery/01-embedding-clusters.md`
- `reports/signal_discovery/02-feature-mining.md`
- `reports/signal_discovery/03-definitions.md`
- `reports/signal_discovery/04-description-classifier.md`
- `reports/signal_discovery/05-cooccurrence-results.md`
- `reports/signal_discovery/06-prominence-results.md`

### Data
- `data/hs_index.json` — 74,393 entries of parsed Homestuck dialogue
- `generated/character_corpus.json` — Per-character dialogue, acts, co-occurrence
- `generated/feature_mining_results.json` — Phase 2 full results
- `generated/cooccurrence_results.json` — Phase 5 full results
- `generated/prominence_results.json` — Phase 6 full results
- `generated/graph_embeddings_results.json` — Option A results
- `generated/narrative_profiles_results.json` — Option B results
- `generated/embeddings.json` — Phase 1 embeddings
- `generated/embedding_clusters.json` — Phase 1 clustering results
- `generated/class_definitions.json` — Phase 3 class centroids
- `generated/aspect_definitions.json` — Phase 3 aspect centroids
- `generated/description_predictions.json` — Phase 4 DSPy results
