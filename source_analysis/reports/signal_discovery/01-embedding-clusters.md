# Phase 1 — Embedding Cluster Analysis

## Question

Does class or aspect signal exist in the semantic content of character dialogue?

## Method

- **Model**: Qwen3-Embedding-8B-GGUF (4096-dim) via local LLM server
- **Input**: First 12,000 characters of each character's full dialogue (server token limit)
- **Characters**: All 32 canonical characters
- **Analysis**: Intra-class vs inter-class cosine similarity; t-SNE projection

## Results

### Class Signal

| Metric | Value |
|--------|-------|
| Mean intra-class similarity | 0.5799 |
| Mean inter-class similarity | 0.5976 |
| **Gap** | **-0.0177** |

### Aspect Signal

| Metric | Value |
|--------|-------|
| Mean intra-aspect similarity | 0.5833 |
| Mean inter-aspect similarity | 0.5974 |
| **Gap** | **-0.0141** |

### Per-Class and Per-Aspect Breakdown

| Class | Gap | n | Aspect | Gap | n |
|-------|:---:|:-:|--------|:---:|:-:|
| Maid | **+0.0424** | 3 | Mind | **+0.0437** | 2 |
| Thief | +0.0313 | 2 | Rage | +0.0349 | 2 |
| Knight | +0.0193 | 3 | Life | +0.0098 | 3 |
| Page | +0.0113 | 3 | Breath | +0.0001 | 3 |
| Rogue | -0.0116 | 3 | Hope | -0.0001 | 3 |
| Mage | -0.0133 | 2 | Space | -0.0094 | 3 |
| Bard | -0.0258 | 2 | Void | -0.0115 | 3 |
| Sylph | -0.0335 | 2 | Doom | -0.0136 | 2 |
| Witch | -0.0386 | 3 | Blood | -0.0264 | 2 |
| Heir | -0.0429 | 3 | Heart | -0.0301 | 3 |
| Seer | -0.0580 | 3 | Light | -0.0443 | 3 |
| Prince | -0.0598 | 3 | Time | -0.0617 | 3 |

## Decision Gate Outcome

| Condition | Result |
|-----------|--------|
| Gap > +0.05? | **No** |
| Gap between +0.02 and +0.05? | **No** (overall gap is negative) |
| Gap < 0? | **Yes** |

**Conclusion**: No class or aspect signal detected in the embedding space. Proceed to Phase 2 (linguistic feature mining) but skip embedding-based classification in Phase 4.

## Interpretation

1. **High baseline similarity (~0.59)**: All 32 characters share Homestuck dialogue conventions — pesterchum, meme references, narrative register, shared vocabulary. This creates a high "background" similarity that overwhelms any class/aspect signal.

2. **Small positive gaps in 3/12 classes and 3/12 aspects** are likely noise given n=2-3 per group. For context, with 2 items per class, a positive gap can arise from any spurious similarity between those two specific characters unrelated to their shared class.

3. **Possible signal in Maid (+0.0424)**: Characters who are Maids (Aradia, Jane, Porrim) may genuinely share linguistic features — all three are service-oriented characters from different groups. This is the strongest candidate for real signal, but still barely above noise.

4. **Limitation**: The 12,000-char truncation means characters with shorter dialogue (Kurloz: 1,167 chars) retain proportionally more of their voice than characters with long dialogue (Dave: 291,489 chars → only 4% retained). This could distort the embedding by underrepresenting the later-arc content of long-running characters.

5. **Implication for classpect theory**: If class and aspect are narrative functions (plot roles, relationship dynamics), they may simply not be encoded in semantic content of dialogue. They would require structural features of the story — who interacts with whom, when they act vs react, what outcomes follow their decisions.
