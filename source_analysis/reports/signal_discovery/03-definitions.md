# Phase 3 — Data-Grounded Definitions

## Question

What does each class and aspect look like in terms of measurable linguistic features, grounded in source evidence?

## Method

- Used the 66 feature vectors from Phase 2 (de-quirked text) across all 32 characters
- For each class and aspect: computed centroid z-scores against corpus mean, identified most/least representative members, measured inter-class cosine similarity
- **No narrative interpretation** — these are purely data observations

## Class Summaries

### Knight (Dave Strider, Karkat Vantas, Latula Pyrope)

| Feature | Offset | Direction |
|---------|:------:|:---------:|
| `filler_rate` | +1.3σ | HIGH — filler words (well, like, actually) |
| `freq_or` | +1.0σ | HIGH — disjunction, offering alternatives |
| `modal_should` | +0.8σ | HIGH — obligation/advice |
| `freq_which` | -0.04σ | LOW — simple syntax |

Most representative: Karkat Vantas. Knights use more fillers and disjunction ("or"), fewer complex subordinate clauses. Their speech is conversational and directive.

### Page (Horuss Zahhak, Jake English, Tavros Nitram)

| Feature | Offset | Direction |
|---------|:------:|:---------:|
| `hedge_rate` | +1.0σ | HIGH — hedging (maybe, perhaps, probably) |
| `pron_first_sg` | +1.0σ | HIGH — self-reference |
| `modal_could` | +1.0σ | HIGH — possibility |

Pages hedge, self-reference, and express possibility. Their language is tentative and self-focused.

### Seer (Kankri Vantas, Rose Lalonde, Terezi Pyrope)

| Feature | Offset | Direction |
|---------|:------:|:---------:|
| `avg_sentence_len` | +1.3σ | HIGH — long sentences |
| `freq_which` | +1.2σ | HIGH — subordinate clauses |
| `punct_quote` | +1.2σ | HIGH — quoted speech |

Seers use the most complex syntax (long sentences, subordination). They explain rather than assert.

### Prince (Dirk Strider, Eridan Ampora, Kurloz Makara)

| Feature | Offset | Direction |
|---------|:------:|:---------:|
| `pron_third_f` | +1.7σ | HIGH — she/her |
| `modal_shall` | +1.6σ | HIGH — archaic/dramatic shall |
| `freq_by` | +1.6σ | HIGH — agency preposition "by" |
| `modal_must` | +1.4σ | HIGH — obligation/necessity |

Princes use an archaic-epic register (shall, by-constructions, third-person female reference). Their language frames events as determined by external forces.

### Witch (Damara Megido, Feferi Peixes, Jade Harley)

| Feature | Offset | Direction |
|---------|:------:|:---------:|
| `freq_can` | +1.7σ | HIGH — ability/possibility |
| `freq_not` | +1.5σ | HIGH — negation |
| `pron_second` | +1.3σ | HIGH — you/your |
| `negation_rate` | +1.3σ | HIGH — negation overall |

Witches use ability modals and negation directed at others (you). Their language is oriented toward what someone can and cannot do.

## Aspect Summaries

### Time (Aradia Megido, Damara Megido, Dave Strider)

| Feature | Offset | Direction |
|---------|:------:|:---------:|
| `freq_can` | +1.6σ | HIGH — ability/possibility |
| `negation_rate` | +1.5σ | HIGH — negation |
| `freq_not` | +1.3σ | HIGH — "not" |

Time-aspect characters use more negation and ability modality — language of constraints and possibilities.

### Blood (Kankri Vantas, Karkat Vantas)

| Feature | Offset | Direction |
|---------|:------:|:---------:|
| `avg_sentence_len` | +2.3σ | HIGH — very long sentences |
| `punct_quote` | +1.9σ | HIGH — quoted speech |
| `freq_which` | +1.8σ | HIGH — complex syntax |
| `freq_and` | +1.4σ | HIGH — coordination |

Blood is defined by verbose, complex, quoted speech — driven by Kankri (lectures) and Karkat (rants). This may reflect narrative function (being the link/explainer) or may just be these two characters.

### Mind (Latula Pyrope, Terezi Pyrope)

| Feature | Offset | Direction |
|---------|:------:|:---------:|
| `punct_exclaim` | +1.7σ | HIGH — exclamation |
| `punct_question` | +1.3σ | HIGH — questions |
| `pron_third_n` | +1.1σ | HIGH — "it" / impersonal |
| `pron_second` | +1.0σ | HIGH — "you" |
| `hedge_rate` | -0.05σ | LOW — little hedging |

Mind characters use many questions/exclamations, talk about "it" and "you", and hedge rarely. Their language is interrogative, emphatic, and direct.

### Rage (Gamzee Makara, Kurloz Makara)

| Feature | Offset | Direction |
|---------|:------:|:---------:|
| `freq_at` | +3.2σ | VERY HIGH — location preposition |
| `modal_shall` | +2.6σ | VERY HIGH — archaic shall |
| `freq_by` | +2.2σ | VERY HIGH — agency preposition |

Rage has the most extreme feature deviation (+3.2σ for `freq_at`), but this is entirely driven by Gamzee's unique speech patterns (only two members). Not generalizable.

## Cross-Validation of Definitions

All inter-class and inter-aspect cosine similarities are **0.997-1.000** — centroids are nearly identical. This is the key finding: **class and aspect labels do not carve up the feature space into distinguishable regions.**

The definitions above capture true but tiny deviations from the corpus mean. They describe "the ways the 2-3 characters in this class happen to differ from average" rather than "the linguistic signature of this class."

## File Outputs

- `generated/class_definitions.json`: per-class centroids, z-scores, representatives, confusion matrix
- `generated/aspect_definitions.json`: per-aspect centroids, z-scores, representatives, confusion matrix

## Conclusion

The definitions are honest about their limitations:
- **Class centroids** show small, real differences in sentence complexity, hedging, and modality
- **Aspect centroids** are even weaker — driven more by individual character voice than aspect-consistent patterns
- **No definition generalizes well** — each describes its 2-3 specific members more than the class/aspect as a concept

Proceed to Phase 4 to test whether these weak definitions can still be useful for description-based classification.
