# Phase 6: Act Prominence + Turn-Taking

**Question:** Do characters of the same class/aspect share structural narrative patterns — when they appear in the story and who speaks first/last on multi-character pages?

## Method

**6a — Act Prominence:** 18-dim vector per character (one dimension per Homestuck act). Each dimension = character's dialogue entries in that act ÷ total dialogue entries in that act (normalized for act length). Captures *when* in the story a character is most prominent.

**6b — Turn-Taking:** From 1,240 multi-character pages, computed per character:
- `first_speaker_ratio` = proportion of pages where this character speaks first
- `last_speaker_ratio` = proportion of pages where this character speaks last

**6c — Combined Analysis:** 20-dim feature matrix (18 acts + 2 turn-taking), evaluated via mutual information and 4-fold grouped CV on LR.

## Results

### Act Prominence (6a)

Peak acts are character-specific and driven by story arc membership — not class/aspect signal:

| Pattern | Examples | Peak Act |
|---------|----------|----------|
| Alpha kids (early Act 6) | Jake, Jane | actSixA1 |
| Beta kids (post-retcon) | John, Rose, Kanaya | actSixI3 |
| Post-retcon Dave/Karkat | Dave, Karkat | actSixI2 |
| Alpha Dirk/Roxy | Dirk, Roxy | actSixA2 |
| Pre-retcon trolls | Equius, Eridan, Nepeta, Sollux | actFiveA1 |
| Dancestors (10/12) | Cronus, Damara, Kankri, etc. | none |

**10 dancestors have zero prominence data** — Openbound (actSixI4/I5) entries are dialogue-only with no `h` field mapping to canonical names. (Same alias issue as Phases 5.)

### Turn-Taking (6b)

Clear character-level structure but no class/aspect grouping:

| Role | Leader | Value |
|------|--------|-------|
| First speaker | Aranea (Sylph of Light) | 0.336 |
| First speaker | Equius (Heir of Void) | 0.286 |
| First speaker | Vriska (Thief of Light) | 0.278 |
| Last speaker | Gamzee (Bard of Rage) | 0.339 |
| Last speaker | Tavros (Page of Breath) | 0.289 |
| Last speaker | Sollux (Mage of Doom) | 0.286 |

### Combined Mutual Information (6c)

| Target | Top Feature | MI | Note |
|--------|-------------|-----|------|
| Class | intOne | 0.260 | Only 9 characters appear in intermission |
| Class | actSixA2 | 0.164 | Alpha kids dominant |
| Aspect | actSixA1 | 0.238 | Alpha kids dominant |
| Turn-taking features (both) | — | **0.000** | No signal at all |

12/18 act features have MI = 0.0 for class, 11/18 for aspect. The non-zero features simply encode *which characters appear in which acts* — not class/aspect structure.

### Combined CV Accuracy

| Target | CV Accuracy | Baseline (random) |
|--------|-------------|-------------------|
| Class | **0.0** | 0.083 |
| Aspect | **0.0625** | 0.083 |

Class CV of 0.0 is below random — the top-10 features produce strictly worse-than-chance predictions. Aspect CV of 0.0625 is also below baseline.

## Interpretation

Act prominence and turn-taking features are **structurally confounded with story membership, not class/aspect identity:**

1. **Sparsity:** Each character appears in 2-4 of 18 acts. The 20-dim feature vector is ~80% zeros per character.
2. **Story arc > class/aspect:** Characters cluster by *when they exist in the story* (beta kids in Acts 1-5, alpha kids in Act 6, pre-retcon trolls in Act 5, dancestors nowhere). Within-arc variation is noise.
3. **Turn-taking is character-level, not type-level:** First/last speaker patterns reflect individual personality (Aranea's narratorial push, Gamzee's trailing off) rather than shared class/aspect roles.

**Recommendation:** Structural features (act prominence, turn-taking) should be **excluded** from the final feature set. They add noise, not signal.

## Files

- `scripts/signal_discovery/prominence.py` — Phase 6 analysis script
- `generated/prominence_results.json` — Full 32×20 feature matrix, MI scores, CV results
