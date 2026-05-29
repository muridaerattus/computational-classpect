"""Phase 6: Act Prominence + Turn-Taking Analysis.

6a — Act prominence curves: when in the story is each character most prominent?
6b — Turn-taking order: who speaks first/last on multi-character pages?
6c — Aggregated structural analysis: combined feature set.
"""

import json
import math
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from source_analysis.config import (
    ASPECTS,
    CANON_CHARACTERS,
    CANON_NAMES,
    CLASSES,
    GENERATED_DIR,
    HS_CHAR_ALIASES_PATH,
    HS_INDEX_PATH,
    N_FOLDS,
    SHORT_TO_FULL,
)

GENERATED_DIR.mkdir(parents=True, exist_ok=True)

# Load alias maps
with open(HS_CHAR_ALIASES_PATH) as f:
    alias_map_data = json.load(f)
alias_map = {}
for handle, short_name in alias_map_data.items():
    if isinstance(short_name, str) and short_name in SHORT_TO_FULL:
        alias_map[handle] = SHORT_TO_FULL[short_name]

ALTERNATE_FORM_MAP = {
    "davesprite": "Dave Strider",
    "jadesprite": "Jade Harley",
    "rosesprite": "Rose Lalonde",
    "nannasprite": "Jane Crocker",
    "crockertier": "Jane Crocker",
    "karkat-red": "Karkat Vantas",
}

ALL_ACTS = [
    "actOne",
    "actTwo",
    "actThree",
    "intOne",
    "actFour",
    "actFiveA1",
    "actFiveA2",
    "actSixA1",
    "actSixI1",
    "actSixA2",
    "actSixI2",
    "actSixA3",
    "actSixI3",
    "actSixA4",
    "actSixI4",
    "actSixA5",
    "actSixI5",
    "actSixA6",
]


def get_character_from_handle(handle: str) -> str | None:
    handle = handle.strip().lower()
    if handle in alias_map:
        return alias_map[handle]
    if handle in ALTERNATE_FORM_MAP:
        return ALTERNATE_FORM_MAP[handle]
    return None


def extract_act_prominence():
    """6a: For each character, compute per-act prominence vectors."""
    print("Loading hs_index.json for act prominence...")
    with open(HS_INDEX_PATH) as f:
        index = json.load(f)

    # Count per-act entries per character
    char_act_counts = defaultdict(lambda: defaultdict(int))
    act_total_counts = Counter()

    for entry in index:
        act = entry["a"]
        handle = entry["h"]
        char = get_character_from_handle(handle)
        if char:
            char_act_counts[char][act] += 1
        act_total_counts[act] += 1

    # Build prominence vectors: normalized by act total
    char_names = list(CANON_NAMES)
    prominence = {}
    for char in char_names:
        vec = np.zeros(len(ALL_ACTS))
        for i, act in enumerate(ALL_ACTS):
            char_count = char_act_counts[char].get(act, 0)
            total_count = act_total_counts.get(act, 1)
            vec[i] = char_count / max(total_count, 1)
        prominence[char] = vec

    # Summarize: which acts is each character most prominent in?
    print("\n  Top act per character:")
    for char in char_names:
        vec = prominence[char]
        top_idx = np.argmax(vec)
        top_val = vec[top_idx]
        if top_val > 0:
            cls, asp = CANON_CHARACTERS[char]
            print(f"    {char:25s} peak={ALL_ACTS[top_idx]:15s} ({top_val:.4f})  ({cls} of {asp})")
        else:
            print(f"    {char:25s} peak=none")

    return char_names, prominence, ALL_ACTS


def extract_turn_taking():
    """6b: First-speaker / last-speaker ratios per character."""
    print("\nLoading hs_index.json for turn-taking...")
    with open(HS_INDEX_PATH) as f:
        index = json.load(f)

    # Build page→characters with line numbers
    page_turns = defaultdict(list)
    for entry in index:
        char = get_character_from_handle(entry["h"])
        if char:
            page_turns[entry["p"]].append((entry["l"], char))

    # Filter to pages with 2+ characters
    multi_page_turns = {
        p: turns for p, turns in page_turns.items() if len({c for _, c in turns}) > 1
    }
    print(f"  Pages with 2+ characters for turn-taking: {len(multi_page_turns)}")

    # Count first/last speaker appearances
    first_count = Counter()
    last_count = Counter()
    appear_count = Counter()

    for p, turns in multi_page_turns.items():
        turns.sort(key=lambda x: x[0])
        seen = {}
        for line, char in turns:
            if char not in seen:
                seen[char] = line
        if len(seen) < 2:
            continue
        sorted_chars = sorted(seen.items(), key=lambda x: x[1])
        first_char = sorted_chars[0][0]
        last_char = sorted_chars[-1][0]
        appear_count[first_char] += 1
        appear_count[last_char] += 1
        first_count[first_char] += 1
        last_count[last_char] += 1

        # Everyone on the page "appears"
        for char in seen:
            appear_count[char] += 1

    char_names = list(CANON_NAMES)
    turn_features = {}
    for char in char_names:
        n_appear = appear_count.get(char, 0)
        n_first = first_count.get(char, 0)
        n_last = last_count.get(char, 0)
        turn_features[char] = {
            "first_speaker_ratio": round(n_first / max(n_appear, 1), 4),
            "last_speaker_ratio": round(n_last / max(n_appear, 1), 4),
            "n_appearances": n_appear,
            "n_first": n_first,
            "n_last": n_last,
        }

    # Show extremes
    print("\n  Highest first-speaker ratios:")
    ranked = sorted(char_names, key=lambda c: turn_features[c]["first_speaker_ratio"], reverse=True)
    for c in ranked[:5]:
        fr = turn_features[c]["first_speaker_ratio"]
        lr = turn_features[c]["last_speaker_ratio"]
        cls, asp = CANON_CHARACTERS[c]
        print(
            f"    {c:25s} first={fr:.3f}  last={lr:.3f}  n={turn_features[c]['n_appearances']:3d}  ({cls} of {asp})"
        )

    print("\n  Highest last-speaker ratios:")
    ranked = sorted(char_names, key=lambda c: turn_features[c]["last_speaker_ratio"], reverse=True)
    for c in ranked[:5]:
        fr = turn_features[c]["first_speaker_ratio"]
        lr = turn_features[c]["last_speaker_ratio"]
        cls, asp = CANON_CHARACTERS[c]
        print(
            f"    {c:25s} first={fr:.3f}  last={lr:.3f}  n={turn_features[c]['n_appearances']:3d}  ({cls} of {asp})"
        )

    print("\n  Zero-appearance characters (no turn data):")
    for c in char_names:
        if turn_features[c]["n_appearances"] == 0:
            cls, asp = CANON_CHARACTERS[c]
            print(f"    {c:25s}  ({cls} of {asp})")

    return turn_features


def build_feature_matrix(char_names, prominence, turn_features):
    """6c: Combine all structural features into a single matrix."""
    n_acts = len(ALL_ACTS)
    feature_names = [f"act_{a}" for a in ALL_ACTS]
    feature_names.extend(["first_speaker_ratio", "last_speaker_ratio"])

    X = np.zeros((len(char_names), len(feature_names)))
    for i, char in enumerate(char_names):
        for j in range(n_acts):
            X[i, j] = prominence[char][j]
        X[i, n_acts] = turn_features[char]["first_speaker_ratio"]
        X[i, n_acts + 1] = turn_features[char]["last_speaker_ratio"]

    return X, feature_names


def compute_mutual_information(X, y, feature_names, all_labels, label_name):
    label_to_int = {lb: i for i, lb in enumerate(all_labels)}
    y_int = np.array([label_to_int.get(v, -1) for v in y])
    mask = y_int >= 0
    X_f, y_f = X[mask], y_int[mask]

    if X_f.shape[0] < 2:
        return {"error": "insufficient data"}

    mi = mutual_info_classif(X_f, y_f, random_state=42)
    results = sorted(
        [
            {"feature": fn, "mutual_information": round(float(mi[j]), 6)}
            for j, fn in enumerate(feature_names)
        ],
        key=lambda r: r["mutual_information"],
        reverse=True,
    )
    return {"top_features": results[:15], "all_features": results}


def cv_accuracy(X, y, char_names, top_features, all_labels, feature_names_list):
    top_indices = [i for i, fn in enumerate(feature_names_list) if fn in top_features]
    if not top_indices:
        return {"error": "no features"}

    label_to_int = {lb: i for i, lb in enumerate(all_labels)}
    y_int = np.array([label_to_int.get(v, -1) for v in y])

    fold_size = math.ceil(len(char_names) / N_FOLDS)
    fold_results = []
    for fold_idx in range(N_FOLDS):
        start = fold_idx * fold_size
        end = min(start + fold_size, len(char_names))
        dev_mask = np.zeros(len(char_names), dtype=bool)
        dev_mask[start:end] = True
        train_mask = ~dev_mask

        X_train = X[train_mask][:, top_indices]
        y_train = y_int[train_mask]
        X_dev = X[dev_mask][:, top_indices]
        y_dev = y_int[dev_mask]

        unique_train = len(set(y_train))
        if unique_train < 2 or X_train.shape[0] < X_train.shape[1]:
            fold_results.append({"fold": fold_idx, "accuracy": None, "note": "insufficient"})
            continue

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_dev_s = scaler.transform(X_dev)

        clf = LogisticRegression(max_iter=2000, random_state=42)
        clf.fit(X_train_s, y_train)
        acc = clf.score(X_dev_s, y_dev)
        fold_results.append({"fold": fold_idx, "accuracy": round(float(acc), 4)})

    accs = [r["accuracy"] for r in fold_results if r["accuracy"] is not None]
    return {
        "per_fold": fold_results,
        "mean_accuracy": round(float(np.mean(accs)), 4) if accs else None,
    }


def main():
    print("=" * 60)
    print("Phase 6a: Act Prominence")
    print("=" * 60)
    char_names, prominence, act_list = extract_act_prominence()

    print("\n" + "=" * 60)
    print("Phase 6b: Turn-Taking")
    print("=" * 60)
    turn_features = extract_turn_taking()

    print("\n" + "=" * 60)
    print("Phase 6c: Combined Structural Analysis")
    print("=" * 60)
    X, feature_names = build_feature_matrix(char_names, prominence, turn_features)
    print(f"  Combined feature matrix: {X.shape} ({len(feature_names)} features)")

    class_labels = [CANON_CHARACTERS[n][0] for n in char_names]
    aspect_labels = [CANON_CHARACTERS[n][1] for n in char_names]

    print("\n  Mutual Information: Class")
    mi_class = compute_mutual_information(X, class_labels, feature_names, CLASSES, "class")
    for r in mi_class.get("top_features", []):
        print(f"    {r['feature']:30s} MI={r['mutual_information']:.6f}")

    print("\n  Mutual Information: Aspect")
    mi_aspect = compute_mutual_information(X, aspect_labels, feature_names, ASPECTS, "aspect")
    for r in mi_aspect.get("top_features", []):
        print(f"    {r['feature']:30s} MI={r['mutual_information']:.6f}")

    # CV with top features
    top_class = [r["feature"] for r in mi_class.get("top_features", [])[:10]]
    top_aspect = [r["feature"] for r in mi_aspect.get("top_features", [])[:10]]

    print("\n  CV (top-10 features):")
    cv_class = cv_accuracy(X, class_labels, char_names, top_class, CLASSES, feature_names)
    cv_aspect = cv_accuracy(X, aspect_labels, char_names, top_aspect, ASPECTS, feature_names)
    if "error" not in cv_class:
        print(f"    Class:  {cv_class['mean_accuracy']}")
    if "error" not in cv_aspect:
        print(f"    Aspect: {cv_aspect['mean_accuracy']}")

    # Save
    output = {
        "n_characters": len(char_names),
        "acts": act_list,
        "act_prominence": {
            n: {a: float(prominence[n][i]) for i, a in enumerate(act_list)} for n in char_names
        },
        "turn_taking": turn_features,
        "feature_names": feature_names,
        "mutual_information_class": mi_class,
        "mutual_information_aspect": mi_aspect,
        "cv_class": cv_class,
        "cv_aspect": cv_aspect,
    }

    with open(GENERATED_DIR / "prominence_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Results saved to {GENERATED_DIR / 'prominence_results.json'}")


if __name__ == "__main__":
    main()
