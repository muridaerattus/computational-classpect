import json
import math
from collections import Counter

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from source_analysis.config import (
    ASPECTS,
    CANON_CHARACTERS,
    CLASSES,
    CORPUS_PATH,
    GENERATED_DIR,
    N_FOLDS,
)

GENERATED_DIR.mkdir(parents=True, exist_ok=True)

FUNCTION_WORDS = [
    "the",
    "and",
    "of",
    "to",
    "a",
    "in",
    "is",
    "that",
    "it",
    "not",
    "but",
    "with",
    "as",
    "for",
    "on",
    "are",
    "was",
    "been",
    "have",
    "has",
    "at",
    "by",
    "or",
    "from",
    "be",
    "this",
    "which",
    "who",
    "what",
    "will",
    "can",
    "all",
    "more",
    "very",
]

PRONOUNS = {
    "first_sg": ["i", "me", "my", "mine", "myself"],
    "first_pl": ["we", "us", "our", "ours", "ourselves"],
    "second": ["you", "your", "yours", "yourself", "yourselves"],
    "third_m": ["he", "him", "his", "himself"],
    "third_f": ["she", "her", "hers", "herself"],
    "third_n": ["it", "its", "itself"],
    "third_pl": ["they", "them", "their", "theirs", "themselves"],
    "possessive": ["my", "your", "his", "her", "its", "our", "their"],
    "reflexive": [
        "myself",
        "yourself",
        "himself",
        "herself",
        "itself",
        "ourselves",
        "themselves",
    ],
}

TENSE_MARKERS = {
    "past": [
        "was",
        "were",
        "had",
        "did",
        "said",
        "went",
        "came",
        "got",
        "made",
        "took",
        "saw",
        "knew",
        "thought",
        "felt",
        "left",
        "called",
        "seemed",
        "became",
        "began",
        "found",
        "heard",
        "kept",
        "let",
        "meant",
        "put",
        "ran",
        "set",
        "stood",
        "told",
        "understood",
        "wrote",
    ],
    "present": [
        "is",
        "am",
        "are",
        "does",
        "has",
        "makes",
        "takes",
        "knows",
        "thinks",
        "feels",
        "calls",
        "seems",
        "becomes",
        "finds",
        "keeps",
        "means",
        "puts",
        "sets",
        "stands",
        "tells",
        "writes",
    ],
    "future": ["will", "gonna", "going to", "shall", "won't"],
}

NEGATION_WORDS = ["no", "not", "never", "nothing", "nobody", "none", "neither", "nor"]

MODAL_VERBS = [
    "can",
    "could",
    "will",
    "would",
    "shall",
    "should",
    "may",
    "might",
    "must",
]

HEDGES = [
    "maybe",
    "perhaps",
    "probably",
    "possibly",
    "might",
    "may",
    "could",
    "seems",
    "appears",
    "somewhat",
    "rather",
    "quite",
    "almost",
    "nearly",
]
INTENSIFIERS = [
    "very",
    "really",
    "so",
    "quite",
    "extremely",
    "incredibly",
    "absolutely",
    "totally",
    "completely",
    "entirely",
    "utterly",
    "highly",
]
FILLERS = [
    "uh",
    "um",
    "like",
    "well",
    "actually",
    "basically",
    "literally",
    "honestly",
    "seriously",
    "anyway",
]

ALL_PRONOUN_WORDS = {w for group in PRONOUNS.values() for w in group}


def load_corpus() -> dict:
    with open(CORPUS_PATH) as f:
        return json.load(f)


def dequirk(text: str) -> str:
    """Reverse common Homestuck leetspeak substitutions before feature extraction.

    Characters like Terezi write "1" instead of "i", "4" instead of "a",
    "3" instead of "e". Without reversing these, feature extraction
    underestimates pronoun counts, function word frequencies, etc.

    Only digit→letter substitutions are applied (safe — digits in
    Homestuck dialogue are almost exclusively quirk artifacts).
    """
    text = text.replace("4", "a").replace("1", "i").replace("3", "e")
    text = text.replace("8", "b").replace("2", "i")
    return text


def tokenize(text: str) -> list[str]:
    return text.lower().split()


def extract_features_from_text(raw_text: str) -> dict:
    text = dequirk(raw_text)
    words = tokenize(text)
    word_set = set(words)
    n_words = len(words)
    if n_words == 0:
        return {}

    n_chars = len(text)
    n_lines = len([ln for ln in text.split("\n") if ln.strip()])
    cw = Counter(words)

    features = {}

    # --- function word ratios ---
    for fw in FUNCTION_WORDS:
        features[f"freq_{fw}"] = round(cw.get(fw, 0) / n_words, 6)

    # --- pronoun breakdown ---
    for group_name, group_words in PRONOUNS.items():
        if group_name in ("possessive", "reflexive"):
            continue
        features[f"pron_{group_name}"] = round(sum(cw.get(w, 0) for w in group_words) / n_words, 6)

    # --- verb tense markers ---
    for tense_name, tense_words in TENSE_MARKERS.items():
        features[f"tense_{tense_name}"] = round(sum(cw.get(w, 0) for w in tense_words) / n_words, 6)

    # --- negation ---
    features["negation_rate"] = round(sum(cw.get(w, 0) for w in NEGATION_WORDS) / n_words, 6)

    # --- modal verbs ---
    features["modal_rate"] = round(sum(cw.get(w, 0) for w in MODAL_VERBS) / n_words, 6)
    for mv in MODAL_VERBS:
        features[f"modal_{mv}"] = round(cw.get(mv, 0) / n_words, 6)

    # --- punctuation ---
    features["punct_exclaim"] = round(text.count("!") / n_chars, 6)
    features["punct_question"] = round(text.count("?") / n_chars, 6)
    features["punct_ellipsis"] = round(text.count("...") / n_chars, 6)
    features["punct_dash"] = round((text.count("--") + text.count("——")) / n_chars, 6)
    features["punct_quote"] = round(text.count('"') / n_chars, 6)

    # --- meta-linguistic ---
    features["avg_sentence_len"] = round(n_words / max(n_lines, 1), 4)
    features["type_token_ratio"] = round(len(word_set) / max(n_words, 1), 6)
    features["hedge_rate"] = round(sum(cw.get(w, 0) for w in HEDGES) / n_words, 6)
    features["filler_rate"] = round(sum(cw.get(w, 0) for w in FILLERS) / n_words, 6)
    features["intensifier_rate"] = round(sum(cw.get(w, 0) for w in INTENSIFIERS) / n_words, 6)

    # capital ratio (on de-quirked text — leetspeak chars like 4→a don't affect case)
    upper_chars = sum(1 for c in text if c.isupper())
    features["capital_ratio"] = round(upper_chars / n_chars, 6)

    return features


def extract_all_features(corpus_dict: dict) -> tuple[dict, list[str]]:
    characters_data = corpus_dict["characters"]
    char_names = sorted(characters_data.keys())

    all_features = {}
    for name in char_names:
        full_text = characters_data[name]["full_text"]
        all_features[name] = extract_features_from_text(full_text)

    feature_names = sorted({k for f in all_features.values() for k in f})
    print(f"  Extracted {len(feature_names)} features across {len(char_names)} characters")
    return all_features, feature_names


def per_act_features(corpus_dict: dict, feature_names: list[str]) -> dict:
    characters_data = corpus_dict["characters"]
    char_names = sorted(characters_data.keys())
    per_act = {}
    for name in char_names:
        acts = characters_data[name].get("per_act_text", {})
        for act, text in acts.items():
            feats = extract_features_from_text(text)
            per_act[f"{name}::{act}"] = {
                "character": name,
                "act": act,
                **{fn: feats.get(fn, 0.0) for fn in feature_names},
            }
    return per_act


def feature_matrix(features: dict, feature_names: list[str], char_names: list[str]) -> np.ndarray:
    X = np.zeros((len(char_names), len(feature_names)))
    for i, name in enumerate(char_names):
        f = features.get(name, {})
        for j, fn in enumerate(feature_names):
            X[i, j] = f.get(fn, 0.0)
    return X


def compute_mutual_information(
    X: np.ndarray,
    y: list[str],
    feature_names: list[str],
    label_name: str,
    all_labels: list[str],
) -> dict:
    label_to_int = {lb: i for i, lb in enumerate(all_labels)}
    y_int = np.array([label_to_int.get(v, -1) for v in y])

    mask = y_int >= 0
    X_f = X[mask]
    y_f = y_int[mask]

    if X_f.shape[0] < 2 or X_f.shape[1] < 1:
        return {"error": "insufficient data"}

    mi = mutual_info_classif(X_f, y_f, random_state=42)

    results = []
    for j, fn in enumerate(feature_names):
        results.append(
            {
                "feature": fn,
                "mutual_information": round(float(mi[j]), 6),
            }
        )
    results.sort(key=lambda r: r["mutual_information"], reverse=True)

    return {
        "label": label_name,
        "top_features": results[:20],
        "all_features": results,
    }


def compute_l1_coefficients(
    X: np.ndarray,
    y: list[str],
    feature_names: list[str],
    all_labels: list[str],
) -> dict:
    label_to_int = {lb: i for i, lb in enumerate(all_labels)}
    y_int = np.array([label_to_int.get(v, -1) for v in y])
    mask = y_int >= 0
    X_f = X[mask]
    y_f = y_int[mask]

    unique = len(set(y_f))
    if unique < 2 or X_f.shape[0] < X_f.shape[1]:
        return {
            "error": f"insufficient data (classes={unique}, samples={X_f.shape[0]}, features={X_f.shape[1]})"
        }

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_f)

    clf = LogisticRegression(
        penalty="l1",
        solver="saga",
        C=1.0,
        max_iter=5000,
        random_state=42,
        multi_class="multinomial",
    )
    clf.fit(X_scaled, y_f)

    per_label = {}
    for i, label in enumerate(all_labels):
        if i < clf.coef_.shape[0]:
            coefs = [
                {"feature": fn, "coefficient": round(float(clf.coef_[i, j]), 6)}
                for j, fn in enumerate(feature_names)
            ]
            coefs.sort(key=lambda r: abs(r["coefficient"]), reverse=True)
            per_label[label] = {
                "top_positive": [c for c in coefs[:10] if c["coefficient"] > 0],
                "top_negative": [c for c in coefs[-10:] if c["coefficient"] < 0][::-1],
                "all_coefficients": coefs,
            }
        else:
            per_label[label] = {"error": "no coefficient row"}

    return per_label


def build_grouped_cv(features: dict, char_names: list[str], n_folds: int) -> list[dict]:
    fold_size = math.ceil(len(char_names) / n_folds)
    folds = []
    for fold_idx in range(n_folds):
        start = fold_idx * fold_size
        end = min(start + fold_size, len(char_names))
        dev = char_names[start:end]
        train = [n for n in char_names if n not in dev]
        folds.append({"fold": fold_idx, "train": train, "dev": dev})
    return folds


def cv_accuracy(
    X: np.ndarray,
    y: list[str],
    char_names: list[str],
    feature_names: list[str],
    top_k_features: list[str],
    all_labels: list[str],
    n_folds: int,
) -> dict:
    label_to_int = {lb: i for i, lb in enumerate(all_labels)}
    y_int = np.array([label_to_int.get(v, -1) for v in y])

    top_k_indices = [feature_names.index(f) for f in top_k_features if f in feature_names]
    if not top_k_indices:
        return {"error": "no valid features"}

    folds = build_grouped_cv(None, char_names, n_folds)
    fold_results = []

    for fold in folds:
        train_mask = np.array([n in fold["train"] for n in char_names])
        dev_mask = np.array([n in fold["dev"] for n in char_names])

        X_train = X[train_mask][:, top_k_indices]
        y_train = y_int[train_mask]
        X_dev = X[dev_mask][:, top_k_indices]
        y_dev = y_int[dev_mask]

        unique_train = len(set(y_train))
        if unique_train < 2 or X_train.shape[0] < X_train.shape[1]:
            fold_results.append(
                {
                    "fold": fold["fold"],
                    "accuracy": None,
                    "note": "insufficient data",
                }
            )
            continue

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_dev_s = scaler.transform(X_dev)

        clf = LogisticRegression(max_iter=2000, random_state=42)
        clf.fit(X_train_s, y_train)
        acc = clf.score(X_dev_s, y_dev)
        fold_results.append(
            {
                "fold": fold["fold"],
                "accuracy": round(float(acc), 4),
                "n_train": sum(train_mask),
                "n_dev": sum(dev_mask),
            }
        )

    accs = [r["accuracy"] for r in fold_results if r["accuracy"] is not None]
    return {
        "per_fold": fold_results,
        "mean_accuracy": round(float(np.mean(accs)), 4) if accs else None,
        "n_folds_with_data": len(accs),
    }


def main():
    print("Loading corpus...")
    corpus = load_corpus()
    characters_data = corpus["characters"]
    char_names = sorted(characters_data.keys())

    print("\n--- Extracting linguistic features ---")
    all_features, feature_names = extract_all_features(corpus)

    print("\n--- Building feature matrix ---")
    X = feature_matrix(all_features, feature_names, char_names)
    print(f"  Feature matrix: {X.shape}")

    class_labels = [CANON_CHARACTERS[n][0] for n in char_names]
    aspect_labels = [CANON_CHARACTERS[n][1] for n in char_names]

    print("\n--- Mutual Information: Class ---")
    mi_class = compute_mutual_information(X, class_labels, feature_names, "class", CLASSES)
    print("  Top 20 features for CLASS:")
    for r in mi_class["top_features"]:
        print(f"    {r['feature']:30s} MI={r['mutual_information']:.6f}")

    print("\n--- Mutual Information: Aspect ---")
    mi_aspect = compute_mutual_information(X, aspect_labels, feature_names, "aspect", ASPECTS)
    print("  Top 20 features for ASPECT:")
    for r in mi_aspect["top_features"]:
        print(f"    {r['feature']:30s} MI={r['mutual_information']:.6f}")

    print("\n--- L1 Regression: Class ---")
    l1_class = compute_l1_coefficients(X, class_labels, feature_names, CLASSES)
    if "error" in l1_class:
        print(f"  L1 failed: {l1_class['error']}")
        l1_class = {}

    print("\n--- L1 Regression: Aspect ---")
    l1_aspect = compute_l1_coefficients(X, aspect_labels, feature_names, ASPECTS)
    if "error" in l1_aspect:
        print(f"  L1 failed: {l1_aspect['error']}")
        l1_aspect = {}

    print("\n--- Cross-validation with Top-K Features ---")
    top_k = 20
    top_class_features = [r["feature"] for r in mi_class["top_features"][:top_k]]
    top_aspect_features = [r["feature"] for r in mi_aspect["top_features"][:top_k]]

    print(f"\n  Top-{top_k} for CLASS:")
    cv_class = cv_accuracy(
        X, class_labels, char_names, feature_names, top_class_features, CLASSES, N_FOLDS
    )
    if "error" not in cv_class:
        for r in cv_class["per_fold"]:
            acc_str = f"{r['accuracy']:.3f}" if r["accuracy"] is not None else "N/A"
            print(f"    Fold {r['fold']}: acc={acc_str}")
        print(f"    Mean: {cv_class['mean_accuracy']}")

    print(f"\n  Top-{top_k} for ASPECT:")
    cv_aspect = cv_accuracy(
        X,
        aspect_labels,
        char_names,
        feature_names,
        top_aspect_features,
        ASPECTS,
        N_FOLDS,
    )
    if "error" not in cv_aspect:
        for r in cv_aspect["per_fold"]:
            acc_str = f"{r['accuracy']:.3f}" if r["accuracy"] is not None else "N/A"
            print(f"    Fold {r['fold']}: acc={acc_str}")
        print(f"    Mean: {cv_aspect['mean_accuracy']}")

    print("\n--- Saving results ---")
    output = {
        "n_characters": len(char_names),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "character_features": {
            name: {fn: all_features[name].get(fn, 0.0) for fn in feature_names}
            for name in char_names
        },
        "mutual_information": {
            "class": mi_class,
            "aspect": mi_aspect,
        },
        "l1_coefficients": {
            "class": l1_class,
            "aspect": l1_aspect,
        },
        "cross_validation": {
            "class": cv_class,
            "aspect": cv_aspect,
        },
    }

    with open(GENERATED_DIR / "feature_mining_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"  Saved to {GENERATED_DIR / 'feature_mining_results.json'}")


if __name__ == "__main__":
    main()
