import json
import math
import os
from collections import defaultdict

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from source_analysis.config import (
    CANON_CHARACTERS,
    CORPUS_PATH,
    DSPY_PREDICTIONS_PATH,
    GENERATED_DIR,
    N_FOLDS,
    PREDICTIONS_PATH,
    TFIDF_FEATURES_PATH,
)

try:
    import dspy

    DSPY_AVAILABLE = True
except ImportError:
    DSPY_AVAILABLE = False


def load_features() -> dict:
    with open(TFIDF_FEATURES_PATH) as f:
        return json.load(f)


def build_per_act_samples(
    char_names: list[str],
    per_act_tfidf: dict,
    feature_names: list[str],
) -> tuple[np.ndarray, list[str], list[str]]:
    samples = []
    sample_characters = []
    sample_acts = []
    for name in char_names:
        acts = per_act_tfidf.get(name, {})
        for act, vec in sorted(acts.items()):
            row = np.zeros(len(feature_names))
            for j, fname in enumerate(feature_names):
                row[j] = vec.get(fname, 0.0)
            samples.append(row)
            sample_characters.append(name)
            sample_acts.append(act)
    return np.array(samples), sample_characters, sample_acts


def build_target_vector(
    char_names: list[str],
    target: str,
) -> list[str]:
    return [CANON_CHARACTERS[name][0 if target == "class" else 1] for name in char_names]


def reduce_dimensions(X_train: np.ndarray, X_dev: np.ndarray, n_components: int = 100):
    n_components = min(n_components, X_train.shape[0] - 1, X_train.shape[1] - 1)
    if n_components < 2:
        return X_train, X_dev
    n_components = max(2, n_components)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    X_train_reduced = svd.fit_transform(X_train)
    X_dev_reduced = svd.transform(X_dev)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_reduced)
    X_dev_scaled = scaler.transform(X_dev_reduced)
    return X_train_scaled, X_dev_scaled


def train_and_evaluate_fold(
    train_characters: list[str],
    dev_characters: list[str],
    per_act_tfidf: dict,
    feature_names: list[str],
    classifier_name: str,
    target: str,
) -> list[dict]:
    predictions = []

    X_train, train_chars, train_acts = build_per_act_samples(
        train_characters, per_act_tfidf, feature_names
    )
    X_dev, dev_chars, dev_acts = build_per_act_samples(dev_characters, per_act_tfidf, feature_names)

    if len(X_train) == 0 or len(X_dev) == 0:
        return predictions

    y_train = build_target_vector(train_chars, target)

    unique_classes = sorted(set(y_train))
    if len(unique_classes) < 2:
        return predictions

    X_train, X_dev = reduce_dimensions(X_train, X_dev, n_components=100)

    classifiers = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
        ),
        "linear_svc": OneVsRestClassifier(
            LinearSVC(class_weight="balanced", random_state=42, max_iter=2000)
        ),
        "nearest_centroid": NearestCentroid(),
    }

    clf = classifiers.get(classifier_name)
    if clf is None:
        return predictions

    try:
        clf.fit(X_train, y_train)
    except Exception as e:
        print(f"    {classifier_name} failed to fit: {e}")
        return predictions

    y_dev = build_target_vector(dev_chars, target)
    y_pred = clf.predict(X_dev)

    for i, name in enumerate(dev_chars):
        predictions.append(
            {
                "character": name,
                "target": target,
                "classifier": classifier_name,
                "act": dev_acts[i],
                "expected": y_dev[i],
                "predicted": y_pred[i],
                "correct": y_dev[i] == y_pred[i],
            }
        )

    return predictions


def train_trait_classifier(
    train_names: list[str],
    dev_names: list[str],
    traits: dict,
    target: str,
    classifier_label: str,
) -> list[dict]:
    predictions = []

    trait_names = sorted({k for t in traits.values() if t for k in t})

    if not trait_names:
        return predictions

    def traits_to_vector(names):
        matrix = np.zeros((len(names), len(trait_names)))
        for i, name in enumerate(names):
            t = traits.get(name, {})
            for j, tn in enumerate(trait_names):
                matrix[i, j] = t.get(tn, 3)
        return matrix

    X_train = traits_to_vector(train_names)
    y_train = build_target_vector(train_names, target)
    X_dev = traits_to_vector(dev_names)
    y_dev = build_target_vector(dev_names, target)

    unique_classes = sorted(set(y_train))
    if len(unique_classes) < 2:
        return predictions

    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_dev)

    for i, name in enumerate(dev_names):
        predictions.append(
            {
                "character": name,
                "target": target,
                "classifier": classifier_label,
                "act": "full",
                "expected": y_dev[i],
                "predicted": y_pred[i],
                "correct": y_dev[i] == y_pred[i],
            }
        )

    return predictions


if DSPY_AVAILABLE:

    class DspyClassSig(dspy.Signature):
        """Determine the Homestuck class from a character's dialogue."""

        source_text: str = dspy.InputField(desc="Homestuck dialogue from one character")
        title_class: str = dspy.OutputField(
            desc="One class only: Bard, Heir, Knight, Mage, Maid, Page, Prince, Rogue, Seer, Sylph, Thief, Witch"
        )

    class DspyAspectSig(dspy.Signature):
        """Determine the Homestuck aspect from a character's dialogue."""

        source_text: str = dspy.InputField(desc="Homestuck dialogue from one character")
        title_aspect: str = dspy.OutputField(
            desc="One aspect only: Blood, Breath, Doom, Heart, Hope, Life, Light, Mind, Rage, Space, Time, Void"
        )


def run_dspy_direct_classifier(
    corpus_characters: dict,
    target: str,
    classifier_label: str,
) -> list[dict]:
    if not DSPY_AVAILABLE:
        return []

    api_key = os.environ.get("LOCAL_LLM_API_KEY", "")
    if not api_key:
        return []

    api_base = os.environ.get("LOCAL_LLM_API_BASE", "http://localhost:8000/v1")
    model = os.environ.get("LOCAL_LLM_MODEL", "openai/Qwen3.6-35B-A3B-MTP-GGUF")

    import re

    from source_analysis.config import ASPECTS, CLASSES

    valid_labels = CLASSES if target == "class" else ASPECTS
    sig_class = DspyClassSig if target == "class" else DspyAspectSig

    predictions = []
    for name in sorted(corpus_characters.keys()):
        text = corpus_characters[name].get("full_text", "")
        excerpt = text[:3000]
        if not excerpt.strip():
            continue

        lm = dspy.LM(
            model=model,
            api_base=api_base,
            api_key=api_key,
            temperature=0.0,
            max_tokens=32,
            chat_template_kwargs={"enable_thinking": False},
        )
        with dspy.context(lm=lm):
            try:
                pred = dspy.Predict(sig_class)(source_text=excerpt)
                predicted = str(
                    getattr(pred, "title_class" if target == "class" else "title_aspect", "")
                ).strip()
                tokens = re.findall(r"[a-zA-Z]+", predicted)
                matched = [v for v in valid_labels if v.lower() in [t.lower() for t in tokens]]
                if len(matched) == 1:
                    predicted = matched[0]
                elif not matched or predicted not in valid_labels:
                    print(f"  {name}: invalid DSPy prediction '{predicted}', skipping")
                    continue
            except Exception as e:
                print(f"  {name}: DSPy error ({e}), skipping")
                continue

        expected = CANON_CHARACTERS[name][0 if target == "class" else 1]
        predictions.append(
            {
                "character": name,
                "target": target,
                "classifier": classifier_label,
                "act": "full",
                "expected": expected,
                "predicted": predicted,
                "correct": expected == predicted,
            }
        )
        print(f"  {name}: predicted={predicted}, expected={expected}")

    return predictions


def main() -> None:
    print("Loading features...")
    features = load_features()

    per_act_tfidf = features.get("per_act_tfidf", {})
    feature_names = features["tfidf_feature_names"]
    cv_splits = features["cv_splits"]

    if not per_act_tfidf:
        print("No per-act features found — falling back to full-text features")
        full_tfidf = features["full_tfidf"]
        char_names = sorted(full_tfidf.keys())
        n_chars = len(char_names)
        fold_size = math.ceil(n_chars / N_FOLDS)
        cv_splits = []
        for fold_idx in range(N_FOLDS):
            start = fold_idx * fold_size
            end = min(start + fold_size, n_chars)
            dev_names = char_names[start:end]
            train_names = [n for n in char_names if n not in dev_names]
            cv_splits.append(
                {
                    "fold": fold_idx,
                    "train": train_names,
                    "dev": dev_names,
                }
            )
        per_act_tfidf = {name: {"full": full_tfidf[name]} for name in char_names}

    classifiers = [
        "logistic_regression",
        "random_forest",
        "linear_svc",
        "nearest_centroid",
    ]
    targets = ["class", "aspect"]
    all_classifiers = list(classifiers)

    llm_traits = features.get("llm_traits", {})
    has_llm_personality = llm_traits and any(llm_traits.values())
    if has_llm_personality:
        all_classifiers.append("llm_trait_lr")
        all_classifiers.append("llm_trait_aspect_lr")

    llm_aspect_traits = features.get("llm_aspect_traits", {})
    has_llm_aspect = llm_aspect_traits and any(llm_aspect_traits.values())
    if has_llm_aspect:
        all_classifiers.append("llm_aspect_lr")

    all_predictions = []

    for fold_info in cv_splits:
        fold = fold_info["fold"]
        train_chars = fold_info["train"]
        dev_chars = fold_info["dev"]

        print(f"\nFold {fold}: train={len(train_chars)} chars, dev={len(dev_chars)} chars")
        print(f"  Dev: {dev_chars}")

        for target in targets:
            for clf_name in classifiers:
                preds = train_and_evaluate_fold(
                    train_chars,
                    dev_chars,
                    per_act_tfidf,
                    feature_names,
                    clf_name,
                    target,
                )
                for p in preds:
                    p["fold"] = fold
                all_predictions.extend(preds)

                correct = sum(1 for p in preds if p["correct"])
                total = len(preds)
                acc = correct / total if total else 0
                print(f"  {target:6s} | {clf_name:25s} | {correct:3d}/{total:<3d} = {acc:.3f}")

            if has_llm_personality:
                llm_preds = train_trait_classifier(
                    train_chars,
                    dev_chars,
                    llm_traits,
                    target,
                    "llm_trait_lr",
                )
                for p in llm_preds:
                    p["fold"] = fold
                all_predictions.extend(llm_preds)
                correct = sum(1 for p in llm_preds if p["correct"])
                total = len(llm_preds)
                acc = correct / total if total else 0
                print(
                    f"  {target:6s} | {'llm_trait_lr':25s} | {correct:3d}/{total:<3d} = {acc:.3f}"
                )

                if has_llm_aspect:
                    combined = {}
                    for name in llm_traits:
                        combined[name] = {
                            **llm_traits.get(name, {}),
                            **llm_aspect_traits.get(name, {}),
                        }
                    combined_preds = train_trait_classifier(
                        train_chars,
                        dev_chars,
                        combined,
                        target,
                        "llm_trait_aspect_lr",
                    )
                    for p in combined_preds:
                        p["fold"] = fold
                    all_predictions.extend(combined_preds)
                    correct = sum(1 for p in combined_preds if p["correct"])
                    total = len(combined_preds)
                    acc = correct / total if total else 0
                    print(
                        f"  {target:6s} | {'llm_trait_aspect_lr':25s} | {correct:3d}/{total:<3d} = {acc:.3f}"
                    )

            if has_llm_aspect:
                aspect_preds = train_trait_classifier(
                    train_chars,
                    dev_chars,
                    llm_aspect_traits,
                    target,
                    "llm_aspect_lr",
                )
                for p in aspect_preds:
                    p["fold"] = fold
                all_predictions.extend(aspect_preds)
                correct = sum(1 for p in aspect_preds if p["correct"])
                total = len(aspect_preds)
                acc = correct / total if total else 0
                print(
                    f"  {target:6s} | {'llm_aspect_lr':25s} | {correct:3d}/{total:<3d} = {acc:.3f}"
                )

    print("\n" + "=" * 60)
    print("AGGREGATE RESULTS")

    for target in targets:
        for clf_name in all_classifiers:
            target_preds = [
                p for p in all_predictions if p["target"] == target and p["classifier"] == clf_name
            ]
            if target_preds:
                correct = sum(1 for p in target_preds if p["correct"])
                total = len(target_preds)
                acc = correct / total if total else 0
                print(
                    f"  {target:6s} | {clf_name:25s} | TOTAL: {correct:3d}/{total:<3d} = {acc:.4f}"
                )

    print("\n--- Character-level (all per-act votes correct) ---")
    for target in targets:
        for clf_name in all_classifiers:
            char_votes = defaultdict(lambda: {"correct": 0, "total": 0})
            for p in all_predictions:
                if p["target"] != target or p["classifier"] != clf_name:
                    continue
                char_votes[p["character"]]["total"] += 1
                if p["correct"]:
                    char_votes[p["character"]]["correct"] += 1

            char_correct = sum(1 for c in char_votes.values() if c["correct"] == c["total"])
            char_total = len(char_votes)
            if char_total:
                print(
                    f"  {target:6s} | {clf_name:25s} | char_acc={char_correct}/{char_total} = {char_correct / char_total:.4f}"
                )

    output = {
        "predictions": all_predictions,
        "n_predictions": len(all_predictions),
        "n_characters": len({p["character"] for p in all_predictions}),
    }

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PREDICTIONS_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nPredictions saved to {PREDICTIONS_PATH}")

    # --- DSPy Direct Classification (zero-shot) ---
    print("\n" + "=" * 60)
    print("DSPy Direct Classification (zero-shot from source text)")

    if DSPY_AVAILABLE and os.environ.get("LOCAL_LLM_API_KEY"):
        with open(CORPUS_PATH) as f:
            corpus = json.load(f)
        corpus_characters = corpus.get("characters", {})
        dspy_preds = []
        for target in targets:
            preds = run_dspy_direct_classifier(
                corpus_characters,
                target,
                "dspy_direct",
            )
            dspy_preds.extend(preds)
            correct = sum(1 for p in preds if p["correct"])
            total = len(preds)
            acc = correct / total if total else 0
            print(f"  {target:6s} | {'dspy_direct':25s} | {correct:3d}/{total:<3d} = {acc:.3f}")

        if dspy_preds:
            with open(DSPY_PREDICTIONS_PATH, "w") as f:
                json.dump(
                    {
                        "predictions": dspy_preds,
                        "n_predictions": len(dspy_preds),
                    },
                    f,
                    indent=2,
                )
            print(f"DSPy predictions saved to {DSPY_PREDICTIONS_PATH}")
    else:
        print("  DSPy not available or LLM API key not set — skipping")


if __name__ == "__main__":
    main()
