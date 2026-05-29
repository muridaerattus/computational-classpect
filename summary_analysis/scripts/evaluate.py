"""Step 4: Evaluate event-type feature vectors.

Intra/inter cosine similarity + 4-fold grouped LR CV on the 14-dim
event category vectors. Same protocol as all prior phases.
"""

import json
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from summary_analysis.config import (
    ASPECTS,
    CANON_CHARACTERS,
    CLASSES,
    GENERATED_DIR,
    N_FOLDS,
)

GENERATED_DIR.mkdir(parents=True, exist_ok=True)


def intra_inter_gap(X, labels, all_label_values):
    label_to_indices = {lb: [] for lb in all_label_values}
    for i, lbl in enumerate(labels):
        if lbl in label_to_indices:
            label_to_indices[lbl].append(i)

    centroids = {}
    for lbl, indices in label_to_indices.items():
        if indices:
            centroids[lbl] = X[indices].mean(axis=0)

    label_gaps = {}
    for lbl, indices in label_to_indices.items():
        if len(indices) < 2 or lbl not in centroids:
            label_gaps[lbl] = {"intra": None, "inter": None, "gap": None}
            continue
        centroid = centroids[lbl]
        intra_sims = [
            np.dot(X[i], centroid) / (np.linalg.norm(X[i]) * np.linalg.norm(centroid) + 1e-10)
            for i in indices
        ]
        other_sims = []
        for other_lbl, other_centroid in centroids.items():
            if other_lbl == lbl:
                continue
            for i in indices:
                other_sims.append(
                    np.dot(X[i], other_centroid)
                    / (np.linalg.norm(X[i]) * np.linalg.norm(other_centroid) + 1e-10)
                )
        intra_mean = np.mean(intra_sims) if intra_sims else 0
        inter_mean = np.mean(other_sims) if other_sims else 0
        label_gaps[lbl] = {
            "intra": round(float(intra_mean), 4),
            "inter": round(float(inter_mean), 4),
            "gap": round(float(intra_mean - inter_mean), 4),
            "n_members": len(indices),
        }

    overall_gap = np.mean([v["gap"] for v in label_gaps.values() if v["gap"] is not None])
    return {"overall_gap": round(float(overall_gap), 4), "per_label": label_gaps}


def cv_accuracy(X, y, all_labels, name=""):
    label_to_int = {lb: i for i, lb in enumerate(all_labels)}
    y_int = np.array([label_to_int.get(v, -1) for v in y])
    valid = y_int >= 0
    X, y_int = X[valid], y_int[valid]

    fold_size = math.ceil(len(X) / N_FOLDS)
    fold_accs = []
    for fold_idx in range(N_FOLDS):
        start = fold_idx * fold_size
        end = min(start + fold_size, len(X))
        dev_mask = np.zeros(len(X), dtype=bool)
        dev_mask[start:end] = True
        train_mask = ~dev_mask

        X_train, y_train = X[train_mask], y_int[train_mask]
        X_dev, y_dev = X[dev_mask], y_int[dev_mask]

        if len(set(y_train)) < 2:
            continue

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_dev_s = scaler.transform(X_dev)

        clf = LogisticRegression(max_iter=2000, random_state=42)
        clf.fit(X_train_s, y_train)
        fold_accs.append(clf.score(X_dev_s, y_dev))

    return round(float(np.mean(fold_accs)), 4) if fold_accs else None


def main():
    print("=" * 60)
    print("Event Feature Evaluation")
    print("=" * 60)

    with open(GENERATED_DIR / "event_vectors.json") as f:
        data = json.load(f)

    char_names = data["characters"]
    matrix = np.array(data["matrix"])
    categories = data["categories"]

    print(f"  Matrix: {matrix.shape}")
    print(f"  Categories: {categories}")
    print(f"  Characters: {len(char_names)}")

    class_labels = [CANON_CHARACTERS[n][0] for n in char_names]
    aspect_labels = [CANON_CHARACTERS[n][1] for n in char_names]

    # --- Normalize: convert counts to proportions per character ---
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, 1)
    X_norm = matrix / row_sums

    # Also try raw counts
    X_raw = matrix

    for X, label in [(X_norm, "normalized"), (X_raw, "raw counts")]:
        print(f"\n  --- {label} ---")

        gc = intra_inter_gap(X, class_labels, CLASSES)
        ga = intra_inter_gap(X, aspect_labels, ASPECTS)

        print(f"  Class gap:  {gc['overall_gap']}")
        print(f"  Aspect gap: {ga['overall_gap']}")

        print("\n  Best classes:")
        for lbl, g in sorted(
            gc["per_label"].items(), key=lambda x: (x[1]["gap"] or 0), reverse=True
        )[:5]:
            print(
                f"    {lbl:8s} intra={g['intra']:.4f} inter={g['inter']:.4f} gap={g['gap']:.4f} (n={g['n_members']})"
            )

        print("\n  Best aspects:")
        for lbl, g in sorted(
            ga["per_label"].items(), key=lambda x: (x[1]["gap"] or 0), reverse=True
        )[:5]:
            print(
                f"    {lbl:8s} intra={g['intra']:.4f} inter={g['inter']:.4f} gap={g['gap']:.4f} (n={g['n_members']})"
            )

        print("\n  CV accuracy:")
        cv_c = cv_accuracy(X, class_labels, CLASSES, "class")
        cv_a = cv_accuracy(X, aspect_labels, ASPECTS, "aspect")
        print(f"    Class:  {cv_c} (baseline {1 / len(CLASSES):.3f})")
        print(f"    Aspect: {cv_a} (baseline {1 / len(ASPECTS):.3f})")

    # --- Also run on subset excluding zero-data dancestors ---
    zero_chars = {
        "Cronus Ampora",
        "Damara Megido",
        "Horuss Zahhak",
        "Kankri Vantas",
        "Kurloz Makara",
        "Latula Pyrope",
        "Meulin Leijon",
        "Mituna Captor",
        "Porrim Maryam",
        "Rufioh Nitram",
    }
    has_data = [n not in zero_chars for n in char_names]
    if sum(has_data) < len(char_names):
        X_sub = X_norm[has_data]
        cls_sub = [class_labels[i] for i in range(len(char_names)) if has_data[i]]
        asp_sub = [aspect_labels[i] for i in range(len(char_names)) if has_data[i]]
        print(f"\n  --- Subset: {sum(has_data)} characters with data ---")
        gc_sub = intra_inter_gap(X_sub, cls_sub, CLASSES)
        ga_sub = intra_inter_gap(X_sub, asp_sub, ASPECTS)
        print(f"  Class gap:  {gc_sub['overall_gap']}")
        print(f"  Aspect gap: {ga_sub['overall_gap']}")
        print(f"  CV class:  {cv_accuracy(X_sub, cls_sub, CLASSES)}")
        print(f"  CV aspect: {cv_accuracy(X_sub, asp_sub, ASPECTS)}")


if __name__ == "__main__":
    main()
