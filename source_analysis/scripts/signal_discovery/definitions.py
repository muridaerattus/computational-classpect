import json

import numpy as np

from source_analysis.config import (
    ASPECTS,
    CANON_CHARACTERS,
    CLASSES,
    GENERATED_DIR,
)

GENERATED_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    with open(GENERATED_DIR / "feature_mining_results.json") as f:
        return json.load(f)


def centroid_per_label(
    feature_matrix: np.ndarray,
    labels: list[str],
    all_labels: list[str],
    feature_names: list[str],
    char_names: list[str],
) -> dict:
    results = {}
    for label in all_labels:
        idxs = [i for i, lb in enumerate(labels) if lb == label]
        if len(idxs) == 0:
            results[label] = {"error": "no members"}
            continue

        members = [char_names[i] for i in idxs]
        label_vecs = feature_matrix[idxs]
        centroid = np.mean(label_vecs, axis=0)

        # Distances from centroid
        dists = np.linalg.norm(label_vecs - centroid, axis=1)
        nearest_idx = idxs[int(np.argmin(dists))]
        farthest_idx = idxs[int(np.argmax(dists))]

        # Centroid z-scores against all-characters mean
        global_mean = np.mean(feature_matrix, axis=0)
        global_std = np.std(feature_matrix, axis=0) + 1e-10
        z_scores = (centroid - global_mean) / global_std

        # Top features by z-score magnitude
        feat_diffs = sorted(
            [
                (feature_names[j], float(z_scores[j]), float(centroid[j]))
                for j in range(len(feature_names))
            ],
            key=lambda x: abs(x[1]),
            reverse=True,
        )

        results[label] = {
            "canonical_characters": members,
            "n_members": len(members),
            "most_representative": char_names[nearest_idx],
            "most_distinctive": char_names[farthest_idx],
            "centroid_z_scores": {
                "top_positive": [
                    {"feature": f, "z_score": round(z, 4)} for f, z, _ in feat_diffs[:10] if z > 0
                ],
                "top_negative": [
                    {"feature": f, "z_score": round(z, 4)} for f, z, _ in feat_diffs[-10:] if z < 0
                ][::-1],
            },
        }
    return results


def confusion_between_labels(
    feature_matrix: np.ndarray,
    labels: list[str],
    all_labels: list[str],
    char_names: list[str],
) -> dict:
    centroids = {}
    for label in all_labels:
        idxs = [i for i, lb in enumerate(labels) if lb == label]
        if len(idxs) > 0:
            centroids[label] = np.mean(feature_matrix[idxs], axis=0)

    confusion = {}
    for label in all_labels:
        if label not in centroids:
            continue
        sims = []
        for other in all_labels:
            if other == label or other not in centroids:
                continue
            cdot = np.dot(centroids[label], centroids[other])
            cnorm = np.linalg.norm(centroids[label]) * np.linalg.norm(centroids[other])
            cos_sim = cdot / cnorm if cnorm > 0 else 0
            sims.append((other, float(cos_sim)))
        sims.sort(key=lambda x: x[1], reverse=True)
        confusion[label] = {
            "most_similar": sims[:3],
            "most_dissimilar": sims[-3:],
        }

    return confusion


def format_definition(
    label: str,
    data: dict,
    confusion: dict,
    target: str,
) -> str:
    lines = []
    lines.append(f"## {label}")
    lines.append("")
    lines.append(f"Members: {', '.join(data['canonical_characters'])}")
    lines.append("")
    lines.append(f"Most representative: {data['most_representative']}")
    lines.append(f"Most distinctive: {data['most_distinctive']}")
    lines.append("")

    pos = data["centroid_z_scores"]["top_positive"]
    neg = data["centroid_z_scores"]["top_negative"]

    if pos:
        lines.append("Above-average features:")
        for f in pos[:5]:
            lines.append(f"  {f['feature']}: +{f['z_score']}σ")
    lines.append("")

    if neg:
        lines.append("Below-average features:")
        for f in neg[:5]:
            lines.append(f"  {f['feature']}: {f['z_score']}σ")
    lines.append("")

    if label in confusion:
        c = confusion[label]
        if c["most_similar"]:
            lines.append("Most similar to:")
            for other, sim in c["most_similar"]:
                lines.append(f"  {other}: cos_sim={sim:.4f}")
        lines.append("")
        if c["most_dissimilar"]:
            lines.append("Most dissimilar from:")
            for other, sim in c["most_dissimilar"]:
                lines.append(f"  {other}: cos_sim={sim:.4f}")

    return "\n".join(lines)


def main():
    print("Loading feature mining results...")
    data = load_data()

    feature_names = data["feature_names"]
    char_features = data["character_features"]
    char_names = sorted(char_features.keys())

    # Build feature matrix
    X = np.zeros((len(char_names), len(feature_names)))
    for i, name in enumerate(char_names):
        for j, fn in enumerate(feature_names):
            X[i, j] = char_features[name].get(fn, 0.0)

    class_labels = [CANON_CHARACTERS[n][0] for n in char_names]
    aspect_labels = [CANON_CHARACTERS[n][1] for n in char_names]

    print("\n=== Class Definitions ===")
    class_defs = centroid_per_label(X, class_labels, CLASSES, feature_names, char_names)
    class_conf = confusion_between_labels(X, class_labels, CLASSES, char_names)

    for cls in CLASSES:
        if cls in class_defs and "error" not in class_defs[cls]:
            print(f"\n--- {cls} ---")
            print(format_definition(cls, class_defs[cls], class_conf, "class"))

    print("\n=== Aspect Definitions ===")
    aspect_defs = centroid_per_label(X, aspect_labels, ASPECTS, feature_names, char_names)
    aspect_conf = confusion_between_labels(X, aspect_labels, ASPECTS, char_names)

    for asp in ASPECTS:
        if asp in aspect_defs and "error" not in aspect_defs[asp]:
            print(f"\n--- {asp} ---")
            print(format_definition(asp, aspect_defs[asp], aspect_conf, "aspect"))

    print("\nSaving results...")

    with open(GENERATED_DIR / "class_definitions.json", "w") as f:
        json.dump({"classes": class_defs, "class_similarity": class_conf}, f, indent=2)
    with open(GENERATED_DIR / "aspect_definitions.json", "w") as f:
        json.dump({"aspects": aspect_defs, "aspect_similarity": aspect_conf}, f, indent=2)

    print(f"  Saved to {GENERATED_DIR / 'class_definitions.json'}")
    print(f"  Saved to {GENERATED_DIR / 'aspect_definitions.json'}")


if __name__ == "__main__":
    main()
