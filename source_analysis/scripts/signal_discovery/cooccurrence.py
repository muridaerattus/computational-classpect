"""Phase 5: Co-occurrence Graph Analysis.

Do characters of the same class/aspect share similar interaction patterns?
Build full 32×32 co-occurrence matrix from hs_index.json and test clustering.
"""

import json
from collections import defaultdict

import numpy as np

from source_analysis.config import (
    ASPECTS,
    CANON_CHARACTERS,
    CANON_NAMES,
    CLASSES,
    GENERATED_DIR,
    HS_CHAR_ALIASES_PATH,
    HS_INDEX_PATH,
    SHORT_TO_FULL,
)

GENERATED_DIR.mkdir(parents=True, exist_ok=True)

# Load alias maps (same logic as corpus.py)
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


def build_cooccurrence_matrix():
    print("Loading hs_index.json...")
    with open(HS_INDEX_PATH) as f:
        index = json.load(f)

    page_to_chars: dict[int, set[str]] = defaultdict(set)
    for entry in index:
        handle = entry["h"].strip().lower()
        if handle in alias_map:
            page_to_chars[entry["p"]].add(alias_map[handle])
        elif handle in ALTERNATE_FORM_MAP:
            page_to_chars[entry["p"]].add(ALTERNATE_FORM_MAP[handle])

    # Filter to pages with 2+ characters
    multi_pages = {p: chars for p, chars in page_to_chars.items() if len(chars) > 1}
    print(f"  Total pages: {len(page_to_chars)}")
    print(f"  Pages with 2+ characters: {len(multi_pages)}")

    # Build co-occurrence matrix
    char_names = list(CANON_NAMES)
    name_to_idx = {n: i for i, n in enumerate(char_names)}
    matrix = np.zeros((len(char_names), len(char_names)), dtype=np.float64)

    for chars in multi_pages.values():
        char_list = sorted(c for c in chars if c in name_to_idx)
        for i in range(len(char_list)):
            for j in range(len(char_list)):
                if i != j:
                    matrix[name_to_idx[char_list[i]], name_to_idx[char_list[j]]] += 1

    # Normalize rows by total appearance count (sum of row)
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1)
    matrix_norm = matrix / row_sums

    # Also compute a binary version: did they ever co-occur?
    matrix_binary = (matrix > 0).astype(np.float64)

    print(f"  Matrix shape: {matrix.shape}")
    print(f"  Non-zero entries: {(matrix > 0).sum()}")
    print(
        f"  Characters with zero co-occurrence: {sum(1 for i in range(len(char_names)) if matrix[i].sum() == 0)}"
    )

    # Find which characters have no co-occurrence data
    for i, name in enumerate(char_names):
        if matrix[i].sum() == 0:
            print(f"    {name}: no co-occurrence data")

    return char_names, name_to_idx, matrix, matrix_norm, matrix_binary


def compute_similarity(matrix: np.ndarray, labels: list[str], all_labels: list[str]) -> dict:
    from sklearn.metrics.pairwise import cosine_similarity

    sim_matrix = cosine_similarity(matrix)
    n = len(labels)

    results = {}
    for g in all_labels:
        idxs = [i for i in range(n) if labels[i] == g]
        other_idxs = [i for i in range(n) if labels[i] != g]
        if len(idxs) < 2:
            intra = None
        else:
            intra_pairs = sim_matrix[np.ix_(idxs, idxs)]
            triu = np.triu_indices_from(intra_pairs, k=1)
            intra = float(np.mean(intra_pairs[triu])) if triu[0].size > 0 else None

        inter = (
            float(np.mean(sim_matrix[np.ix_(idxs, other_idxs)])) if len(other_idxs) > 0 else None
        )

        results[g] = {
            "intra_similarity": intra,
            "inter_similarity": inter,
            "gap": (intra - inter) if (intra is not None and inter is not None) else None,
            "n_members": len(idxs),
        }

    overall_intra = []
    overall_inter = []
    for g in all_labels:
        idxs = [i for i in range(n) if labels[i] == g]
        other_idxs = [i for i in range(n) if labels[i] != g]
        if len(idxs) >= 2:
            intra_pairs = sim_matrix[np.ix_(idxs, idxs)]
            triu = np.triu_indices_from(intra_pairs, k=1)
            if triu[0].size > 0:
                overall_intra.extend(list(intra_pairs[triu]))
        if len(other_idxs) > 0:
            inter_pairs = sim_matrix[np.ix_(idxs, other_idxs)]
            overall_inter.extend(list(inter_pairs.flatten()))

    mean_intra = float(np.mean(overall_intra)) if overall_intra else None
    mean_inter = float(np.mean(overall_inter)) if overall_inter else None

    return {
        "per_group": results,
        "overall_mean_intra": mean_intra,
        "overall_mean_inter": mean_inter,
        "overall_gap": (mean_intra - mean_inter)
        if (mean_intra is not None and mean_inter is not None)
        else None,
    }


def main():
    char_names, name_to_idx, matrix, matrix_norm, matrix_binary = build_cooccurrence_matrix()

    class_labels = [CANON_CHARACTERS[n][0] for n in char_names]
    aspect_labels = [CANON_CHARACTERS[n][1] for n in char_names]

    print("\n=== Raw Co-occurrence Count Matrix ===")
    class_sim = compute_similarity(matrix, class_labels, CLASSES)
    aspect_sim = compute_similarity(matrix, aspect_labels, ASPECTS)

    print("\n--- Class ---")
    print(f"  Mean intra-class: {class_sim['overall_mean_intra']:.4f}")
    print(f"  Mean inter-class: {class_sim['overall_mean_inter']:.4f}")
    print(f"  Gap: {class_sim['overall_gap']:.4f}")
    for cls in CLASSES:
        g = class_sim["per_group"][cls]
        gap_str = f"{g['gap']:.4f}" if g["gap"] is not None else "N/A"
        print(f"    {cls:8s} gap={gap_str} n={g['n_members']}")

    print("\n--- Aspect ---")
    print(f"  Mean intra-aspect: {aspect_sim['overall_mean_intra']:.4f}")
    print(f"  Mean inter-aspect: {aspect_sim['overall_mean_inter']:.4f}")
    print(f"  Gap: {aspect_sim['overall_gap']:.4f}")
    for asp in ASPECTS:
        g = aspect_sim["per_group"][asp]
        gap_str = f"{g['gap']:.4f}" if g["gap"] is not None else "N/A"
        print(f"    {asp:8s} gap={gap_str} n={g['n_members']}")

    print("\n=== Normalized (Row-Wise) Co-occurrence Matrix ===")
    class_sim_n = compute_similarity(matrix_norm, class_labels, CLASSES)
    aspect_sim_n = compute_similarity(matrix_norm, aspect_labels, ASPECTS)

    print("\n--- Class ---")
    print(f"  Gap: {class_sim_n['overall_gap']:.4f}")

    print("\n--- Aspect ---")
    print(f"  Gap: {aspect_sim_n['overall_gap']:.4f}")

    print("\n=== Binary (Ever Co-occurred) Matrix ===")
    class_sim_b = compute_similarity(matrix_binary, class_labels, CLASSES)
    aspect_sim_b = compute_similarity(matrix_binary, aspect_labels, ASPECTS)

    print("\n--- Class ---")
    print(f"  Gap: {class_sim_b['overall_gap']:.4f}")
    for cls in CLASSES:
        g = class_sim_b["per_group"][cls]
        gap_str = f"{g['gap']:.4f}" if g["gap"] is not None else "N/A"
        print(f"    {cls:8s} gap={gap_str} n={g['n_members']}")

    print("\n--- Aspect ---")
    print(f"  Gap: {aspect_sim_b['overall_gap']:.4f}")
    for asp in ASPECTS:
        g = aspect_sim_b["per_group"][asp]
        gap_str = f"{g['gap']:.4f}" if g["gap"] is not None else "N/A"
        print(f"    {asp:8s} gap={gap_str} n={g['n_members']}")

    # Save results
    output = {
        "n_characters": len(char_names),
        "n_pages_with_multiple_chars": None,  # computed but not stored
        "characters": char_names,
        "class_labels": class_labels,
        "aspect_labels": aspect_labels,
        "cooccurrence_raw": matrix.tolist(),
        "cooccurrence_norm": matrix_norm.tolist(),
        "cooccurrence_binary": matrix_binary.tolist(),
        "class_similarity_raw": class_sim,
        "aspect_similarity_raw": aspect_sim,
        "class_similarity_norm": class_sim_n,
        "aspect_similarity_norm": aspect_sim_n,
        "class_similarity_binary": class_sim_b,
        "aspect_similarity_binary": aspect_sim_b,
    }

    with open(GENERATED_DIR / "cooccurrence_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {GENERATED_DIR / 'cooccurrence_results.json'}")


if __name__ == "__main__":
    main()
