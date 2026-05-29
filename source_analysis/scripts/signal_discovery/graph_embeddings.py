"""Option A: Graph Embeddings via Spectral Decomposition.

Learn character representations automatically from the co-occurrence graph,
without hand-picking features. Spectral embedding finds a low-dimensional space
where Euclidean distance approximates graph commute distance — capturing
structural roles (bridges, hubs, isolates) automatically.

Comparison: Phase 5 used raw 32-dim co-occurrence vectors + cosine similarity.
This goes further: dimensionality reduction captures latent structure.
"""

import json
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from source_analysis.config import (
    ASPECTS,
    CANON_CHARACTERS,
    CANON_NAMES,
    CLASSES,
    GENERATED_DIR,
    N_FOLDS,
)

GENERATED_DIR.mkdir(parents=True, exist_ok=True)

# Load existing co-occurrence data
with open(GENERATED_DIR / "cooccurrence_results.json") as f:
    co_data = json.load(f)

char_names = list(CANON_NAMES)
class_labels = [CANON_CHARACTERS[n][0] for n in char_names]
aspect_labels = [CANON_CHARACTERS[n][1] for n in char_names]

# adjacency matrices
adj_raw = np.array(co_data["cooccurrence_raw"])  # 32×32
adj_binary = np.array(co_data["cooccurrence_binary"])
adj_normed = np.array(co_data["cooccurrence_norm"])

# Identify which characters have co-occurrence data (non-zero row in adj_raw)
has_data = np.any(adj_raw > 0, axis=1)
char_has_data = [char_names[i] for i in range(len(char_names)) if has_data[i]]
char_no_data = [char_names[i] for i in range(len(char_names)) if not has_data[i]]
print(f"Characters with co-occurrence data: {sum(has_data)}/{len(char_names)}")
print(f"Characters without data: {char_no_data}")

# --- Spectral Embedding ---


def spectral_embed(adj, n_components=8):
    """Spectral embedding via normalized Laplacian eigendecomposition."""
    # Symmetrize
    adj = (adj + adj.T) / 2

    # Degree matrix
    d = np.maximum(adj.sum(axis=1), 1e-10)
    # Normalized Laplacian: I - D^{-1/2} A D^{-1/2}
    d_sqrt_inv = np.diag(1.0 / np.sqrt(d))
    laplacian_norm = np.eye(adj.shape[0]) - d_sqrt_inv @ adj @ d_sqrt_inv

    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian_norm)

    # Take smallest non-zero eigenvectors (skip the first ~zero eigenvalue)
    embedding = eigenvectors[:, 1 : n_components + 1]
    # Normalize rows to unit length (typical for spectral clustering)
    row_norms = np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-10)
    embedding = embedding / row_norms
    return embedding


def also_do_svd(X, n_comp=8):
    """Alternative: SVD of raw adjacency (like node2vec without random walks)."""
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    emb_svd = u[:, :n_comp] * s[:n_comp]
    return emb_svd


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

    overall_gap = (
        np.mean([v["gap"] for v in label_gaps.values() if v["gap"] is not None])
        if label_gaps
        else 0
    )
    return {"overall_gap": round(float(overall_gap), 4), "per_label": label_gaps}


def print_gaps(name, emb_matrix, cls_labels, asp_labels):
    print(f"\n  --- {name} embedding ({emb_matrix.shape[1]} dims) ---")
    gc = intra_inter_gap(emb_matrix, cls_labels, CLASSES)
    ga = intra_inter_gap(emb_matrix, asp_labels, ASPECTS)
    print(f"  Class gap:  {gc['overall_gap']}")
    print(f"  Aspect gap: {ga['overall_gap']}")
    for label, gap in sorted(
        gc["per_label"].items(), key=lambda x: (x[1]["gap"] or 0), reverse=True
    )[:5]:
        print(
            f"    {label:8s} intra={gap['intra']:.4f} inter={gap['inter']:.4f} gap={gap['gap']:.4f} (n={gap['n_members']})"
        )
    for label, gap in sorted(
        ga["per_label"].items(), key=lambda x: (x[1]["gap"] or 0), reverse=True
    )[:5]:
        print(
            f"    {label:8s} intra={gap['intra']:.4f} inter={gap['inter']:.4f} gap={gap['gap']:.4f} (n={gap['n_members']})"
        )
    return gc, ga


# Embed only the 22-character subset
n_comp = 6  # 22 chars → 6-d embedding is reasonable
adj_subset = adj_normed[has_data][:, has_data]
emb_subset = spectral_embed(adj_subset, n_components=n_comp)
emb_svd_subset = also_do_svd(adj_subset, n_comp=n_comp)

# Full 32-dim matrix for reference (but don't use for similarity — zero rows corrupt it)
emb_full = spectral_embed(adj_normed, n_components=n_comp)
emb_full_svd = also_do_svd(adj_normed, n_comp=n_comp)

print("\n" + "=" * 60)
print("Graph Embedding Similarity (22-char subset)")
print("=" * 60)

# Subset labels
sub_idx = [i for i in range(len(char_names)) if has_data[i]]
cls_sub = [class_labels[i] for i in sub_idx]
asp_sub = [aspect_labels[i] for i in sub_idx]
char_sub = [char_names[i] for i in sub_idx]

gc_spec, ga_spec = print_gaps("spectral", emb_subset, cls_sub, asp_sub)
gc_svd, ga_svd = print_gaps("SVD", emb_svd_subset, cls_sub, asp_sub)

print("\n  For comparison — full 32-char matrix (zero-row contamination):")
print_gaps("spectral (full)", emb_full, class_labels, aspect_labels)
print_gaps("SVD (full)", emb_full_svd, class_labels, aspect_labels)


# --- CV on embedding features ---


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

    mean_acc = round(float(np.mean(fold_accs)), 4) if fold_accs else None
    print(f"  CV {name}: {mean_acc} (baseline ~{1 / len(all_labels):.3f})")
    return mean_acc


print("\n  CV accuracy on spectral embeddings (22-char subset):")
cv_class_spec = cv_accuracy(emb_subset, cls_sub, CLASSES, "class (spectral)")
cv_aspect_spec = cv_accuracy(emb_subset, asp_sub, ASPECTS, "aspect (spectral)")

print("\n  CV accuracy on SVD embeddings (22-char subset):")
cv_class_svd = cv_accuracy(emb_svd_subset, cls_sub, CLASSES, "class (SVD)")
cv_aspect_svd = cv_accuracy(emb_svd_subset, asp_sub, ASPECTS, "aspect (SVD)")


# --- Save ---

output = {
    "method": "graph_embeddings",
    "n_characters": len(char_names),
    "characters_with_data": char_has_data,
    "characters_without_data": char_no_data,
    "n_components": n_comp,
    "characters_in_subset": char_sub,
    "spectral_embedding_subset": emb_subset.tolist(),
    "svd_embedding_subset": emb_svd_subset.tolist(),
    "class_gap_spectral_subset": gc_spec,
    "aspect_gap_spectral_subset": ga_spec,
    "class_gap_svd_subset": gc_svd,
    "aspect_gap_svd_subset": ga_svd,
    "class_gap_spectral_full": intra_inter_gap(emb_full, class_labels, CLASSES),
    "aspect_gap_spectral_full": intra_inter_gap(emb_full, aspect_labels, ASPECTS),
    "class_gap_svd_full": intra_inter_gap(emb_full_svd, class_labels, CLASSES),
    "aspect_gap_svd_full": intra_inter_gap(emb_full_svd, aspect_labels, ASPECTS),
    "cv_class_spectral": cv_class_spec,
    "cv_aspect_spectral": cv_aspect_spec,
    "cv_class_svd": cv_class_svd,
    "cv_aspect_svd": cv_aspect_svd,
}

with open(GENERATED_DIR / "graph_embeddings_results.json", "w") as f:
    json.dump(output, f, indent=2, default=str)
print("\n  Results saved to graph_embeddings_results.json")
