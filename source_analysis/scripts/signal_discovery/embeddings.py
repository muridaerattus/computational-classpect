import json
import os

import numpy as np
from openai import OpenAI
from sklearn.manifold import TSNE

from source_analysis.config import (
    ASPECTS,
    CANON_CHARACTERS,
    CLASSES,
    CORPUS_PATH,
    GENERATED_DIR,
)

GENERATED_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = "Qwen3-Embedding-8B-GGUF"
MAX_CHARS = 12000


def load_corpus() -> dict:
    with open(CORPUS_PATH) as f:
        return json.load(f)


def build_class_map() -> dict[str, str]:
    return {name: cls for name, (cls, asp) in CANON_CHARACTERS.items()}


def build_aspect_map() -> dict[str, str]:
    return {name: asp for name, (cls, asp) in CANON_CHARACTERS.items()}


def get_embeddings(
    texts: list[str],
    client: OpenAI,
    label: str = "",
) -> list[list[float]]:
    truncated = [t[:MAX_CHARS] for t in texts]
    all_embeddings = []

    for i, t in enumerate(truncated):
        # Retry with progressively shorter text if too long for server
        current = t
        for attempt in range(3):
            try:
                resp = client.embeddings.create(
                    model=EMBEDDING_MODEL,
                    input=current,
                )
                all_embeddings.append(resp.data[0].embedding)
                break
            except Exception:
                current = current[: len(current) // 2]
        else:
            print(f"  WARNING: {label} item {i} failed, using zero vector")
            all_embeddings.append([0.0] * 4096)
        if (i + 1) % 4 == 0 or i == len(truncated) - 1:
            print(f"  {label}: embedded {i + 1}/{len(texts)}")
    return all_embeddings


def compute_intra_inter_similarity(
    emb_matrix: np.ndarray,
    labels: list[str],
    group_name: str,
    all_groups: list[str],
) -> dict:
    from sklearn.metrics.pairwise import cosine_similarity

    sim_matrix = cosine_similarity(emb_matrix)
    n = len(labels)
    results = {}

    for g in all_groups:
        idxs = [i for i in range(n) if labels[i] == g]
        other_idxs = [i for i in range(n) if labels[i] != g]
        if len(idxs) < 2:
            intra = None
        else:
            intra_pairs = sim_matrix[np.ix_(idxs, idxs)]
            triu = np.triu_indices_from(intra_pairs, k=1)
            intra = float(np.mean(intra_pairs[triu])) if triu[0].size > 0 else None

        inter_pairs = sim_matrix[np.ix_(idxs, other_idxs)]
        inter = float(np.mean(inter_pairs)) if inter_pairs.size > 0 else None

        results[g] = {
            "intra_similarity": intra,
            "inter_similarity": inter,
            "gap": (intra - inter) if (intra is not None and inter is not None) else None,
            "n_members": len(idxs),
        }

    overall_intra = []
    overall_inter = []
    for g in all_groups:
        idxs = [i for i in range(n) if labels[i] == g]
        other_idxs = [i for i in range(n) if labels[i] != g]
        if len(idxs) >= 2:
            intra_pairs = sim_matrix[np.ix_(idxs, idxs)]
            triu = np.triu_indices_from(intra_pairs, k=1)
            if triu[0].size > 0:
                overall_intra.extend(list(intra_pairs[triu]))
        inter_pairs = sim_matrix[np.ix_(idxs, other_idxs)]
        overall_inter.extend(list(inter_pairs.flatten()))

    mean_intra = float(np.mean(overall_intra)) if overall_intra else None
    mean_inter = float(np.mean(overall_inter)) if overall_inter else None

    return {
        "per_group": results,
        "overall_mean_intra": mean_intra,
        "overall_mean_inter": mean_inter,
        f"overall_gap_{group_name}": (mean_intra - mean_inter)
        if (mean_intra is not None and mean_inter is not None)
        else None,
    }


def plot_tsne(
    emb_matrix: np.ndarray,
    labels: list[str],
    group_name: str,
    title: str,
    output_path: str,
):
    perplexity = min(30, emb_matrix.shape[0] - 1)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, max_iter=1000)
    proj = tsne.fit_transform(emb_matrix)

    unique_labels = sorted(set(labels))
    {lb: i for i, lb in enumerate(unique_labels)}

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 10))
    for lb in unique_labels:
        idxs = [i for i, x in enumerate(labels) if x == lb]
        ax.scatter(proj[idxs, 0], proj[idxs, 1], label=lb, s=80, alpha=0.7)

    for i, name in enumerate(labels):
        short = name.split()[0] if " " in name else name
        ax.annotate(
            short,
            (proj[i, 0], proj[i, 1]),
            fontsize=7,
            alpha=0.8,
            xytext=(3, 3),
            textcoords="offset points",
        )

    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=8, loc="best", ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  t-SNE saved to {output_path}")


def main():
    print("Loading corpus...")
    corpus = load_corpus()
    characters_data = corpus["characters"]
    char_names = sorted(characters_data.keys())
    print(f"  {len(char_names)} characters")

    full_texts = [characters_data[n]["full_text"] for n in char_names]

    print("\nConnecting to embedding server...")
    api_key = os.environ.get("LOCAL_LLM_API_KEY", "")
    api_base = os.environ.get("LOCAL_LLM_API_BASE", "http://localhost:8000/v1")
    client = OpenAI(api_key=api_key, base_url=api_base)

    print(f"Model: {EMBEDDING_MODEL}")
    print(f"Generating {len(char_names)} full-text embeddings...")
    full_embeddings = get_embeddings(full_texts, client, label="full")
    emb_matrix = np.array(full_embeddings)
    print(f"  Embedding matrix shape: {emb_matrix.shape}")

    class_labels = [build_class_map()[n] for n in char_names]
    aspect_labels = [build_aspect_map()[n] for n in char_names]

    print("\nComputing intra/inter-class similarity...")
    class_sim = compute_intra_inter_similarity(emb_matrix, class_labels, "class", CLASSES)
    aspect_sim = compute_intra_inter_similarity(emb_matrix, aspect_labels, "aspect", ASPECTS)

    print("\n=== Class Signal ===")
    print(f"  Mean intra-class similarity: {class_sim['overall_mean_intra']:.4f}")
    print(f"  Mean inter-class similarity: {class_sim['overall_mean_inter']:.4f}")
    print(f"  Gap: {class_sim['overall_gap_class']:.4f}")
    for cls in sorted(class_sim["per_group"].keys()):
        g = class_sim["per_group"][cls]
        intra_str = f"{g['intra_similarity']:.4f}" if g["intra_similarity"] is not None else "N/A"
        gap_str = f"{g['gap']:.4f}" if g["gap"] is not None else "N/A"
        print(f"    {cls:8s} | intra={intra_str} | gap={gap_str} | n={g['n_members']}")

    print("\n=== Aspect Signal ===")
    print(f"  Mean intra-aspect similarity: {aspect_sim['overall_mean_intra']:.4f}")
    print(f"  Mean inter-aspect similarity: {aspect_sim['overall_mean_inter']:.4f}")
    print(f"  Gap: {aspect_sim['overall_gap_aspect']:.4f}")
    for asp in sorted(aspect_sim["per_group"].keys()):
        g = aspect_sim["per_group"][asp]
        intra_str = f"{g['intra_similarity']:.4f}" if g["intra_similarity"] is not None else "N/A"
        gap_str = f"{g['gap']:.4f}" if g["gap"] is not None else "N/A"
        print(f"    {asp:8s} | intra={intra_str} | gap={gap_str} | n={g['n_members']}")

    print("\nGenerating t-SNE plots...")
    tsne_dir = GENERATED_DIR / "plots"
    tsne_dir.mkdir(parents=True, exist_ok=True)
    plot_tsne(
        emb_matrix,
        class_labels,
        "class",
        "Character Dialogue Embeddings — Colored by Class",
        tsne_dir / "embeddings_tsne_class.png",
    )
    plot_tsne(
        emb_matrix,
        aspect_labels,
        "aspect",
        "Character Dialogue Embeddings — Colored by Aspect",
        tsne_dir / "embeddings_tsne_aspect.png",
    )

    print("\nSaving results...")
    output = {
        "n_characters": len(char_names),
        "embedding_dim": emb_matrix.shape[1],
        "embedding_model": EMBEDDING_MODEL,
        "characters": char_names,
        "class_labels": class_labels,
        "aspect_labels": aspect_labels,
        "class_similarity": class_sim,
        "aspect_similarity": aspect_sim,
    }

    with open(GENERATED_DIR / "embedding_clusters.json", "w") as f:
        json.dump(output, f, indent=2)

    with open(GENERATED_DIR / "embeddings.json", "w") as f:
        data = {
            "model": EMBEDDING_MODEL,
            "characters": char_names,
            "embeddings": full_embeddings,
        }
        json.dump(data, f, indent=2)

    print(f"\nResults saved to {GENERATED_DIR / 'embedding_clusters.json'}")
    print(f"Embeddings saved to {GENERATED_DIR / 'embeddings.json'}")


if __name__ == "__main__":
    main()
