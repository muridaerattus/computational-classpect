"""Option B: LLM Narrative Profiles → Embedding.

For each of the 32 characters, ask the LLM an open-ended question about their
narrative role in Homestuck. No hand-picked dimensions, no rubric — the LLM
chooses what's salient. Then embed the free-form response and check whether
same-class/aspect characters cluster together.

This is the most robust test: if the LLM's holistic understanding of each
character's role doesn't encode class/aspect, then no text-based approach will.
"""

import json
import math
import os

import numpy as np
from openai import OpenAI
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from source_analysis.config import (
    ASPECTS,
    CANON_CHARACTERS,
    CANON_NAMES,
    CLASSES,
    CORPUS_PATH,
    GENERATED_DIR,
    N_FOLDS,
)

GENERATED_DIR.mkdir(parents=True, exist_ok=True)

api_key = os.environ.get("LOCAL_LLM_API_KEY", "")
api_base = os.environ.get("LOCAL_LLM_API_BASE", "http://localhost:8000/v1")
chat_model = os.environ.get("LOCAL_LLM_MODEL", "Qwen3.6-35B-A3B-MTP-GGUF")
embed_model = "Qwen3-Embedding-8B-GGUF"

client = OpenAI(api_key=api_key, base_url=api_base)
MAX_DIALOGUE_CHARS = 4000


def get_embedding(text: str) -> list[float]:
    for attempt in range(3):
        try:
            resp = client.embeddings.create(
                model=embed_model,
                input=text[:12000],
            )
            return resp.data[0].embedding
        except Exception:
            text = text[: len(text) // 2]
    return [0.0] * 4096


def generate_narrative_profile(
    char_name: str, dialogue_sample: str, acts: list[str], top_cooc: list[str]
) -> str:
    cooc_items = sorted(top_cooc.items(), key=lambda x: -x[1]) if top_cooc else []
    cooc_str = ", ".join(f"{name}({n})" for name, n in cooc_items[:10]) if cooc_items else "(none)"
    acts_str = ", ".join(acts) if acts else "unknown"

    # Truncate dialogue to a reasonable sample
    if len(dialogue_sample) > MAX_DIALOGUE_CHARS:
        dialogue_sample = dialogue_sample[:MAX_DIALOGUE_CHARS] + "\n...[truncated]"

    prompt = (
        f"Character: {char_name} (from the webcomic Homestuck)\n"
        f"Appears in acts: {acts_str}\n"
        f"Key interactions with: {cooc_str}\n\n"
        f"Dialogue sample:\n{dialogue_sample}\n\n"
        f"Based on the above information, describe this character's role in the story of Homestuck.\n"
        f"What narrative function do they serve? What do they do? What happens to them?\n"
        f"Write 2-3 paragraphs. Be specific and grounded in the text."
    )

    resp = client.chat.completions.create(
        model=chat_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=4096,
    )
    msg = resp.choices[0].message
    content = msg.content or ""
    # Some reasoning models put content in reasoning_content field
    if not content:
        rc = getattr(msg, "reasoning_content", "") or ""
        # Extract the last paragraph as content if reasoning is present
        paragraphs = rc.split("\n\n")
        if len(paragraphs) > 1:
            content = paragraphs[-1]
    return content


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
    print(f"    CV {name}: {mean_acc} (baseline ~{1 / len(all_labels):.3f})")
    return mean_acc


def main():
    print("=" * 60)
    print("Option B: LLM Narrative Profiles")
    print("=" * 60)

    with open(CORPUS_PATH) as f:
        corpus = json.load(f)
    chars_data = corpus["characters"]

    char_names = list(CANON_NAMES)

    # --- Step 1: Generate narrative profiles ---
    profiles_path = GENERATED_DIR / "narrative_profiles.json"
    if profiles_path.exists():
        print("\nLoading cached narrative profiles...")
        with open(profiles_path) as f:
            profiles = json.load(f)
        print(f"  Loaded {len(profiles)} profiles")
    else:
        print(f"\nGenerating narrative profiles for {len(char_names)} characters...")
        profiles = {}
        for i, name in enumerate(char_names):
            c = chars_data.get(name, {})
            dialogue = c.get("full_text", "")
            acts = c.get("acts", [])
            top_cooc = c.get("top_cooccurrence", [])

            print(f"  [{i + 1}/{len(char_names)}] {name}...", end=" ", flush=True)
            profile = generate_narrative_profile(name, dialogue, acts, top_cooc)
            profiles[name] = profile
            print(f"({len(profile)} chars)")

            if (i + 1) % 8 == 0:
                print("  --- checkpoint ---")

        with open(profiles_path, "w") as f:
            json.dump(profiles, f, indent=2)
        print(f"\n  Profiles saved to {profiles_path}")

    # Show a sample
    sample_name = char_names[0]
    print(f"\n  Sample profile ({sample_name}):")
    print(f"  {profiles[sample_name][:300]}...")

    # --- Step 2: Embed profiles ---
    emb_path = GENERATED_DIR / "narrative_embeddings.json"
    if emb_path.exists():
        print("\nLoading cached embeddings...")
        with open(emb_path) as f:
            embeddings_dict = json.load(f)
        emb_matrix = np.array([embeddings_dict[n] for n in char_names])
        print(f"  Loaded {emb_matrix.shape[0]} embeddings, {emb_matrix.shape[1]} dims")
    else:
        print(f"\nEmbedding {len(char_names)} narrative profiles...")
        emb_matrix = np.zeros((len(char_names), 4096))
        for i, name in enumerate(char_names):
            text = profiles.get(name, "")
            emb = get_embedding(text)
            emb_matrix[i] = emb
            if (i + 1) % 4 == 0:
                print(f"  [{i + 1}/{len(char_names)}]")

        # Save
        embeddings_dict = {n: emb_matrix[i].tolist() for i, n in enumerate(char_names)}
        with open(emb_path, "w") as f:
            json.dump(embeddings_dict, f, indent=2, default=str)
        print(f"\n  Embeddings saved to {emb_path}")

    class_labels = [CANON_CHARACTERS[n][0] for n in char_names]
    aspect_labels = [CANON_CHARACTERS[n][1] for n in char_names]

    print(f"\n  Emb matrix shape: {emb_matrix.shape}")
    print(
        f"  First 5 dims variance: {[round(float(np.var(emb_matrix[:, i])), 4) for i in range(5)]}"
    )

    # --- Step 3: Intra/inter similarity ---
    print("\n  Narrative Profile Embedding Similarity:")
    gc = intra_inter_gap(emb_matrix, class_labels, CLASSES)
    ga = intra_inter_gap(emb_matrix, aspect_labels, ASPECTS)
    print(f"    Class gap:  {gc['overall_gap']}")
    print(f"    Aspect gap: {ga['overall_gap']}")
    for label, gap in sorted(
        gc["per_label"].items(), key=lambda x: (x[1]["gap"] or 0), reverse=True
    )[:5]:
        print(
            f"      {label:8s} intra={gap['intra']:.4f} inter={gap['inter']:.4f} gap={gap['gap']:.4f} (n={gap['n_members']})"
        )
    for label, gap in sorted(
        ga["per_label"].items(), key=lambda x: (x[1]["gap"] or 0), reverse=True
    )[:5]:
        print(
            f"      {label:8s} intra={gap['intra']:.4f} inter={gap['inter']:.4f} gap={gap['gap']:.4f} (n={gap['n_members']})"
        )

    # --- Step 4: CV on narrative embedding features (PCA-reduced) ---
    from sklearn.decomposition import PCA

    # Reduce to 8 dims for LR (4096 > 32 samples)
    pca = PCA(n_components=min(8, len(char_names) - 1))
    emb_pca = pca.fit_transform(emb_matrix)
    print(f"\n  Explained variance by 8 PCA components: {sum(pca.explained_variance_ratio_):.3f}")

    print("\n  CV accuracy on narrative embedding (PCA 8-dim):")
    cv_class = cv_accuracy(emb_pca, class_labels, CLASSES, "class")
    cv_aspect = cv_accuracy(emb_pca, aspect_labels, ASPECTS, "aspect")

    # Also try on raw 4096-dim with no reduction
    print("\n  CV accuracy on raw 4096-dim narrative embeddings:")
    cv_class_raw = cv_accuracy(emb_matrix, class_labels, CLASSES, "class (raw)")
    cv_aspect_raw = cv_accuracy(emb_matrix, aspect_labels, ASPECTS, "aspect (raw)")

    # --- Save ---
    output = {
        "method": "narrative_profiles",
        "n_characters": len(char_names),
        "class_gap": gc,
        "aspect_gap": ga,
        "pca_explained_variance": sum(pca.explained_variance_ratio_),
        "cv_class_pca": cv_class,
        "cv_aspect_pca": cv_aspect,
        "cv_class_raw": cv_class_raw,
        "cv_aspect_raw": cv_aspect_raw,
    }

    with open(GENERATED_DIR / "narrative_profiles_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print("\n  Results saved to narrative_profiles_results.json")


if __name__ == "__main__":
    main()
