import json
import math
import os
import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer

from source_analysis.config import (
    ASPECT_FEATURE_NAMES,
    CORPUS_PATH,
    FEATURE_NAMES,
    GENERATED_DIR,
    N_FOLDS,
    TFIDF_FEATURES_PATH,
    TFIDF_MAX_DF,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
)


def load_corpus() -> dict:
    with open(CORPUS_PATH) as f:
        return json.load(f)


def extract_tfidf_features(corpus: dict) -> dict:
    characters_data = corpus["characters"]
    char_names = sorted(characters_data.keys())

    full_texts = [characters_data[name]["full_text"] for name in char_names]

    print("Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        max_df=TFIDF_MAX_DF,
        min_df=TFIDF_MIN_DF,
        stop_words="english",
    )
    full_matrix = vectorizer.fit_transform(full_texts)
    feature_names = vectorizer.get_feature_names_out().tolist()

    print(f"  Vocabulary size: {len(feature_names)}")
    print(f"  Full matrix shape: {full_matrix.shape}")

    full_features = {}
    for i, name in enumerate(char_names):
        row = full_matrix[i]
        nonzero_indices = row.nonzero()[1]
        features = {feature_names[j]: float(row[0, j]) for j in nonzero_indices}
        full_features[name] = features

    per_act_features = {}
    for name in char_names:
        per_act = characters_data[name].get("per_act_text", {})
        act_vectors = {}
        for act, text in sorted(per_act.items()):
            vec = vectorizer.transform([text])
            row = vec[0]
            nonzero_indices = row.nonzero()[1]
            act_vectors[act] = {feature_names[j]: float(row[0, j]) for j in nonzero_indices}
        if act_vectors:
            per_act_features[name] = act_vectors

    return {
        "n_characters": len(char_names),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "full_tfidf": full_features,
        "per_act_tfidf": per_act_features,
    }


def extract_linguistic_features(corpus: dict) -> dict:
    characters_data = corpus["characters"]
    linguistic = {}
    for name in sorted(characters_data.keys()):
        full_text = characters_data[name]["full_text"]
        lines = full_text.split("\n")

        utterance_lengths = [len(line) for line in lines if line.strip()]

        total_chars = sum(len(line) for line in lines)
        upper_chars = sum(sum(1 for c in line if c.isupper()) for line in lines)
        upper_ratio = upper_chars / total_chars if total_chars > 0 else 0

        question_count = sum(1 for line in lines if "?" in line)
        question_ratio = question_count / len(lines) if lines else 0

        exclaim_count = sum(1 for line in lines if "!" in line)
        exclaim_ratio = exclaim_count / len(lines) if lines else 0

        words = full_text.split()
        avg_word_len = sum(len(w) for w in words) / len(words) if words else 0

        words_lower = full_text.lower().split()
        word_counts = Counter(words_lower)
        vocab_richness = len(word_counts) / len(words_lower) if words_lower else 0

        ttr = len({w.lower() for w in words}) / len(words) if words else 0

        linguistic[name] = {
            "avg_utterance_length": (
                sum(utterance_lengths) / len(utterance_lengths) if utterance_lengths else 0
            ),
            "max_utterance_length": max(utterance_lengths) if utterance_lengths else 0,
            "capital_ratio": round(upper_ratio, 4),
            "question_ratio": round(question_ratio, 4),
            "exclamation_ratio": round(exclaim_ratio, 4),
            "avg_word_length": round(avg_word_len, 4),
            "vocab_richness": round(vocab_richness, 4),
            "type_token_ratio": round(ttr, 4),
            "n_lines": len(lines),
            "n_words": len(words),
        }
    return linguistic


def _extract_content_from_response(resp_data: dict) -> str:
    msg = resp_data["choices"][0]["message"]
    content = msg.get("content", "")
    reasoning = msg.get("reasoning_content", "")
    if content and content.strip():
        return content
    if reasoning and reasoning.strip():
        return reasoning
    return content


def extract_llm_traits(corpus: dict) -> dict:
    characters_data = corpus["characters"]
    api_base = os.environ.get("LOCAL_LLM_API_BASE", "http://localhost:8000/v1")
    api_key = os.environ.get("LOCAL_LLM_API_KEY", "")
    model = os.environ.get("LOCAL_LLM_MODEL", "Qwen3.6-35B-A3B-MTP-GGUF")

    if not api_key:
        print("LOCAL_LLM_API_KEY not set; skipping LLM trait extraction")
        return {}

    print(f"Extracting LLM traits (model={model}, base={api_base})...")

    import ssl
    import urllib.request

    trait_fields_text = ", ".join(FEATURE_NAMES)

    results = {}
    ctx = ssl.create_default_context()

    for name in sorted(characters_data.keys()):
        text = characters_data[name]["full_text"]
        excerpt = text[:3000]

        prompt = (
            f"From {name}'s Homestuck dialogue below, rate them 1-5 "
            f"on: {trait_fields_text}.\nDialogue:\n{excerpt}\nReturn JSON only."
        )

        payload = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 4096,
            }
        ).encode()

        req = urllib.request.Request(
            f"{api_base}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )

        try:
            resp = urllib.request.urlopen(req, context=ctx, timeout=600)
            resp_data = json.loads(resp.read().decode())
            raw = _extract_content_from_response(resp_data)

            json_match = re.search(r"\{[^{}]*\}", raw)
            if json_match:
                traits = json.loads(json_match.group())
                validated = {}
                for fn in FEATURE_NAMES:
                    val = traits.get(fn, 3)
                    if isinstance(val, int | float) and 1 <= val <= 5:
                        validated[fn] = int(round(val))
                    else:
                        validated[fn] = 3
                results[name] = validated
                print(f"  {name}: traits extracted")
            else:
                print(f"  {name}: no JSON in response, using defaults")
                results[name] = {fn: 3 for fn in FEATURE_NAMES}
        except Exception as e:
            print(f"  {name}: LLM request failed ({e}), using defaults")
            results[name] = {fn: 3 for fn in FEATURE_NAMES}

    print(f"LLM traits extracted for {len(results)} characters")
    return results


def extract_llm_aspect_traits(corpus: dict) -> dict:
    characters_data = corpus["characters"]
    api_base = os.environ.get("LOCAL_LLM_API_BASE", "http://localhost:8000/v1")
    api_key = os.environ.get("LOCAL_LLM_API_KEY", "")
    model = os.environ.get("LOCAL_LLM_MODEL", "Qwen3.6-35B-A3B-MTP-GGUF")

    if not api_key:
        print("LOCAL_LLM_API_KEY not set; skipping aspect trait extraction")
        return {}

    print(f"Extracting ASPECT-specific LLM traits (model={model}, base={api_base})...")

    import ssl
    import urllib.request

    trait_fields_text = ", ".join(ASPECT_FEATURE_NAMES)

    results = {}
    ctx = ssl.create_default_context()

    for name in sorted(characters_data.keys()):
        text = characters_data[name]["full_text"]
        excerpt = text[:3000]

        prompt = (
            f"From {name}'s Homestuck dialogue below, rate them 1-5 "
            f"on ASPECT-RELEVANT traits: {trait_fields_text}.\n"
            f"These measure thematic/narrative role, not personality.\n"
            f"Dialogue:\n{excerpt}\nReturn JSON only."
        )

        payload = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 4096,
            }
        ).encode()

        req = urllib.request.Request(
            f"{api_base}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )

        try:
            resp = urllib.request.urlopen(req, context=ctx, timeout=600)
            resp_data = json.loads(resp.read().decode())
            raw = _extract_content_from_response(resp_data)

            json_match = re.search(r"\{[^{}]*\}", raw)
            if json_match:
                traits = json.loads(json_match.group())
                validated = {}
                for fn in ASPECT_FEATURE_NAMES:
                    val = traits.get(fn, 3)
                    if isinstance(val, int | float) and 1 <= val <= 5:
                        validated[fn] = int(round(val))
                    else:
                        validated[fn] = 3
                results[name] = validated
                print(f"  {name}: aspect traits extracted")
            else:
                print(f"  {name}: no JSON in response, using defaults")
                results[name] = {fn: 3 for fn in ASPECT_FEATURE_NAMES}
        except Exception as e:
            print(f"  {name}: LLM request failed ({e}), using defaults")
            results[name] = {fn: 3 for fn in ASPECT_FEATURE_NAMES}

    print(f"Aspect traits extracted for {len(results)} characters")
    return results


def build_grouped_cv_splits(corpus: dict, n_folds: int = N_FOLDS) -> list[dict]:
    characters_data = corpus["characters"]
    char_names = sorted(characters_data.keys())
    n_chars = len(char_names)

    fold_size = math.ceil(n_chars / n_folds)
    folds = []
    for fold_idx in range(n_folds):
        start = fold_idx * fold_size
        end = min(start + fold_size, n_chars)
        dev_names = char_names[start:end]
        train_names = [n for n in char_names if n not in dev_names]
        folds.append(
            {
                "fold": fold_idx,
                "train": train_names,
                "dev": dev_names,
            }
        )
    return folds


def save_intermediate(output: dict, label: str) -> None:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    with open(TFIDF_FEATURES_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  [saved after {label}]")


def main() -> None:
    print("Loading corpus...")
    corpus = load_corpus()
    print(f"  {corpus['n_characters_with_data']} characters in corpus")

    print("\n--- TF-IDF Feature Extraction ---")
    tfidf_features = extract_tfidf_features(corpus)

    print("\n--- Linguistic Feature Extraction ---")
    linguistic = extract_linguistic_features(corpus)

    print("\n--- Grouped CV Splits ---")
    splits = build_grouped_cv_splits(corpus)
    for s in splits:
        print(f"  Fold {s['fold']}: train={len(s['train'])}, dev={len(s['dev'])}")
        print(f"    dev: {s['dev']}")

    output = {
        "n_characters": len(tfidf_features["full_tfidf"]),
        "n_tfidf_features": tfidf_features["n_features"],
        "tfidf_feature_names": tfidf_features["feature_names"],
        "full_tfidf": tfidf_features["full_tfidf"],
        "per_act_tfidf": tfidf_features["per_act_tfidf"],
        "linguistic": linguistic,
        "llm_traits": {},
        "llm_aspect_traits": {},
        "cv_splits": splits,
    }
    save_intermediate(output, "tfidf+linguistic")

    print("\n--- LLM Trait Extraction (Personality) ---")
    llm_traits = extract_llm_traits(corpus)
    output["llm_traits"] = llm_traits
    save_intermediate(output, "personality traits")

    print("\n--- LLM Trait Extraction (Aspect-Specific) ---")
    llm_aspect_traits = extract_llm_aspect_traits(corpus)
    output["llm_aspect_traits"] = llm_aspect_traits
    save_intermediate(output, "aspect traits")

    print(f"\nFeatures saved to {TFIDF_FEATURES_PATH} (final)")


if __name__ == "__main__":
    main()
