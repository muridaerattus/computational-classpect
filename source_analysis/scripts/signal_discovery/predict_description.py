import json
import os
import re

from source_analysis.config import (
    ASPECTS,
    CANON_CHARACTERS,
    CLASSES,
    CORPUS_PATH,
    GENERATED_DIR,
)

GENERATED_DIR.mkdir(parents=True, exist_ok=True)

try:
    import dspy

    DSPY_AVAILABLE = True
except ImportError:
    DSPY_AVAILABLE = False


def load_definitions():
    with open(GENERATED_DIR / "class_definitions.json") as f:
        class_data = json.load(f)
    with open(GENERATED_DIR / "aspect_definitions.json") as f:
        aspect_data = json.load(f)
    return class_data, aspect_data


def load_corpus():
    with open(CORPUS_PATH) as f:
        return json.load(f)


def build_description_from_centroid(char_name: str, is_class: bool) -> str:
    """Generate a linguistic profile from a character's feature centroid
    for use as a free-text description."""
    with open(GENERATED_DIR / "feature_mining_results.json") as f:
        data = json.load(f)
    features = data["character_features"]
    if char_name not in features:
        return ""

    feat = features[char_name]
    cls_label, asp_label = CANON_CHARACTERS[char_name]

    # Find top positive and negative deviations
    all_feats = sorted(feat.items(), key=lambda x: abs(x[1]), reverse=True)
    pos = [f for f in all_feats if f[1] > 0][:8]
    neg = [f for f in all_feats if f[1] < 0][:8]

    lines = ["Linguistic profile (vs corpus average):"]
    for name, val in pos:
        lines.append(f"  Above average in {name}")
    for name, val in neg:
        lines.append(f"  Below average in {name}")
    lines.append("")
    lines.append(f"Dialogue count: {feat.get('n_words', 'unknown')} words")
    return "\n".join(lines)


def run_dspy_cv(
    class_defs: dict,
    aspect_defs: dict,
) -> dict:
    """Leave-one-character-out CV using DSPy with Phase 3 definitions as context."""
    api_key = os.environ.get("LOCAL_LLM_API_KEY", "")
    api_base = os.environ.get("LOCAL_LLM_API_BASE", "http://localhost:8000/v1")
    model = os.environ.get("LOCAL_LLM_MODEL", "openai/Qwen3.6-35B-A3B-MTP-GGUF")

    characters = sorted(CANON_CHARACTERS.keys())

    # Build few-shot context: for each class, pick one character to use as example
    def build_few_shot_context(exclude_char: str) -> str:
        context_chars = [c for c in characters if c != exclude_char]
        # Pick 1 per class
        used = set()
        lines = ["## Reference Characters", ""]
        for cls in CLASSES:
            for c in context_chars:
                cl, al = CANON_CHARACTERS[c]
                if cl == cls and c not in used:
                    used.add(c)
                    lines.append(f"- {c} is a {cl} of {al}")
                    break
                if cl == cls:
                    break
        for asp in ASPECTS:
            for c in context_chars:
                cl, al = CANON_CHARACTERS[c]
                if al == asp and c not in used:
                    used.add(c)
                    if c not in [x for x in context_chars if x in used]:
                        pass  # already added
                    break
        return "\n".join(lines)

    if not DSPY_AVAILABLE:
        print("  DSPY not available, skipping")
        return {"error": "DSPy not available"}

    results = []
    for test_char in characters:
        cls_label, asp_label = CANON_CHARACTERS[test_char]

        description = build_description_from_centroid(test_char, False)
        if not description:
            continue

        few_shot = build_few_shot_context(test_char)

        prompt = (
            "You are a Homestuck classpect classifier. Given a character's "
            "linguistic profile and dialogue patterns, predict their Homestuck "
            "class and aspect.\n\n"
            f"Reference characters:\n{few_shot}\n\n"
            f"Character to classify:\n{description}\n\n"
            "Predict their class (one of: Bard, Heir, Knight, Mage, Maid, Page, "
            "Prince, Rogue, Seer, Sylph, Thief, Witch) and aspect (one of: "
            "Blood, Breath, Doom, Heart, Hope, Life, Light, Mind, Rage, Space, "
            "Time, Void).\n"
            "Respond with: CLASS: <class> ASPECT: <aspect>\n"
            "Then a brief explanation."
        )

        lm = dspy.LM(
            model=model,
            api_base=api_base,
            api_key=api_key,
            temperature=0.0,
            max_tokens=256,
            chat_template_kwargs={"enable_thinking": False},
        )

        with dspy.context(lm=lm):
            try:
                response = lm(prompt=prompt)
                text = response[0] if isinstance(response, list) else str(response)

                class_match = re.search(r"CLASS:\s*(\w+)", text)
                aspect_match = re.search(r"ASPECT:\s*(\w+)", text)
                pred_class = class_match.group(1) if class_match else None
                pred_aspect = aspect_match.group(1) if aspect_match else None

                if pred_class and pred_class in CLASSES:
                    class_correct = pred_class == cls_label
                else:
                    class_correct = None

                if pred_aspect and pred_aspect in ASPECTS:
                    aspect_correct = pred_aspect == asp_label
                else:
                    aspect_correct = None

                title_correct = (
                    (class_correct and aspect_correct)
                    if (class_correct is not None and aspect_correct is not None)
                    else None
                )

                results.append(
                    {
                        "character": test_char,
                        "expected_class": cls_label,
                        "expected_aspect": asp_label,
                        "predicted_class": pred_class,
                        "predicted_aspect": pred_aspect,
                        "class_correct": class_correct,
                        "aspect_correct": aspect_correct,
                        "title_correct": title_correct,
                        "raw_response": text,
                    }
                )

                correct_str = ""
                if class_correct is not None:
                    correct_str += f" class={'✓' if class_correct else '✗'}"
                if aspect_correct is not None:
                    correct_str += f" aspect={'✓' if aspect_correct else '✗'}"
                print(
                    f"  {test_char:25s} pred={pred_class or '?'}/{pred_aspect or '?'} exp={cls_label}/{asp_label}{correct_str}"
                )

            except Exception as e:
                print(f"  {test_char}: DSPy error: {e}")
                continue

    # Aggregate
    class_correct = sum(1 for r in results if r["class_correct"] is True)
    aspect_correct = sum(1 for r in results if r["aspect_correct"] is True)
    title_correct = sum(1 for r in results if r["title_correct"] is True)
    total = len(results)

    print("\n=== DSPy CV Results ===")
    print(
        f"  Class accuracy:  {class_correct}/{total} = {class_correct / total:.3f}"
        if total
        else "  N/A"
    )
    print(
        f"  Aspect accuracy: {aspect_correct}/{total} = {aspect_correct / total:.3f}"
        if total
        else "  N/A"
    )
    print(
        f"  Title accuracy:  {title_correct}/{total} = {title_correct / total:.3f}"
        if total
        else "  N/A"
    )

    return {
        "results": results,
        "summary": {
            "total": total,
            "class_correct": class_correct,
            "class_accuracy": round(class_correct / total, 4) if total else 0,
            "aspect_correct": aspect_correct,
            "aspect_accuracy": round(aspect_correct / total, 4) if total else 0,
            "title_correct": title_correct,
            "title_accuracy": round(title_correct / total, 4) if total else 0,
        },
    }


def main():
    print("Loading definitions...")
    class_defs, aspect_defs = load_definitions()

    print("\n=== DSPy Description Classifier (Leave-one-out CV) ===")
    dspy_results = run_dspy_cv(class_defs, aspect_defs)

    print("\nSaving results...")
    output = {
        "dspy_cv": dspy_results,
    }
    with open(GENERATED_DIR / "description_predictions.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"  Saved to {GENERATED_DIR / 'description_predictions.json'}")


if __name__ == "__main__":
    main()
