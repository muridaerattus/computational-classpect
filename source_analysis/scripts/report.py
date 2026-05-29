import json
from collections import defaultdict

from source_analysis.config import (
    ASPECTS,
    CANON_CHARACTERS,
    CLASSES,
    GENERATED_DIR,
    PREDICTIONS_PATH,
    REPORT_PATH,
)


def load_predictions() -> dict:
    with open(PREDICTIONS_PATH) as f:
        return json.load(f)


def compute_confusion(predictions: list[dict], valid_labels: list[str]) -> dict:
    label_set = set(valid_labels)
    matrix = {lb: {other: 0 for other in sorted(label_set)} for lb in sorted(label_set)}
    for p in predictions:
        exp = p["expected"]
        pred = p["predicted"]
        if exp in label_set and pred in label_set:
            matrix[exp][pred] += 1
    return matrix


def generate_report() -> dict:
    print("Loading predictions...")
    data = load_predictions()
    predictions = data["predictions"]

    if not predictions:
        print("No predictions found.")
        return {"error": "no_predictions"}

    targets = ["class", "aspect"]
    classifier_names = sorted(set(p["classifier"] for p in predictions))

    by_target_and_clf: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in predictions:
        by_target_and_clf[(p["target"], p["classifier"])].append(p)

    results = {}
    for target in targets:
        valid_labels = CLASSES if target == "class" else ASPECTS
        for clf_name in classifier_names:
            key = (target, clf_name)
            preds = by_target_and_clf.get(key, [])
            if not preds:
                continue

            correct = sum(1 for p in preds if p["correct"])
            total = len(preds)
            accuracy = correct / total if total else 0

            confusion = compute_confusion(preds, valid_labels)
            per_character = defaultdict(lambda: {"correct": 0, "total": 0})
            for p in preds:
                char = p["character"]
                per_character[char]["total"] += 1
                if p["correct"]:
                    per_character[char]["correct"] += 1

            char_accuracies = {}
            for char, counts in sorted(per_character.items()):
                char_accuracies[char] = (
                    counts["correct"] / counts["total"] if counts["total"] else 0
                )

            results[f"{target}_{clf_name}"] = {
                "target": target,
                "classifier": clf_name,
                "accuracy": round(accuracy, 4),
                "correct": correct,
                "total": total,
                "per_character_accuracy": char_accuracies,
                "confusion_matrix": confusion,
            }

            print(f"  {target:6s} | {clf_name:25s} | acc={accuracy:.4f} ({correct}/{total})")

    title_results = {}
    if predictions:

        def title_key(p):
            return (
                p["character"],
                p["classifier"],
                p.get("fold", 0),
            )

        grouped = defaultdict(list)
        for p in predictions:
            grouped[title_key(p)].append(p)

        for clf_name in classifier_names:
            title_correct = 0
            title_total = 0
            seen_chars = set()

            for p in predictions:
                if p["classifier"] != clf_name:
                    continue
                seen_chars.add(p["character"])

            for char in seen_chars:
                char_preds = [
                    p for p in predictions if p["character"] == char and p["classifier"] == clf_name
                ]
                class_pred = next(
                    (p["predicted"] for p in char_preds if p["target"] == "class"),
                    None,
                )
                aspect_pred = next(
                    (p["predicted"] for p in char_preds if p["target"] == "aspect"),
                    None,
                )
                if class_pred and aspect_pred:
                    expected_class, expected_aspect = CANON_CHARACTERS[char]
                    title_correct += class_pred == expected_class and aspect_pred == expected_aspect
                    title_total += 1

            title_acc = title_correct / title_total if title_total else 0
            title_results[clf_name] = {
                "accuracy": round(title_acc, 4),
                "correct": title_correct,
                "total": title_total,
            }
            print(
                f"  title   | {clf_name:25s} | acc={title_acc:.4f} ({title_correct}/{title_total})"
            )

    print("\n--- Best scores ---")
    for target in targets:
        best_acc = 0
        best_clf = ""
        for clf_name in classifier_names:
            key = f"{target}_{clf_name}"
            if key in results and results[key]["accuracy"] > best_acc:
                best_acc = results[key]["accuracy"]
                best_clf = clf_name
        if best_clf:
            print(f"  Best {target}: {best_clf} @ {best_acc:.4f}")

    report = {
        "results": results,
        "title_accuracy": title_results,
        "n_predictions": len(predictions),
        "classifiers": classifier_names,
        "targets": targets,
        "previous_best": {
            "class": 0.324,
            "aspect": 0.394,
            "title": 0.127,
        },
    }
    return report


def main() -> None:
    report = generate_report()
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
