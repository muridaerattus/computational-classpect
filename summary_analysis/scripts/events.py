"""Step 3: LLM-based event type classification per character.

For each character, collect their adventure log entries + synopsis text
from acts they appear in. Ask the LLM to classify events into categories.
Build per-character 14-dim event vectors.
"""

import json
import os
import re

from openai import OpenAI

from summary_analysis.config import (
    CANON_NAMES,
    EVENT_CATEGORIES,
    GENERATED_DIR,
)

GENERATED_DIR.mkdir(parents=True, exist_ok=True)

api_key = os.environ.get("LOCAL_LLM_API_KEY", "")
api_base = os.environ.get("LOCAL_LLM_API_BASE", "http://localhost:8000/v1")
chat_model = os.environ.get("LOCAL_LLM_MODEL", "Qwen3.6-35B-A3B-MTP-GGUF")

client = OpenAI(api_key=api_key, base_url=api_base)

MAX_EVENT_TEXT_PER_CHAR = 2000
MAX_SYNOPSIS_PER_ACT = 1500


def load_parsed():
    with open(GENERATED_DIR / "parsed_entries.json") as f:
        return json.load(f)


def collect_character_data(parsed, char_name: str):
    """Collect all synopsis and log entries relevant to a character."""
    acts_data = parsed["acts"]
    char_lower = char_name.lower()
    first_name = char_name.split()[0].lower()

    char_logs = []
    relevant_acts = set()

    for act_name, act_data in acts_data.items():
        # Check if any entry mentions this character
        has_char = False
        for entry in act_data["entries"]:
            if char_name in entry.get("characters", []):
                has_char = True
                char_logs.append(
                    {
                        "act": act_name,
                        "date": entry["date"],
                        "page": entry["page"],
                        "title": entry["title"],
                        "actions": entry["actions"],
                    }
                )
        if has_char:
            relevant_acts.add(act_name)

    # Collect synopsis text from relevant acts, filtered to sections
    # that mention the character
    act_synopsis = {}
    for act_name, act_data in acts_data.items():
        if act_name not in relevant_acts:
            continue
        act_texts = []
        for sec in act_data.get("synopsis", []):
            # Only include synopsis sections that mention the character
            text_lower = sec["text"].lower()
            if char_lower in text_lower or first_name in text_lower:
                act_texts.append(sec["text"][:MAX_SYNOPSIS_PER_ACT])
        if act_texts:
            act_synopsis[act_name] = "\n".join(act_texts)

    return char_logs, act_synopsis


def classify_events(char_name: str, char_logs: list, act_synopsis: dict) -> dict:
    """Send to LLM and get event category counts."""
    categories_str = ", ".join(EVENT_CATEGORIES)

    # Build compact log text
    log_lines = []
    for entry in char_logs[:50]:  # limit logs per char
        for action in entry["actions"]:
            log_lines.append(f"[{entry['act']}] {action}")
    log_text = "\n".join(log_lines)[:MAX_EVENT_TEXT_PER_CHAR]

    # Build synopsis text
    synopsis_parts = []
    for act_name, text in sorted(act_synopsis.items()):
        synopsis_parts.append(f"[{act_name}]\n{text[:MAX_SYNOPSIS_PER_ACT]}")
    synopsis_text = "\n\n".join(synopsis_parts)

    prompt = (
        f"Character: {char_name} (from the webcomic Homestuck)\n\n"
        f"Below are event descriptions and story synopses involving this character, "
        f"organized by act. Classify their narrative events into the following categories:\n"
        f"Categories: {categories_str}\n\n"
    )

    if synopsis_text:
        prompt += f"Story synopsis:\n{synopsis_text}\n\n"
    if log_text:
        prompt += f"Page-level events:\n{log_text}\n\n"

    prompt += (
        "Return ONLY a JSON object mapping each category to its count (an integer) for this character.\n"
        'Example: {"death": 2, "transformation": 1, "power_up": 0, ...}\n'
        "Do not include any text before or after the JSON."
    )

    resp = client.chat.completions.create(
        model=chat_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=2048,
    )

    content = resp.choices[0].message.content or ""
    rc = getattr(resp.choices[0].message, "reasoning_content", "") or ""

    return parse_event_response(content, rc, char_name)


def parse_event_response(content: str, reasoning: str, char_name: str) -> dict:
    """Parse LLM response into event counts, with fallback from reasoning_content."""
    import json as json_mod

    def try_parse_json(text: str) -> dict | None:
        json_match = re.search(r"\{[^}]*\}", text, re.DOTALL)
        if json_match:
            try:
                raw = json_mod.loads(json_match.group(0))
                return {cat: int(raw.get(cat, 0)) for cat in EVENT_CATEGORIES}
            except (json_mod.JSONDecodeError, ValueError, TypeError):
                pass
        return None

    # Try content first
    result = try_parse_json(content)
    if result:
        return result

    # Try reasoning_content
    result = try_parse_json(reasoning)
    if result:
        return result

    # Extract from reasoning lines like "-> **discovery** (1)" or "category: number"
    counts = {cat: 0 for cat in EVENT_CATEGORIES}
    for line in reasoning.split("\n"):
        line_lower = line.lower()
        for cat in EVENT_CATEGORIES:
            if cat in line_lower:
                # Try to extract a number from parentheses after the category
                num_match = re.search(rf"{cat}[^)]*\)\s*(\d+)", line_lower)
                if num_match:
                    counts[cat] += int(num_match.group(1))
                else:
                    # Count each mention as 1
                    counts[cat] += 1

    # Cap at reasonable values
    return {cat: min(counts[cat], 50) for cat in EVENT_CATEGORIES}


def main():
    print("=" * 60)
    print("LLM Event Classification")
    print("=" * 60)

    parsed = load_parsed()
    char_names = list(CANON_NAMES)

    results_path = GENERATED_DIR / "event_vectors.json"
    vectors = {}

    # Resume from cache
    if results_path.exists():
        with open(results_path) as f:
            cached = json.load(f)
        if cached.get("characters") == char_names:
            vectors = cached.get("vectors", {})
            print(f"\nResuming from cache ({len(vectors)}/{len(char_names)} done)")

    for i, name in enumerate(char_names):
        if name in vectors:
            continue
        print(f"  [{i + 1}/{len(char_names)}] {name}...", end=" ", flush=True)
        try:
            char_logs, act_synopsis = collect_character_data(parsed, name)
            if not char_logs and not act_synopsis:
                print("no data")
                vectors[name] = {cat: 0 for cat in EVENT_CATEGORIES}
            else:
                counts = classify_events(name, char_logs, act_synopsis)
                vectors[name] = counts
                total = sum(counts.values())
                print(f"{total} events")
        except Exception as e:
            print(f"ERROR: {e}")
            vectors[name] = {cat: 0 for cat in EVENT_CATEGORIES}

        if (i + 1) % 4 == 0:
            with open(results_path, "w") as f:
                json.dump(
                    {"characters": char_names, "categories": EVENT_CATEGORIES, "vectors": vectors},
                    f,
                    indent=2,
                )

    matrix = [[vectors[n][cat] for cat in EVENT_CATEGORIES] for n in char_names]
    with open(results_path, "w") as f:
        json.dump(
            {
                "characters": char_names,
                "categories": EVENT_CATEGORIES,
                "vectors": vectors,
                "matrix": matrix,
            },
            f,
            indent=2,
        )
    print(f"\nSaved to {results_path}")
    event_matrix(matrix, char_names)


def event_matrix(matrix, char_names):
    """Print summary of event vectors."""
    import numpy as np

    arr = np.array(matrix)
    print(f"\n  Event matrix shape: {arr.shape}")
    print(f"  Total events across all characters: {int(arr.sum())}")
    print("\n  Category totals:")
    for j, cat in enumerate(EVENT_CATEGORIES):
        total = int(arr[:, j].sum())
        nonzero = int(np.count_nonzero(arr[:, j]))
        print(f"    {cat:15s}: {total:4d} total, {nonzero}/32 characters non-zero")


if __name__ == "__main__":
    main()
