import json
import re
from collections import defaultdict
from pathlib import Path

from source_analysis.config import (
    CANON_NAMES,
    CORPUS_PATH,
    HS_INDEX_PATH,
    MIN_NARRATION_MENTIONS,
    NARRATION_HANDLE,
    OPENBOUND_CORPUS_PATH,
    SHORT_TO_FULL,
    TITLE_HANDLE,
    UNKNOWN_HANDLE,
)


def load_json(path: Path) -> dict | list:
    with open(path) as f:
        return json.load(f)


def build_alias_map(char_aliases: dict) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for key, value in char_aliases.items():
        if isinstance(value, list):
            continue
        alias_map[key.lower()] = value.lower()
    return alias_map


def build_character_name_pattern() -> re.Pattern:
    first_names = [name.split()[0] for name in CANON_NAMES]
    name_pattern = r"\b(" + "|".join(re.escape(n.lower()) for n in first_names) + r")\b"
    return re.compile(name_pattern)


ALTERNATE_FORM_MAP: dict[str, str] = {
    "davesprite": "Dave Strider",
    "jadesprite": "Jade Harley",
    "nannasprite": "Jane Crocker",
    "rosesprite": "Rose Lalonde",
    "karkat-red": "Karkat Vantas",
    "crockertier": "Jane Crocker",
}

COMPOSITE_SPRITES: set[str] = {
    "arquiusprite",
    "davepetasprite",
    "erisolsprite",
    "tavrisprite",
    "fefetasprite",
    "nepetasprite",
    "calsprite",
    "dragonsprite",
    "gcatavrosprite",
    "becsprite",
    "jasprosesprite",
}

SKIP_HANDLES: set[str] = {TITLE_HANDLE, UNKNOWN_HANDLE} | COMPOSITE_SPRITES


def extract_corpus() -> dict:
    print("Loading hs_index.json...")
    index = load_json(HS_INDEX_PATH)
    print(f"  {len(index)} entries loaded")

    char_aliases = load_json(Path(HS_INDEX_PATH).parent / "hs_char_aliases.json")
    alias_map = build_alias_map(char_aliases)
    name_pattern = build_character_name_pattern()

    {n.lower() for n in CANON_NAMES}

    by_character: dict[str, list[dict]] = defaultdict(list)
    narration_buffer: list[dict] = []
    unmapped_handles: dict[str, int] = defaultdict(int)

    for entry in index:
        handle = entry["h"].strip().lower()
        if handle in alias_map:
            short_name = alias_map[handle]
            if short_name in SHORT_TO_FULL:
                full_name = SHORT_TO_FULL[short_name]
                by_character[full_name].append(entry)
            elif handle in SKIP_HANDLES:
                pass
            else:
                unmapped_handles[handle] += 1
        elif handle in ALTERNATE_FORM_MAP:
            full_name = ALTERNATE_FORM_MAP[handle]
            if full_name in CANON_NAMES:
                by_character[full_name].append(entry)
        elif handle == NARRATION_HANDLE:
            narration_buffer.append(entry)
        elif handle in SKIP_HANDLES:
            pass
        else:
            unmapped_handles[handle] += 1

    print("\nDialogue counts (direct handle + alternate forms):")
    for name in sorted(by_character.keys()):
        count = len(by_character[name])
        print(f"  {name:25s} {count:5d} lines")

    if unmapped_handles:
        print("\nUnmapped handles (showing top 10):")
        for h, c in sorted(unmapped_handles.items(), key=lambda x: -x[1])[:10]:
            print(f"  {h:25s} {c:5d}")

    print(f"\nAttributing narration ({len(narration_buffer)} entries)...")
    narration_by_character: dict[str, list[dict]] = defaultdict(list)
    for entry in narration_buffer:
        content = entry["c"]
        matches = name_pattern.findall(content.lower())
        seen = set()
        for match in matches:
            if match not in seen and match in SHORT_TO_FULL:
                full_name = SHORT_TO_FULL[match]
                narration_by_character[full_name].append(entry)
                seen.add(match)

    print("Narration mentions per character (>= threshold):")
    for name in sorted(CANON_NAMES):
        count = len(narration_by_character.get(name, []))
        if count >= MIN_NARRATION_MENTIONS:
            print(f"  {name:25s} {count:5d} narration mentions")

    print("\nBuilding page co-occurrence...")
    page_to_characters: dict[int, set[str]] = defaultdict(set)
    for entry in index:
        handle = entry["h"].strip().lower()
        if handle in alias_map:
            short_name = alias_map[handle]
            if short_name in SHORT_TO_FULL:
                page_to_characters[entry["p"]].add(SHORT_TO_FULL[short_name])
        elif handle in ALTERNATE_FORM_MAP:
            full_name = ALTERNATE_FORM_MAP[handle]
            if full_name in CANON_NAMES:
                page_to_characters[entry["p"]].add(full_name)

    page_to_characters = {p: chars for p, chars in page_to_characters.items() if len(chars) > 1}

    cooccurrence: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for chars in page_to_characters.values():
        chars_list = sorted(chars)
        for i, c1 in enumerate(chars_list):
            for c2 in chars_list[i + 1 :]:
                cooccurrence[c1][c2] += 1
                cooccurrence[c2][c1] += 1

    character_corpus = {}
    for name in CANON_NAMES:
        dialogue = by_character.get(name, [])
        narration = narration_by_character.get(name, [])
        total = len(dialogue) + len(narration)
        if total == 0:
            continue

        all_entries = sorted(dialogue + narration, key=lambda e: e["id"])
        full_text_parts: list[str] = []
        per_act: dict[str, list[str]] = defaultdict(list)

        for entry in all_entries:
            text = entry["c"]
            full_text_parts.append(text)
            per_act[entry["a"]].append(text)

        full_text = "\n".join(full_text_parts)
        per_act_text = {act: "\n".join(lines) for act, lines in sorted(per_act.items())}

        sorted_cooc = dict(
            sorted(
                cooccurrence.get(name, {}).items(),
                key=lambda x: -x[1],
            )[:15]
        )

        character_corpus[name] = {
            "dialogue_count": len(dialogue),
            "narration_count": len(narration),
            "total_lines": total,
            "acts": sorted(per_act.keys()),
            "full_text": full_text,
            "per_act_text": per_act_text,
            "top_cooccurrence": sorted_cooc,
        }

    print(f"\nCorpus built for {len(character_corpus)}/{len(CANON_NAMES)} characters")
    characters_with_data = sorted(character_corpus.keys())
    characters_without = sorted(set(CANON_NAMES) - set(characters_with_data))
    if characters_without:
        print(f"Characters with NO data ({len(characters_without)}):")
        for cw in characters_without:
            print(f"  - {cw}")

    print("\n--- Merging Openbound Corpus ---")
    openbound_path = OPENBOUND_CORPUS_PATH
    openbound_loaded = False
    if openbound_path.exists():
        with open(openbound_path) as f:
            openbound_corpus = json.load(f)
        ob_chars = openbound_corpus.get("characters", {})
        for name, ob_data in ob_chars.items():
            if name in character_corpus:
                existing = character_corpus[name]
                existing["full_text"] += "\n" + ob_data["full_text"]
                existing["per_act_text"]["openbound"] = ob_data["full_text"]
                existing["dialogue_count"] += ob_data["dialogue_count"]
                existing["total_lines"] += ob_data["total_lines"]
                if "openbound" not in existing.get("acts", []):
                    existing["acts"] = sorted(existing["acts"] + ["openbound"])
            else:
                character_corpus[name] = ob_data
            print(f"  Merged openbound data for {name}")
        openbound_loaded = True
    else:
        print(f"  Openbound corpus not found at {openbound_path}, skipping")

    characters_with_data = sorted(character_corpus.keys())
    characters_without = sorted(set(CANON_NAMES) - set(characters_with_data))
    print(f"\nFinal corpus: {len(character_corpus)}/{len(CANON_NAMES)} characters")
    if characters_without:
        print(f"Still missing ({len(characters_without)}):")
        for cw in characters_without:
            print(f"  - {cw}")
    else:
        print("  ALL 32 CANON CHARACTERS HAVE DATA")

    return {
        "n_entries_total": len(index),
        "n_dialogue_entries": sum(len(v) for v in by_character.values()),
        "n_narration_entries": len(narration_buffer),
        "n_characters_with_data": len(character_corpus),
        "characters_without_data": characters_without,
        "openbound_merged": openbound_loaded,
        "openbound_characters": len(ob_chars) if openbound_loaded else 0,
        "characters": character_corpus,
    }


def main() -> None:
    corpus = extract_corpus()
    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_PATH, "w") as f:
        json.dump(corpus, f, indent=2)
    print(f"\nCorpus saved to {CORPUS_PATH}")


if __name__ == "__main__":
    main()
