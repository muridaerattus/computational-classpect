import json
import re
from collections import defaultdict
from pathlib import Path

from source_analysis.config import (
    CANON_NAMES,
    OPENBOUND_CORPUS_PATH,
    OPENBOUND_PARTS,
    SHORT_TO_FULL,
)

SPEAKER_RE = re.compile(r"^([A-Z][A-Za-z]+):\s*(.*)")

SKIP_SPEAKERS: set[str] = {
    "EXAMINE",
    "OPEN",
    "TALK",
    "REBUBBLE",
    "USE",
    "CHECK",
    "ENTER",
    "READ",
    "LOOK",
    "INVENTORY",
    "SAVE",
    "LOAD",
    "ACCESS",
    "SELECT",
    "CLICK",
    "RETURN",
}

OPENBOUND_TO_SHORT: dict[str, str] = {
    "MEENAH": "meenah",
    "CRONUS": "cronus",
    "RUFIOH": "rufioh",
    "HORUSS": "horuss",
    "KANKRI": "kankri",
    "LATULA": "latula",
    "PORRIM": "porrim",
    "MEULIN": "meulin",
    "MITUNA": "mituna",
    "KURLOZ": "kurloz",
    "DAMARA": "damara",
    "ARANEA": "aranea",
    "DAVE": "dave",
    "ROSE": "rose",
    "KARKAT": "karkat",
    "KANAYA": "kanaya",
    "ARADIA": "aradia",
    "GAMZEE": "gamzee",
    "TEREZI": "terezi",
    "FEFFERI": "feferi",
}

OPENBOUND_ACT = "openbound"


def parse_openbound_file(path: Path) -> dict[str, list[str]]:
    by_speaker: dict[str, list[str]] = defaultdict(list)
    with open(path) as f:
        for line in f:
            stripped = line.rstrip("\n")
            m = SPEAKER_RE.match(stripped)
            if not m:
                continue
            speaker_raw, content = m.group(1), m.group(2).strip()
            if speaker_raw in SKIP_SPEAKERS:
                continue
            short_name = OPENBOUND_TO_SHORT.get(speaker_raw)
            if short_name is None:
                continue
            full_name = SHORT_TO_FULL.get(short_name)
            if full_name is None:
                continue
            if content:
                by_speaker[full_name].append(content)
    return dict(by_speaker)


def extract_openbound_corpus() -> dict:
    combined: dict[str, list[str]] = defaultdict(list)
    file_counts: dict[str, int] = {}

    for path in OPENBOUND_PARTS:
        if not path.exists():
            print(f"Warning: {path} not found, skipping")
            continue
        print(f"Parsing {path.name}...")
        by_speaker = parse_openbound_file(path)
        for name, lines in by_speaker.items():
            combined[name].extend(lines)
            file_counts[name] = file_counts.get(name, 0) + len(lines)
        for name, lines in sorted(by_speaker.items(), key=lambda x: -len(x[1])):
            print(f"  {name:25s} {len(lines):5d} lines")

    print(f"\nTotal openbound characters: {len(combined)}")
    result: dict[str, dict] = {}
    for name in sorted(combined.keys()):
        lines = combined[name]
        full_text = "\n".join(lines)
        result[name] = {
            "dialogue_count": len(lines),
            "narration_count": 0,
            "total_lines": len(lines),
            "acts": [OPENBOUND_ACT],
            "full_text": full_text,
            "per_act_text": {OPENBOUND_ACT: full_text},
            "top_cooccurrence": {},
        }
        print(f"  {name:25s} total: {len(lines):5d} lines")

    return {
        "n_characters": len(result),
        "characters": result,
    }


def main() -> None:
    corpus = extract_openbound_corpus()
    OPENBOUND_CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OPENBOUND_CORPUS_PATH, "w") as f:
        json.dump(corpus, f, indent=2)
    print(f"\nOpenbound corpus saved to {OPENBOUND_CORPUS_PATH}")

    missing = sorted(set(CANON_NAMES) - set(corpus["characters"].keys()))
    if missing:
        print(f"Characters still missing after openbound: {missing}")


if __name__ == "__main__":
    main()
