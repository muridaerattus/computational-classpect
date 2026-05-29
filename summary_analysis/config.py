from pathlib import Path

from classpect_classifier.training_examples import TRAINING_EXAMPLES

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
GENERATED_DIR = PACKAGE_DIR / "generated"
REPORTS_DIR = PACKAGE_DIR / "reports"
SCRIPTS_DIR = PACKAGE_DIR / "scripts"

N_FOLDS = 4

CANON_CHARACTERS: dict[str, tuple[str, str]] = {
    ex.character: (ex.title_class, ex.title_aspect) for ex in TRAINING_EXAMPLES
}
CANON_NAMES: list[str] = sorted(CANON_CHARACTERS.keys())

SHORT_TO_FULL: dict[str, str] = {name.split()[0].lower(): name for name in CANON_NAMES}

CLASSES: list[str] = sorted({ex.title_class for ex in TRAINING_EXAMPLES})
ASPECTS: list[str] = sorted({ex.title_aspect for ex in TRAINING_EXAMPLES})

# actspages.net slug → canonical act name
ACT_SPAGES_SLUGS: dict[str, str] = {
    "act-1": "actOne",
    "act-2": "actTwo",
    "act-3": "actThree",
    "intermission": "intOne",
    "act-4": "actFour",
    "a5a1": "actFiveA1",
    "a5a2": "actFiveA2",
    "eoa5": "actFiveA2",
    "a6-1": "actSixA1",
    "a6-2": "actSixA2",
    "a6-3": "actSixA3",
    "a6-4": "actSixA4",
    "a6-5": "actSixA5",
    "a6a6-1": "actSixA6",
    "a6a6-2": "actSixA6",
    "a6a6-3": "actSixA6",
    "a6a6-4": "actSixA6",
    "a6a6-5": "actSixA6",
    "a6a6a6": "actSixA6",
    "act-7": "actSixA6",
}

ACTSPAGES_BASE = "https://actspages.net"

# Event categories for LLM classification
EVENT_CATEGORIES: list[str] = [
    "death",
    "transformation",
    "power_up",
    "loss",
    "reunion",
    "departure",
    "betrayal",
    "battle",
    "discovery",
    "creation",
    "sacrifice",
    "journey",
    "confrontation",
    "resolution",
]
