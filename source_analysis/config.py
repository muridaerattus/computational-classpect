from pathlib import Path

from classpect_classifier.training_examples import TRAINING_EXAMPLES

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
GENERATED_DIR = PACKAGE_DIR / "generated"
REPORTS_DIR = PACKAGE_DIR / "reports"
SCRIPTS_DIR = PACKAGE_DIR / "scripts"

HS_INDEX_PATH = DATA_DIR / "hs_index.json"
HS_CHAR_ALIASES_PATH = DATA_DIR / "hs_char_aliases.json"
HS_ACT_ALIASES_PATH = DATA_DIR / "hs_act_aliases.json"

CORPUS_PATH = GENERATED_DIR / "character_corpus.json"
OPENBOUND_CORPUS_PATH = GENERATED_DIR / "openbound_corpus.json"
TFIDF_FEATURES_PATH = GENERATED_DIR / "tfidf_features.json"
LLM_TRAITS_PATH = GENERATED_DIR / "llm_traits.json"
PREDICTIONS_PATH = GENERATED_DIR / "predictions.json"
REPORT_PATH = GENERATED_DIR / "classification_report.json"
DSPY_PREDICTIONS_PATH = GENERATED_DIR / "dspy_predictions.json"

OPENBOUND_PARTS: tuple[Path, ...] = (
    DATA_DIR / "openbound-part-1.txt",
    DATA_DIR / "openbound-part-2.txt",
    DATA_DIR / "openbound-part-3.txt",
)

N_FOLDS = 4

CANON_CHARACTERS: dict[str, tuple[str, str]] = {
    ex.character: (ex.title_class, ex.title_aspect) for ex in TRAINING_EXAMPLES
}

CANON_NAMES: list[str] = sorted(CANON_CHARACTERS.keys())

SHORT_TO_FULL: dict[str, str] = {name.split()[0].lower(): name for name in CANON_NAMES}

CLASSES: list[str] = sorted({ex.title_class for ex in TRAINING_EXAMPLES})
ASPECTS: list[str] = sorted({ex.title_aspect for ex in TRAINING_EXAMPLES})

FEATURE_NAMES: tuple[str, ...] = (
    "personal_agency",
    "social_initiative",
    "emotional_openness",
    "self_presentation",
    "rule_orientation",
    "risk_tolerance",
    "pragmatism",
    "idealism",
    "relational_focus",
    "identity_focus",
    "knowledge_focus",
    "chaos_tolerance",
    "responsibility_drive",
    "secrecy",
    "conflict_directness",
    "change_orientation",
)

ASPECT_FEATURE_NAMES: tuple[str, ...] = (
    "attitude_toward_fate",
    "relationship_to_knowledge",
    "thematic_focus_self_vs_group",
    "orientation_to_change",
    "domain_of_concern_internal_vs_external",
    "relationship_to_limits",
    "stance_on_stasis_vs_destruction",
    "approach_to_conflict",
    "attitude_toward_rules_and_order",
    "connection_to_others",
)

NARRATION_HANDLE = "narration"
TITLE_HANDLE = "title"
UNKNOWN_HANDLE = "unknown"

MIN_NARRATION_MENTIONS = 3
MIN_CHARACTER_LINES = 10

TFIDF_MAX_FEATURES = 2000
TFIDF_NGRAM_RANGE = (1, 3)
TFIDF_MAX_DF = 0.95
TFIDF_MIN_DF = 2
