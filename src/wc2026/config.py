from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_CACHE = ROOT / "data" / "cache"
MODELS_DIR = ROOT / "models"

# Elo reconstruction
ELO_K = 40.0            # FIFA-style K for international football
ELO_HFA = 65.0          # home advantage in Elo points; applied only when not neutral
ELO_START = 1500.0

# Recency
DEFAULT_HALF_LIFE_MONTHS = 15.0

# Training window: fit the MODEL on the last ~4 years only (rosters/tactics drift), per
# DESIGN.md 3. NOTE: Elo is still reconstructed over FULL history (accumulated strength);
# only the training matrix / Dixon-Coles fit are restricted to this window.
TRAIN_SINCE = "2022-06-01"

# Match importance weight (also used as Elo K multiplier flavor and a feature)
IMPORTANCE = {
    "friendly": 1.0,
    "qualifier": 1.5,
    "continental": 2.0,
    "worldcup": 2.5,
}

# Outcome label encoding from Team A (home) perspective
LABELS = {"win": 0, "draw": 1, "loss": 2}
LABELS_INV = {0: "win", 1: "draw", 2: "loss"}
