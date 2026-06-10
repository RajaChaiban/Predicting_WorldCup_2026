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

# Draw calling. A 3-way argmax almost never names a draw because the draw is the
# structural "middle" outcome (win mass spreads across many scorelines), so a pure
# argmax under-reports the ~24% real draw rate. Instead we call a draw when it trails
# the leading win outcome by no more than DRAW_MARGIN, i.e. the teams are genuinely
# even. gap = max(P_win, P_loss) - P_draw; call "Draw" when gap <= DRAW_MARGIN.
# DRAW_MARGIN = 0.0 reproduces plain argmax. The wider DRAW_RISK_BAND only sets an
# informational flag (draw plausible) without overriding the call.
#
# 0.06 is TUNED FOR MAX ACCURACY on the 2025+2026 holdout (notebook/tune_draw_margin.py):
# it was selected on the calibration slice and ties plain argmax on the unseen test set
# (61.5% vs 61.6% acc) while surfacing ~2x more draws. Accuracy is flat across margin
# 0.00-0.06 then falls; with calibrated probabilities argmax is the accuracy ceiling, so
# you cannot beat it by calling more draws - margins above ~0.06 trade accuracy for
# draw-frequency realism (matching the true 22% draw rate would cost ~2.5pp accuracy).
DEFAULT_DRAW_MARGIN = 0.06
DEFAULT_DRAW_RISK_BAND = 0.12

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
