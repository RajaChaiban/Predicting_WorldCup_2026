"""Thin top-to-bottom driver. Swap synthetic for the real CSV when available.

Real run:
    from wc2026.data.load import load_results
    df = load_results("data/raw/results.csv")

Run from the project root:
    python notebook/run.py
"""
import sys
from pathlib import Path

# Make src/ and the project root importable when running this script directly.
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))

from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.elo import reconstruct_elo
from wc2026.features.asof import build_training_matrix
from wc2026.evaluate.backtest import walk_forward
from wc2026.evaluate.reliability import draw_rate_gap
from wc2026.predict.predictor import Predictor
from wc2026.predict.group_runner import print_group_stage


def load_data():
    """Use the real Kaggle CSV if present, else synthetic data."""
    csv = Path(__file__).resolve().parents[1] / "data" / "raw" / "results.csv"
    if csv.exists():
        from wc2026.data.load import load_results
        print(f"Loading real results from {csv}")
        return load_results(csv), True
    print("No data/raw/results.csv found - using synthetic data.")
    return make_synthetic_results(n_teams=24, n_matches=3000, seed=2026), False


from wc2026.config import TRAIN_SINCE


def main():
    df, is_real = load_data()

    # Reconstruct Elo over full history, then evaluate on the recent slice.
    elo = reconstruct_elo(df)
    if is_real:
        elo = elo[elo["date"] >= TRAIN_SINCE].reset_index(drop=True)
    X, y, meta = build_training_matrix(elo)
    report = walk_forward(X, y, meta, n_folds=3)
    print("\n=== Backtest (walk-forward) ===")
    print("Mean RPS (model):           ", round(report["mean_rps_model"], 4))
    print("Mean RPS delta vs Baseline1:", round(report["mean_rps_delta"], 4),
          "  (negative = full model beats Elo-only)")
    for i, f in enumerate(report["folds"]):
        print(f"  fold {i}: RPS model={f['rps_model']:.4f}  "
              f"baseline={f['rps_baseline1']:.4f}  delta={f['rps_delta']:+.4f}  "
              f"acc={f['acc_model']:.3f}  weights={[round(w,2) for w in f['blend_weights']]}")
        print(f"          draw rate  predicted={f['pred_draw_rate']:.3f}  "
              f"observed={f['obs_draw_rate']:.3f}")

    p = Predictor(use_mc=True).fit(df)

    print("\n=== Group-stage predictions ===")
    if is_real:
        from data.fixtures_2026 import GROUP_FIXTURES
        fixtures = GROUP_FIXTURES
    else:
        teams = p.known_teams()
        fixtures = [(teams[0], teams[1], "neutral"),
                    (teams[2], teams[3], teams[2]),
                    (teams[4], teams[5], "neutral")]
    print_group_stage(p, fixtures)


if __name__ == "__main__":
    main()
