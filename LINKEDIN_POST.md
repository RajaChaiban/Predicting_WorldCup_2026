# LinkedIn post — World Cup 2026 ML predictor

## Option A — methodology-forward (recommended for a data audience)

I built a machine-learning model that predicts every game of the 2026 World Cup. ⚽📊

The honest headline first: on **1,287 international matches it had never seen** (all of 2025 and 2026 so far), it called the Win/Draw/Loss outcome correctly **61.6% of the time** — beating a strong Elo-only baseline by ~4 points.

How it works:
🔹 Trained on the **last 4 years** of international football (~4,200 matches). I tested 2-to-8-year windows — 4 years won, because squads and tactics drift and old data just adds noise.
🔹 Features: **Elo ratings** rebuilt match-by-match, recent form, goal trends — all computed strictly "as of" each match date (I wrote a unit test that fails if a single future result leaks in).
🔹 A calibrated blend of **Logistic Regression + XGBoost**, plus an **independent Dixon-Coles goals simulation** as a second opinion on draws.
🔹 Validated with a true holdout, not a flattering in-sample number.

What it can't do: football is ~25% draws and full of upsets, so no model "knows" who wins. The value is **calibrated probabilities** — when it says 60%, it's right about 60% of the time (the draw rate it predicts, 0.23, matches reality almost exactly).

A few calls it's confident about — and a couple that'll start arguments 👇
• Brazil, Spain, Argentina and France dominate their groups
• 🌶️ Host USA projected to struggle in Group D (Paraguay, Australia and Türkiye all rate ahead on recent form)
• 🌶️ Colombia edges Portugal; Ecuador over Germany

Full prediction table for all 72 group games in the comments. What do you think it gets wrong?

#MachineLearning #DataScience #WorldCup2026 #Football #Python #SportsAnalytics

---

## Option B — short & punchy

I trained an ML model on 4 years of international football to predict every 2026 World Cup match. 🤖⚽

On 1,287 games it had never seen (2025–26), it got the result right **61.6% of the time** — beating an Elo baseline by 4 points, with well-calibrated probabilities (not false certainty).

Spiciest call: host 🇺🇸 USA struggling in Group D. Colombia over Portugal. Ecuador over Germany.

Stack: leakage-safe Elo + form features, a calibrated Logistic Regression + XGBoost blend, and an independent Dixon-Coles goals simulation. Built in Python, validated on a true holdout.

Full 72-game table below 👇 What's it getting wrong?

#MachineLearning #DataScience #WorldCup2026 #Python

---

## Posting tips
- Put the **predictions table screenshot** (from `predictions/group_stage_predictions.csv`)
  as the first image, or paste a trimmed table in the first comment.
- Lead with the spicy USA call in the image caption — it drives comments.
- Be ready to reply with the honest caveat: per-game W/D/L, not a tournament-winner forecast.

## The numbers to cite (all verified)
- Holdout accuracy: 61.6% overall | 2025: 62.2% | 2026: 59.6%
- Elo-only baseline: 58.0% (model edge: +3.6 pts)
- RPS: 0.161 (lower is better; ~0.18–0.21 is typical for international football)
- Predicted draw rate 0.23 vs observed 0.22 (well-calibrated)
- Setup robustness: every training window from 2 to 8 years beat the baseline
