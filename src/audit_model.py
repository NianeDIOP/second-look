"""
Audit of the model shipped in the app ("form+photo"), on out-of-fold predictions.

  1. is it better than simple rules a shelter could apply without any ML?
  2. if donors can only help N pets, how many long-waiting pets do they reach?
  3. is it equally reliable across groups (animal, age, state, breed)?
  4. how stable are the numbers (95% intervals, resampling rescuers)?

Run src/light_model.py first (it writes outputs/oof_light.csv).

Usage:
    python src/audit_model.py
"""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline_lgbm import DATA, N_FOLDS, OUT, SEED

df = pd.read_csv(DATA / "train" / "train.csv")
y = (df.AdoptionSpeed == 4).astype(int).values
model = pd.read_csv(OUT / "oof_light.csv")["form+photo"].values
codes = pd.factorize(df.RescuerID)[0]

# a plain logistic regression on a handful of fields, same folds as the model
simple = pd.DataFrame({"log_age": np.log1p(df.Age), "cat": df.Type == 2, "photos": np.log1p(df.PhotoAmt),
                       "mixed": df.Breed1 == 307, "sterilized": df.Sterilized == 1, "fee": df.Fee > 0,
                       "quantity": df.Quantity}).astype(float).values
logit = np.zeros(len(y))
for tr, va in StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(simple, y, codes):
    logit[va] = make_pipeline(StandardScaler(), LogisticRegression()).fit(simple[tr], y[tr]).predict_proba(simple[va])[:, 1]

rng = np.random.default_rng(0)
noise = rng.random(len(y)) * 1e-6  # breaks ties in the integer rules
rankers = {"oldest first": df.Age.values + noise, "fewest photos first": -df.PhotoAmt.values + noise,
           "logistic, 7 fields": logit, "shipped model": model}
rows = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
boots = [np.concatenate([rows[g] for g in rng.integers(0, len(rows), len(rows))]) for _ in range(500)]
ci = lambda v: "[%.3f, %.3f]" % tuple(np.percentile(v, [2.5, 97.5]))


def hit(score, idx, share):
    """Share of truly long-waiting pets among the top `share` of the list."""
    k = int(len(idx) * share)
    return y[idx][np.argsort(-score[idx])[:k]].mean()


everyone, out = np.arange(len(y)), {}
print(f"base rate {y.mean():.3f}\n\n{'ranking':22s} AUC                      top 10%  top 20% (95% CI)")
for name, s in rankers.items():
    auc, t10, t20 = roc_auc_score(y, s), hit(s, everyone, .1), hit(s, everyone, .2)
    print(f"{name:22s} {auc:.3f} {ci([roc_auc_score(y[i], s[i]) for i in boots])}   {t10:.3f}    {t20:.3f} {ci([hit(s, i, .2) for i in boots])}")
    out[name] = {"auc": auc, "top10": t10, "top20": t20}
for rival in ("oldest first", "logistic, 7 fields"):
    d = [hit(model, i, .2) - hit(rankers[rival], i, .2) for i in boots]
    print(f"model minus '{rival}', top 20%: {hit(model, everyone, .2) - out[rival]['top20']:+.3f} {ci(d)}")

print(f"\nBrier: model {brier_score_loss(y, model):.4f}, logistic {brier_score_loss(y, logit):.4f}, constant {y.mean() * (1 - y.mean()):.4f}")

states = pd.read_csv(DATA / "StateLabels.csv").set_index("StateID").StateName
groups = {"dogs": df.Type == 1, "cats": df.Type == 2, "under 4 months": df.Age < 4, "4-12 months": df.Age.between(4, 12),
          "over 1 year": df.Age > 12, "mixed breed": df.Breed1 == 307, "other breeds": df.Breed1 != 307, "no photo": df.PhotoAmt == 0,
          **{states[s]: df.State == s for s in df.State.value_counts().index[:6]}}
print("\ngroup             n      AUC    predicted  real   gap")
worst = 0
for g, m in groups.items():
    m = m.values
    gap = model[m].mean() - y[m].mean()
    worst = max(worst, abs(gap))
    print(f"{g:16s} {m.sum():5d}  {roc_auc_score(y[m], model[m]):.3f}  {model[m].mean():.3f}     {y[m].mean():.3f}  {gap:+.3f}")
out["worst_group_gap"] = worst
(OUT / "audit_model.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
