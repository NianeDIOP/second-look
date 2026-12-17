"""
Two checks on the light model:
  1. the saved file loads and scores a brand new listing
  2. do the things an owner can change (photos, description) really matter?
     Compared overall and between listings of the *same rescuer*, which removes
     most "good rescuers also write good listings" effects. Still not causal.
"""
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from baseline_lgbm import DATA, OUT
from light_model import load_photos

df = pd.read_csv(DATA / "train" / "train.csv")
y = (df.AdoptionSpeed == 4).astype(float).values
codes = pd.factorize(df.RescuerID)[0]

# 1. made-up listing, no photo embedding
b = joblib.load(OUT / "light_model.joblib")
model = lgb.Booster(model_str=b["model"])
new = df.iloc[[0]].copy()
new[["Name", "Description", "Age", "PhotoAmt"]] = ["Milo", "Friendly kitten looking for a home.", 4, 1]
print("new listing risk: %.3f" % model.predict(b["featurizer"].transform(new, np.full((1, 1280), np.nan)))[0])
again = model.predict(b["featurizer"].transform(df.head(200), load_photos(df.PetID.values[:200])))
print("scored 200 known listings, range %.3f-%.3f" % (again.min(), again.max()))

# 2a. gain of text and photo, bootstrapped over rescuers
oof = pd.read_csv(OUT / "oof_light.csv")
rows = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
rng = np.random.default_rng(0)
boots = [np.concatenate([rows[g] for g in rng.integers(0, len(rows), len(rows))]) for _ in range(500)]
for a, c in (("form", "form+text"), ("form", "form+photo"), ("form+photo", "form+text+photo"),
             ("form+text+photo", "full v3 features")):
    d = [roc_auc_score(y[i], oof[c].values[i]) - roc_auc_score(y[i], oof[a].values[i]) for i in boots]
    print(f"{a} -> {c}: AUC gain 95% [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]")

# 2b. linear model of the long-wait rate, with and without rescuer fixed effects
words = df.Description.fillna("").str.split().str.len()
A = pd.DataFrame({
    "photos 2-4 (vs 0-1)": df.PhotoAmt.between(2, 4), "photos 5+ (vs 0-1)": df.PhotoAmt >= 5,
    "desc 20-79 words (vs <20)": words.between(20, 79), "desc 80+ words (vs <20)": words >= 80,
    "has video": df.VideoAmt > 0, "has fee": df.Fee > 0,
    "cat": df.Type == 2, "log_age": np.log1p(df.Age), "quantity": df.Quantity, "sterilized": df.Sterilized == 1,
    "vaccinated": df.Vaccinated == 1, "mixed": df.Breed1 == 307, "long_fur": df.FurLength == 3,
    "female": df.Gender == 2, "healthy": df.Health == 1}).astype(float)


def ols(A, y, fixed):
    if fixed:
        A = A - A.groupby(codes).transform("mean")
        y = y - pd.Series(y).groupby(codes).transform("mean").values
    else:
        A, y = A - A.mean(), y - y.mean()
    M = A.values
    beta = np.linalg.lstsq(M, y, rcond=None)[0]
    e = (y - M @ beta)[:, None] * M
    meat = pd.DataFrame(e).groupby(codes).sum().values  # errors clustered by rescuer
    inv = np.linalg.inv(M.T @ M)
    return beta, np.sqrt(np.diag(inv @ meat.T @ meat @ inv))


(b1, s1), (b2, s2) = ols(A, y, False), ols(A, y, True)
print("\nchange in long-wait rate, percentage points (95% CI)")
for j, c in enumerate(A.columns[:6]):
    print(f"  {c:27s} overall {100*b1[j]:+5.1f} +/-{196*s1[j]:.1f}   same rescuer {100*b2[j]:+5.1f} +/-{196*s2[j]:.1f}")
