"""
Light "long wait" model for the app: P(not adopted after 100 days),
i.e. AdoptionSpeed == 4.

It only uses what a user can give us for a brand new listing: the form fields,
the description and the profile photo. Left out on purpose:
  - Google Vision / Google NLP outputs (paid APIs at inference time)
  - rescuer_count (unknown for a new user, and not something they can act on)

Evaluation is stricter than in the v1-v3 scripts: TF-IDF, SVD and PCA are
fitted inside each fold, and early stopping uses an inner split of the training
rescuers, so the outer fold is only ever used for scoring.

Run src/extract_effnet.py once before this script.

Usage:
    python src/light_model.py               # compare variants, save the model
    python src/light_model.py --reference   # also score the full v3 features
"""

import argparse
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from baseline_lgbm import CATEGORICAL, DATA, N_FOLDS, OUT, SEED

N_TEXT, N_IMG = 16, 32
FORM = CATEGORICAL + ["Age", "Quantity", "Fee", "PhotoAmt", "VideoAmt"]
VARIANTS = {
    "form": (False, False),
    "form+text": (True, False),
    "form+photo": (False, True),
    "form+text+photo": (True, True),
}
PARAMS = {
    "objective": "binary", "learning_rate": 0.03, "num_leaves": 31,
    "min_child_samples": 40, "feature_fraction": 0.6, "bagging_fraction": 0.8,
    "bagging_freq": 1, "lambda_l2": 5.0, "cat_smooth": 20,
    "verbose": -1, "seed": SEED, "num_threads": 4,
}


def form_features(df):
    """Features computed from the form alone, one row at a time."""
    X = df[FORM].copy()
    X["pure_breed"] = ((df["Breed2"] == 0) | (df["Breed2"] == df["Breed1"])).astype(int)
    X["n_colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    X["fee_per_pet"] = df["Fee"] / df["Quantity"]
    X["photos_per_pet"] = df["PhotoAmt"] / df["Quantity"]
    X["no_name"] = (df["Name"].fillna("").str.strip() == "").astype(int)
    return X


def load_photos(pet_ids):
    """Embeddings aligned on pet_ids; rows stay NaN for pets with no photo."""
    emb = np.load(OUT / "effnet_b0_first.npz")
    row = {p: i for i, p in enumerate(emb["pet_ids"])}
    feats = emb["feats"].astype(np.float32)
    out = np.full((len(pet_ids), feats.shape[1]), np.nan, dtype=np.float32)
    for i, p in enumerate(pet_ids):
        if p in row:
            out[i] = feats[row[p]]
    return out


class Featurizer:
    """Everything that has to be learned on training rows and shipped with the app."""

    def __init__(self, use_text, use_photo):
        self.use_text, self.use_photo = use_text, use_photo

    def fit(self, df, photos):
        self.cats = {c: np.sort(df[c].unique()) for c in CATEGORICAL}
        if self.use_text:
            text = df["Description"].fillna("")
            self.tfidf = TfidfVectorizer(min_df=3, max_features=20000, ngram_range=(1, 2),
                                         sublinear_tf=True, strip_accents="unicode")
            self.svd = TruncatedSVD(N_TEXT, random_state=SEED).fit(self.tfidf.fit_transform(text))
        if self.use_photo:
            self.pca = PCA(N_IMG, random_state=SEED).fit(photos[~np.isnan(photos[:, 0])])
        return self

    def transform(self, df, photos):
        X = form_features(df).reset_index(drop=True)
        for c in CATEGORICAL:
            X[c] = pd.Categorical(X[c].where(X[c].isin(self.cats[c])), categories=self.cats[c])
        if self.use_text:
            text = df["Description"].fillna("").reset_index(drop=True)
            X["desc_len"] = text.str.len()
            X["desc_words"] = text.str.split().str.len()
            comps = self.svd.transform(self.tfidf.transform(text))
            X = X.join(pd.DataFrame(comps, columns=[f"txt_{i}" for i in range(N_TEXT)]))
        if self.use_photo:
            comps = np.full((len(X), N_IMG), np.nan)
            ok = ~np.isnan(photos[:, 0])
            if ok.any():
                comps[ok] = self.pca.transform(photos[ok])
            X = X.join(pd.DataFrame(comps, columns=[f"img_{i}" for i in range(N_IMG)]))
        return X


def best_rounds(X, y, groups):
    """Number of trees, picked on held-out rescuers from the training part."""
    tr, va = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(X, y, groups))
    m = lgb.train(PARAMS, lgb.Dataset(X.iloc[tr], y[tr]), 2000,
                  valid_sets=[lgb.Dataset(X.iloc[va], y[va])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.best_iteration


def cross_val(y, groups, make_xy):
    """make_xy(train_idx, valid_idx) -> (X_train, X_valid)"""
    oof, rounds = np.zeros(len(y)), []
    cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for tr, va in cv.split(np.zeros(len(y)), y, groups):
        Xtr, Xva = make_xy(tr, va)
        n = best_rounds(Xtr, y[tr], groups[tr])
        oof[va] = lgb.train(PARAMS, lgb.Dataset(Xtr, y[tr]), n).predict(Xva)
        rounds.append(n)
    return oof, rounds


def calibration_table(y, p, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    return pd.DataFrame({"pred": p, "real": y}).groupby(q).agg(
        pred=("pred", "mean"), real=("real", "mean"), n=("real", "size"))


def scores(y, p):
    cal = calibration_table(y, p)
    top = p >= np.quantile(p, 0.8)
    return {"auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p),
            "calib_err": float((cal.n * (cal.pred - cal.real).abs()).sum() / cal.n.sum()),
            "top20_rate": y[top].mean()}


def reference_frame(train):
    """Full v3 feature set (Vision, NLP, rescuer_count) as an upper reference."""
    from baseline_lgbm import build_features, set_categoricals
    from lgbm_v2_all_photos import add_photo_meta
    from lgbm_v3_effnet import add_effnet
    X, X_test, feats = build_features(train, pd.read_csv(DATA / "test" / "test.csv"))
    X, X_test, feats = add_photo_meta(X, X_test, feats)
    X, X_test, feats = add_effnet(X, X_test, feats)
    set_categoricals(X, X_test)
    return X[feats]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(DATA / "train" / "train.csv")
    y = (df["AdoptionSpeed"] == 4).astype(int).values
    groups = df["RescuerID"].values
    photos = load_photos(df["PetID"].values)
    print(f"{len(df)} listings, {y.mean():.1%} still waiting after 100 days", flush=True)

    results, oofs, rounds = {}, {}, {}

    def record(name, make_xy):
        oofs[name], rounds[name] = cross_val(y, groups, make_xy)
        results[name] = scores(y, oofs[name])
        print(name, {k: round(v, 4) for k, v in results[name].items()}, "trees", rounds[name], flush=True)

    for name, (text, photo) in VARIANTS.items():
        def make_xy(tr, va):
            f = Featurizer(text, photo).fit(df.iloc[tr], photos[tr])
            return f.transform(df.iloc[tr], photos[tr]), f.transform(df.iloc[va], photos[va])
        record(name, make_xy)

    if args.reference:
        Xref = reference_frame(df)
        record("full v3 features", lambda tr, va: (Xref.iloc[tr], Xref.iloc[va]))

    # the richest light variant is the one the app would use
    chosen = "form+text+photo"
    p = oofs[chosen]
    print(f"\ncalibration of '{chosen}':\n{calibration_table(y, p).round(3)}")

    age = pd.cut(df["Age"], [-1, 3, 12, 1000], labels=["0-3 months", "4-12 months", "over 1 year"])
    slices = {"dogs": df.Type == 1, "cats": df.Type == 2, "no photo": df.PhotoAmt == 0,
              **{str(a): age == a for a in age.cat.categories}}
    print("\nby group:")
    for name, mask in slices.items():
        m = mask.values
        print(f"  {name:12s} n={m.sum():5d}  auc={roc_auc_score(y[m], p[m]):.3f}  "
              f"pred={p[m].mean():.3f}  real={y[m].mean():.3f}")

    # final fit on every training row
    feat = Featurizer(*VARIANTS[chosen]).fit(df, photos)
    n = int(np.median(rounds[chosen]))
    model = lgb.train(PARAMS, lgb.Dataset(feat.transform(df, photos), y), n)
    joblib.dump({"featurizer": feat, "model": model.model_to_string(), "trees": n},
                OUT / "light_model.joblib", compress=3)
    model.save_model(OUT / "light_model.txt")
    pd.DataFrame({"PetID": df.PetID, "target": y, **oofs}).to_csv(OUT / "oof_light.csv", index=False)
    (OUT / "light_model_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    size = (OUT / "light_model.joblib").stat().st_size / 1e6
    print(f"\nsaved light_model.joblib ({size:.1f} MB, {n} trees)")


if __name__ == "__main__":
    # import under the real module name so the pickled Featurizer can be
    # loaded from other scripts (it would otherwise be stored as __main__)
    import light_model
    light_model.main()
