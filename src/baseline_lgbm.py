"""
Baseline for PetFinder.my - AI Fur Good.

LightGBM regressor on tabular + text + sentiment + image-metadata features,
then the continuous predictions are cut into the 5 AdoptionSpeed classes with
thresholds tuned for quadratic weighted kappa (QWK).

Validation is grouped by RescuerID: no rescuer appears in both train and test,
so a plain KFold would leak rescuer-specific patterns and overstate the score.

Usage:
    python src/baseline_lgbm.py
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "petfinder-adoption-prediction"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

SEED = 42
N_FOLDS = 5
N_SVD = 16  # number of text components kept from the TF-IDF matrix


# ----------------------------------------------------------------------------
# Loading the side JSON files
# ----------------------------------------------------------------------------

def read_sentiment(pet_ids, folder):
    """Document-level sentiment from Google NLP. Missing file -> NaN."""
    rows = []
    for pid in pet_ids:
        path = folder / f"{pid}.json"
        if not path.exists():
            rows.append((pid, np.nan, np.nan, np.nan))
            continue
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        ds = doc.get("documentSentiment", {})
        rows.append((pid, ds.get("score"), ds.get("magnitude"), len(doc.get("sentences", []))))
    return pd.DataFrame(rows, columns=["PetID", "sent_score", "sent_magnitude", "sent_n_sentences"])


def read_first_photo_meta(pet_ids, folder):
    """
    Google Vision output for the first photo only (the profile picture, the
    one adopters see first). Using every photo is a possible later improvement.
    """
    rows = []
    for pid in pet_ids:
        path = folder / f"{pid}-1.json"
        if not path.exists():
            rows.append({"PetID": pid})
            continue
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)

        labels = meta.get("labelAnnotations", [])
        colors = meta.get("imagePropertiesAnnotation", {}).get("dominantColors", {}).get("colors", [])
        crops = meta.get("cropHintsAnnotation", {}).get("cropHints", [])

        row = {
            "PetID": pid,
            "img_n_labels": len(labels),
            "img_top_label_score": labels[0]["score"] if labels else np.nan,
            "img_mean_label_score": np.mean([l["score"] for l in labels]) if labels else np.nan,
            # the top label is usually "dog"/"cat"; when it is not, the photo is
            # often a poster, a cage or something unrelated
            "img_top_is_pet": float(bool(labels) and labels[0]["description"] in ("dog", "cat")),
        }
        if colors:
            top = colors[0]
            rgb = top.get("color", {})
            row.update({
                "img_dom_r": rgb.get("red", 0),
                "img_dom_g": rgb.get("green", 0),
                "img_dom_b": rgb.get("blue", 0),
                "img_dom_pixel_frac": top.get("pixelFraction", np.nan),
            })
        if crops:
            row["img_crop_conf"] = crops[0].get("confidence", np.nan)
            row["img_crop_importance"] = crops[0].get("importanceFraction", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------

def build_features(train, test):
    df = pd.concat([train, test], ignore_index=True, sort=False)

    df["Description"] = df["Description"].fillna("")
    df["Name"] = df["Name"].fillna("")

    # basic text stats
    df["desc_len"] = df["Description"].str.len()
    df["desc_words"] = df["Description"].str.split().str.len()
    df["no_name"] = (df["Name"].str.strip() == "").astype(int)
    df["name_len"] = df["Name"].str.len()
    # placeholder names like "No Name Yet", "Puppy 3" ...
    df["generic_name"] = df["Name"].str.lower().str.contains(
        r"no name|unnamed|^puppy|^kitten|^kitty|^cat$|^dog$", regex=True
    ).astype(int)

    # breed / colour combos
    df["pure_breed"] = ((df["Breed2"] == 0) | (df["Breed2"] == df["Breed1"])).astype(int)
    df["mixed_breed_label"] = (df["Breed1"] == 307).astype(int)  # 307 = "Mixed Breed"
    df["n_colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)

    # money and group listings
    df["is_free"] = (df["Fee"] == 0).astype(int)
    df["fee_per_pet"] = df["Fee"] / df["Quantity"]
    df["photos_per_pet"] = df["PhotoAmt"] / df["Quantity"]

    # rescuer activity: big shelters behave very differently from one-off posters.
    # This is a plain count over train+test, the target is not used.
    df["rescuer_count"] = df.groupby("RescuerID")["PetID"].transform("count")

    # side data
    sent = pd.concat([
        read_sentiment(train["PetID"], DATA / "train_sentiment"),
        read_sentiment(test["PetID"], DATA / "test_sentiment"),
    ])
    meta = pd.concat([
        read_first_photo_meta(train["PetID"], DATA / "train_metadata"),
        read_first_photo_meta(test["PetID"], DATA / "test_metadata"),
    ])
    df = df.merge(sent, on="PetID", how="left").merge(meta, on="PetID", how="left")

    # TF-IDF on descriptions, compressed with SVD so the trees can use it
    tfidf = TfidfVectorizer(min_df=3, max_features=20000, ngram_range=(1, 2),
                            sublinear_tf=True, strip_accents="unicode")
    tf = tfidf.fit_transform(df["Description"])
    svd = TruncatedSVD(n_components=N_SVD, random_state=SEED)
    comps = svd.fit_transform(tf)
    for i in range(N_SVD):
        df[f"desc_svd_{i}"] = comps[:, i]

    drop = ["Name", "Description", "RescuerID", "PetID", "AdoptionSpeed"]
    features = [c for c in df.columns if c not in drop]

    n_train = len(train)
    return df.iloc[:n_train].reset_index(drop=True), df.iloc[n_train:].reset_index(drop=True), features


CATEGORICAL = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
               "State", "Vaccinated", "Dewormed", "Sterilized", "Health",
               "MaturitySize", "FurLength"]


# ----------------------------------------------------------------------------
# Turning a regression output into classes
# ----------------------------------------------------------------------------

def qwk(y_true, y_pred):
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def apply_thresholds(pred, cuts):
    return np.digitize(pred, np.sort(cuts))


def fit_thresholds(y_true, pred):
    """Nelder-Mead on the 4 cut points, starting from the naive 0.5/1.5/2.5/3.5."""
    loss = lambda c: -qwk(y_true, apply_thresholds(pred, c))
    res = minimize(loss, x0=[0.5, 1.5, 2.5, 3.5], method="nelder-mead")
    return np.sort(res.x)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.02,
    "num_leaves": 63,
    "min_child_samples": 30,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": SEED,
}


def set_categoricals(X, X_test):
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
        cats = X[c].cat.categories
        # a few breeds/states only show up in test: treat them as missing
        X_test[c] = pd.Categorical(X_test[c].where(X_test[c].isin(cats)), categories=cats)


def run_cv(train, X, X_test, features, tag):
    """
    Grouped CV + threshold tuning + saving outputs/<...>_<tag>.csv.
    Shared by every model version so their scores stay comparable.
    """
    y = train["AdoptionSpeed"].values
    groups = train["RescuerID"].values
    set_categoricals(X, X_test)
    print(f"{len(features)} features")

    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    importance = pd.Series(0.0, index=features)

    folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (tr_idx, va_idx) in enumerate(folds.split(X, y, groups)):
        dtr = lgb.Dataset(X.loc[tr_idx, features], y[tr_idx])
        dva = lgb.Dataset(X.loc[va_idx, features], y[va_idx])
        model = lgb.train(
            PARAMS, dtr, num_boost_round=5000, valid_sets=[dva],
            callbacks=[lgb.early_stopping(200, verbose=False)],
        )
        oof[va_idx] = model.predict(X.loc[va_idx, features], num_iteration=model.best_iteration)
        test_pred += model.predict(X_test[features], num_iteration=model.best_iteration) / N_FOLDS
        importance += pd.Series(model.feature_importance("gain"), index=features)

        fold_qwk = qwk(y[va_idx], apply_thresholds(oof[va_idx], [0.5, 1.5, 2.5, 3.5]))
        print(f"fold {k}: best_iter={model.best_iteration}  rmse={model.best_score['valid_0']['rmse']:.4f}  "
              f"qwk(naive cuts)={fold_qwk:.4f}")

    cuts = fit_thresholds(y, oof)
    # Note: the cuts are tuned on the same OOF predictions they are scored on,
    # so the "tuned" number is slightly optimistic. The naive one is the honest floor.
    print(f"\nOOF rmse       : {np.sqrt(np.mean((oof - y) ** 2)):.4f}")
    print(f"OOF qwk naive  : {qwk(y, apply_thresholds(oof, [0.5, 1.5, 2.5, 3.5])):.4f}")
    print(f"OOF qwk tuned  : {qwk(y, apply_thresholds(oof, cuts)):.4f}   cuts={np.round(cuts, 3)}")

    sub = pd.DataFrame({"PetID": X_test["PetID"], "AdoptionSpeed": apply_thresholds(test_pred, cuts).astype(int)})
    sub.to_csv(OUT / f"submission_{tag}.csv", index=False)
    pd.DataFrame({"PetID": train["PetID"], "oof": oof, "target": y}).to_csv(OUT / f"oof_{tag}.csv", index=False)
    importance.sort_values(ascending=False).to_csv(OUT / f"feature_importance_{tag}.csv", header=["gain"])

    print("\nclass distribution (train vs predicted test):")
    print(pd.concat([pd.Series(y).value_counts(normalize=True).rename("train"),
                     sub["AdoptionSpeed"].value_counts(normalize=True).rename("test_pred")], axis=1)
          .sort_index().round(3))
    print("\ntop 15 features by gain:")
    print(importance.sort_values(ascending=False).head(15).round(0))
    print(f"\nsaved -> {OUT}")


def main():
    train = pd.read_csv(DATA / "train" / "train.csv")
    test = pd.read_csv(DATA / "test" / "test.csv")
    print(f"train {train.shape}  test {test.shape}")

    X, X_test, features = build_features(train, test)
    run_cv(train, X, X_test, features, tag="baseline")


if __name__ == "__main__":
    main()
