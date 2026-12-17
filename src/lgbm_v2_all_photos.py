"""
v2: same pipeline as the baseline, plus Google Vision metadata from *every*
photo of a listing instead of only the first one.

New features per pet:
  - aggregates (mean / max / min / std) of label scores, crop confidence,
    dominant-colour stats and brightness across all photos
  - share of photos whose top label is "dog" or "cat"
  - a bag of all label words over all photos, TF-IDF + SVD
    (e.g. "cage", "fur", "puppy", "whiskers" ...)

Parsed metadata is cached in outputs/photo_meta_cache.pkl because reading
~73k JSON files takes a few minutes.

Usage:
    python src/lgbm_v2_all_photos.py
"""

import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from baseline_lgbm import DATA, OUT, SEED, build_features, run_cv

N_LABEL_SVD = 8
CACHE = OUT / "photo_meta_cache.pkl"


# ----------------------------------------------------------------------------
# Parsing every photo
# ----------------------------------------------------------------------------

def parse_photo(path):
    """One Vision JSON -> flat dict of numbers + the list of label words."""
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)

    labels = meta.get("labelAnnotations", [])
    colors = meta.get("imagePropertiesAnnotation", {}).get("dominantColors", {}).get("colors", [])
    crops = meta.get("cropHintsAnnotation", {}).get("cropHints", [])

    row = {
        "n_labels": len(labels),
        "top_label_score": labels[0]["score"] if labels else np.nan,
        "mean_label_score": np.mean([l["score"] for l in labels]) if labels else np.nan,
        "top_is_pet": float(bool(labels) and labels[0]["description"] in ("dog", "cat")),
        "crop_conf": crops[0].get("confidence", np.nan) if crops else np.nan,
        "crop_importance": crops[0].get("importanceFraction", np.nan) if crops else np.nan,
    }
    if colors:
        # brightness of the image approximated by the score-weighted mean of
        # its dominant colours (0 = black, 255 = white)
        w = np.array([c.get("score", 0) for c in colors])
        rgb = np.array([[c.get("color", {}).get(k, 0) for k in ("red", "green", "blue")] for c in colors])
        lum = rgb @ np.array([0.299, 0.587, 0.114])
        row["brightness"] = float((lum * w).sum() / w.sum()) if w.sum() > 0 else np.nan
        row["dom_pixel_frac"] = colors[0].get("pixelFraction", np.nan)
        row["n_colors"] = len(colors)

    words = [l["description"].replace(" ", "_") for l in labels]
    return row, words


def load_all_photo_meta():
    if CACHE.exists():
        return pd.read_pickle(CACHE)

    per_photo, label_words = [], defaultdict(list)
    for split in ("train_metadata", "test_metadata"):
        folder = DATA / split
        with os.scandir(folder) as it:
            for entry in it:
                if not entry.name.endswith(".json"):
                    continue
                # file names look like "<PetID>-<photo number>.json"
                pet_id, num = entry.name[:-5].rsplit("-", 1)
                row, words = parse_photo(entry.path)
                row["PetID"], row["photo_num"] = pet_id, int(num)
                per_photo.append(row)
                label_words[pet_id].extend(words)
        print(f"parsed {split}: {len(per_photo)} photos so far")

    photos = pd.DataFrame(per_photo)
    words = pd.DataFrame({"PetID": list(label_words), "label_text": [" ".join(v) for v in label_words.values()]})
    result = {"photos": photos, "words": words}
    pd.to_pickle(result, CACHE)
    return result


def photo_features(meta):
    photos = meta["photos"]
    num_cols = [c for c in photos.columns if c not in ("PetID", "photo_num")]

    agg = photos.groupby("PetID")[num_cols].agg(["mean", "max", "min", "std"])
    agg.columns = [f"ph_{c}_{s}" for c, s in agg.columns]
    agg["ph_n_with_meta"] = photos.groupby("PetID").size()
    # share of photos that clearly show the animal
    agg = agg.drop(columns=["ph_top_is_pet_max", "ph_top_is_pet_min", "ph_top_is_pet_std"])
    agg = agg.rename(columns={"ph_top_is_pet_mean": "ph_share_pet_photos"})
    return agg.reset_index()


def label_text_features(meta):
    words = meta["words"]
    tfidf = TfidfVectorizer(min_df=5, token_pattern=r"[^ ]+", sublinear_tf=True)
    mat = tfidf.fit_transform(words["label_text"])
    comps = TruncatedSVD(n_components=N_LABEL_SVD, random_state=SEED).fit_transform(mat)
    out = pd.DataFrame(comps, columns=[f"ph_label_svd_{i}" for i in range(N_LABEL_SVD)])
    out.insert(0, "PetID", words["PetID"].values)
    return out


def add_photo_meta(X, X_test, features):
    """Merge the all-photo features onto the baseline feature frames."""
    meta = load_all_photo_meta()
    extra = photo_features(meta).merge(label_text_features(meta), on="PetID", how="outer")
    X = X.merge(extra, on="PetID", how="left")
    X_test = X_test.merge(extra, on="PetID", how="left")
    return X, X_test, features + [c for c in extra.columns if c != "PetID"]


def main():
    train = pd.read_csv(DATA / "train" / "train.csv")
    test = pd.read_csv(DATA / "test" / "test.csv")

    X, X_test, features = build_features(train, test)
    X, X_test, features = add_photo_meta(X, X_test, features)
    run_cv(train, X, X_test, features, tag="v2")


if __name__ == "__main__":
    main()
