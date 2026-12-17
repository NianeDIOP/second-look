"""
v3: v2 features + EfficientNet-B0 embeddings of the profile photo.

The raw embedding is 1280-d, too wide for trees on 15k rows, so it is
compressed with PCA. PCA is fitted on train+test images together: it never
sees the target, so this does not leak labels.

Run src/extract_effnet.py once before this script.

Usage:
    python src/lgbm_v3_effnet.py
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from baseline_lgbm import DATA, OUT, SEED, build_features, run_cv
from lgbm_v2_all_photos import add_photo_meta

N_IMG_PCA = 32
EMB = OUT / "effnet_b0_first.npz"


def add_effnet(X, X_test, features):
    if not EMB.exists():
        raise SystemExit(f"{EMB} not found, run src/extract_effnet.py first")
    emb = np.load(EMB)
    feats = emb["feats"].astype(np.float32)

    pca = PCA(n_components=N_IMG_PCA, random_state=SEED)
    comps = pca.fit_transform(feats)
    print(f"image PCA: {N_IMG_PCA} comps keep {pca.explained_variance_ratio_.sum():.1%} of variance")

    cols = [f"img_pca_{i}" for i in range(N_IMG_PCA)]
    img = pd.DataFrame(comps, columns=cols)
    img.insert(0, "PetID", emb["pet_ids"])
    # pets without a photo end up NaN here, which LightGBM handles natively
    X = X.merge(img, on="PetID", how="left")
    X_test = X_test.merge(img, on="PetID", how="left")
    return X, X_test, features + cols


def main():
    train = pd.read_csv(DATA / "train" / "train.csv")
    test = pd.read_csv(DATA / "test" / "test.csv")

    X, X_test, features = build_features(train, test)
    X, X_test, features = add_photo_meta(X, X_test, features)
    X, X_test, features = add_effnet(X, X_test, features)
    run_cv(train, X, X_test, features, tag="v3")


if __name__ == "__main__":
    main()
