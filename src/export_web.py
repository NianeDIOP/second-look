"""
Export the "form+photo" risk model for the browser app.

  app/models/vision.onnx  EfficientNet-B0: photo -> embedding, animal map, P(dog) and P(cat)
  app/models/risk.json    LightGBM trees, PCA, categories, reference risk quantiles
  outputs/web_parity.json Python predictions used to test the JavaScript port

Text features are dropped: they add nothing measurable (src/check_light_model.py)
and would force us to ship a 20k-word vocabulary.

Needs the `onnx` and `onnxscript` packages, plus outputs of extract_effnet.py and
light_model.py.

Usage:
    python src/export_web.py
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from baseline_lgbm import CATEGORICAL, DATA, OUT, ROOT
from light_model import PARAMS, Featurizer, cross_val, load_photos, scores

APP = ROOT / "app" / "models"
DOGS, CATS = range(151, 269), range(281, 286)  # ImageNet class ids


class Vision(torch.nn.Module):
    def __init__(self):
        super().__init__()
        net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1).eval()
        self.features, self.head = net.features, net.classifier[1]
        animals = list(DOGS) + list(CATS)
        mask = torch.zeros(1000, 2)
        mask[list(DOGS), 0] = 1
        mask[list(CATS), 1] = 1
        self.register_buffer("mask", mask)
        # class activation map of "dog or cat" relative to everything else
        w = self.head.weight.detach()
        self.register_buffer("cam_w", (w[animals].mean(0) - w.mean(0)).view(1, -1, 1, 1))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # x: RGB in 0..1, 1x3x224x224
        f = self.features((x - self.mean) / self.std)
        emb = f.mean((2, 3))
        p_animal = torch.softmax(self.head(emb), 1) @ self.mask  # [dog, cat]
        return emb, (f * self.cam_w).sum(1), p_animal


def pack_tree(node, rows):
    """Flatten one tree. Leaf: [value]. Split: [feat, kind, threshold, left, right, nan_left]."""
    i = len(rows)
    rows.append(None)
    if "leaf_value" in node:
        rows[i] = [round(node["leaf_value"], 7)]
        return i
    cat = node["decision_type"] == "=="
    thr = [int(v) for v in node["threshold"].split("||")] if cat else node["threshold"]
    # LightGBM sends missing categories right, and reads NaN as 0 when a
    # feature had no missing value during training
    miss = node["missing_type"]
    nan_left = 0 if cat else int(node["default_left"] if miss == "NaN" else 0 <= thr)
    left = pack_tree(node["left_child"], rows)
    right = pack_tree(node["right_child"], rows)
    rows[i] = [node["split_feature"], int(cat), thr, left, right, nan_left]
    return i


def main():
    df = pd.read_csv(DATA / "train" / "train.csv")
    y = (df.AdoptionSpeed == 4).astype(int).values
    photos = load_photos(df.PetID.values)

    def make_xy(tr, va):
        f = Featurizer(False, True).fit(df.iloc[tr], photos[tr])
        return f.transform(df.iloc[tr], photos[tr]), f.transform(df.iloc[va], photos[va])

    oof, rounds = cross_val(y, df.RescuerID.values, make_xy)
    metrics = {k: round(float(v), 4) for k, v in scores(y, oof).items()}
    print("cross-validated:", metrics)

    feat = Featurizer(False, True).fit(df, photos)
    X = feat.transform(df, photos)
    model = lgb.train(PARAMS, lgb.Dataset(X, y), int(np.median(rounds)))
    dump = model.dump_model()
    trees = []
    for t in dump["tree_info"]:
        rows = []
        pack_tree(t["tree_structure"], rows)
        trees.append(rows)

    names = pd.read_csv(DATA / "BreedLabels.csv").set_index("BreedID").BreedName
    breeds = {}
    for kind in (1, 2):
        n = df[df.Type == kind].Breed1.value_counts()
        breeds[kind] = sorted(([int(i), names[i]] for i in n.index[n >= 20] if i in names.index), key=lambda b: b[1])

    risk = {
        "features": list(X.columns),
        "cats": {c: [int(v) for v in feat.cats[c]] for c in CATEGORICAL},
        "trees": trees,
        "pca_mean": np.round(feat.pca.mean_, 5).tolist(),
        "pca": np.round(feat.pca.components_, 5).tolist(),
        "quantiles": np.round(np.quantile(oof, np.linspace(0, 1, 101)), 4).tolist(),
        "base_rate": round(float(y.mean()), 4), "metrics": metrics, "breeds": breeds,
    }
    (APP / "risk.json").write_text(json.dumps(risk, separators=(",", ":")), encoding="utf-8")

    vision = Vision()
    torch.onnx.export(vision, (torch.rand(1, 3, 224, 224),), str(APP / "vision.onnx"),
                      input_names=["image"], output_names=["embedding", "animal_map", "p_animal"],
                      opset_version=18, dynamo=True, external_data=False)

    # rows for the JavaScript parity test: forms + embeddings + expected risk
    pick = np.random.default_rng(0).choice(len(df), 200, replace=False)
    pick = np.r_[pick, np.flatnonzero(df.PhotoAmt == 0)[:10]]
    expected = model.predict(X.iloc[pick])
    cols = CATEGORICAL + ["Age", "Quantity", "Fee", "PhotoAmt", "VideoAmt"]
    cases = [{"id": df.PetID[i], "form": {**{c: float(df[c][i]) for c in cols},
                                           "no_name": int(not str(df.Name.fillna("")[i]).strip())},
              "emb": None if np.isnan(photos[i, 0]) else photos[i].round(5).tolist(), "risk": float(p)}
             for i, p in zip(pick, expected)]
    (OUT / "web_parity.json").write_text(json.dumps(cases), encoding="utf-8")
    for f in APP.iterdir():
        print(f.name, f"{f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
