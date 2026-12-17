"""
Build notebooks/second_look_model.ipynb from the cells below.

Usage:
    python tools/build_notebook.py
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Second Look: which pets need help first?

This notebook trains and checks the model behind **Second Look** ([live demo](https://second-look-8ru.pages.dev), [code](https://github.com/NianeDIOP/second-look)).

Donors give a US$3 photo pack to pets that are likely to keep waiting for a home, so the model has one job: **rank listings by their chance of still having no adopter after 100 days.**

Sections:

1. Data and target
2. Photo embeddings
3. Grouped cross-validation
4. Is it better than simple rules?
5. Calibration and groups
6. What we tested and dropped
7. What the model does not prove
8. Export to the browser app, and a check that the app gives the same numbers
9. Cost per 1,000 users

Runs on CPU in about 30 minutes, or about 10 minutes with a GPU. It needs the PetFinder.my Adoption Prediction data as input, and internet access once to download the ImageNet weights of EfficientNet-B0.
""")

code(r'''
import json, os, time, warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

warnings.filterwarnings("ignore", category=UserWarning)
SEED, N_FOLDS, N_IMG = 42, 5, 32
OUT = Path(os.environ.get("SL_OUT", "/kaggle/working" if Path("/kaggle/working").exists() else "work"))
OUT.mkdir(parents=True, exist_ok=True)


def find_data():
    """Folder holding train/train.csv, wherever Kaggle mounted the dataset."""
    roots = [os.environ.get("SL_DATA", ""), "/kaggle/input", "petfinder-adoption-prediction", "../petfinder-adoption-prediction"]
    for root in filter(None, roots):
        root = Path(root)
        for pattern in ("train/train.csv", "*/train/train.csv", "*/*/train/train.csv"):
            hits = sorted(root.glob(pattern))
            if hits:
                return hits[0].parents[1]
    raise FileNotFoundError("Add the PetFinder.my Adoption Prediction data as an input of this notebook.")


DATA = find_data()
print("data:", DATA, "| output:", OUT, "| GPU:", torch.cuda.is_available())
''')

md("""
## 1. Data and target

The target is `AdoptionSpeed == 4`: no adopter after 100 days. We only use the training file, which has labels, and we never show individual listings here.

**Inputs are limited to what a new user can give us:** the form fields and the profile photo. We leave out the Google Vision and sentiment files, because the app would need paid services to compute them for each new listing. We also leave out the number of listings per rescuer, which a new user does not have.
""")

code(r'''
df = pd.read_csv(DATA / "train" / "train.csv")
y = (df.AdoptionSpeed == 4).astype(int).values
groups = df.RescuerID.values
CATEGORICAL = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "State",
               "Vaccinated", "Dewormed", "Sterilized", "Health", "MaturitySize", "FurLength"]
FORM = CATEGORICAL + ["Age", "Quantity", "Fee", "PhotoAmt", "VideoAmt"]

print(f"{len(df):,} listings from {df.RescuerID.nunique():,} rescuers")
print(f"{y.mean():.1%} still waiting after 100 days")
print(f"{(df.PhotoAmt == 0).mean():.1%} have no photo")
''')

md("""
## 2. Photo embeddings

A pretrained EfficientNet-B0 turns the profile photo (`<PetID>-1.jpg`) into 1,280 numbers. The app runs exactly the same network in the browser.

Preprocessing is the torchvision default: shorter side resized to 256, centre crop of 224, ImageNet normalisation. The result is cached, so the rest of the notebook can be re-run quickly.
""")

code(r'''
CACHE = OUT / "effnet_b0_first.npz"
image_dir = DATA / "train_images"


class FirstPhotos(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except OSError:
            img = Image.new("RGB", (224, 224))  # unreadable file: neutral stand-in
        return self.transform(img)


def extract(pet_ids):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    net = efficientnet_b0(weights=weights).eval().to(device)
    net.classifier = torch.nn.Identity()
    paths = [image_dir / f"{p}-1.jpg" for p in pet_ids]
    loader = torch.utils.data.DataLoader(FirstPhotos(paths, weights.transforms()), batch_size=64,
                                         num_workers=2 if os.name != "nt" else 0)
    feats, t0 = [], time.time()
    with torch.inference_mode():
        for x in loader:
            feats.append(net(x.to(device)).float().cpu().numpy())
    print(f"{len(paths):,} photos in {time.time() - t0:.0f}s on {device}")
    return np.concatenate(feats)


if CACHE.exists():
    cached = np.load(CACHE)
    emb_ids, emb = cached["pet_ids"], cached["feats"].astype(np.float32)
else:
    emb_ids = np.array([p for p in df.PetID if (image_dir / f"{p}-1.jpg").exists()])
    assert len(emb_ids), f"no photos found in {image_dir}: check that train_images is part of the input"
    emb = extract(emb_ids)
    np.savez_compressed(CACHE, pet_ids=emb_ids, feats=emb.astype(np.float16))

row = {p: i for i, p in enumerate(emb_ids)}
photos = np.full((len(df), emb.shape[1]), np.nan, dtype=np.float32)
for i, p in enumerate(df.PetID):
    if p in row:
        photos[i] = emb[row[p]]
print(f"embeddings for {(~np.isnan(photos[:, 0])).sum():,} of {len(df):,} listings")
''')

md("""
## 3. Grouped cross-validation

No rescuer appears in both the train and test files, and a new user is also a new rescuer. So we use **five folds grouped by rescuer**, stratified on the target.

Everything learned from data is learned inside the training part of each fold: category lists, PCA of the photo embedding and TF-IDF. The number of trees is chosen on 15% of the training rescuers, never on the fold being scored.
""")

code(r'''
PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 40,
          "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
          "cat_smooth": 20, "verbose": -1, "seed": SEED, "num_threads": 4}


def form_features(d):
    X = d[FORM].copy()
    X["pure_breed"] = ((d.Breed2 == 0) | (d.Breed2 == d.Breed1)).astype(int)
    X["n_colors"] = (d[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    X["fee_per_pet"] = d.Fee / d.Quantity
    X["photos_per_pet"] = d.PhotoAmt / d.Quantity
    X["no_name"] = (d.Name.fillna("").str.strip() == "").astype(int)
    return X


class Featurizer:
    """What is learned on training rows and shipped with the app."""

    def __init__(self, text=False, photo=True):
        self.text, self.photo = text, photo

    def fit(self, d, ph):
        self.cats = {c: np.sort(d[c].unique()) for c in CATEGORICAL}
        if self.photo:
            self.pca = PCA(N_IMG, random_state=SEED).fit(ph[~np.isnan(ph[:, 0])])
        if self.text:
            self.tfidf = TfidfVectorizer(min_df=3, max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
            self.svd = TruncatedSVD(16, random_state=SEED).fit(self.tfidf.fit_transform(d.Description.fillna("")))
        return self

    def transform(self, d, ph):
        X = form_features(d).reset_index(drop=True)
        for c in CATEGORICAL:  # unseen categories become missing
            X[c] = pd.Categorical(X[c].where(X[c].isin(self.cats[c])), categories=self.cats[c])
        if self.photo:
            comps, ok = np.full((len(X), N_IMG), np.nan), ~np.isnan(ph[:, 0])
            comps[ok] = self.pca.transform(ph[ok])
            X = X.join(pd.DataFrame(comps, columns=[f"img_{i}" for i in range(N_IMG)]))
        if self.text:
            comps = self.svd.transform(self.tfidf.transform(d.Description.fillna("")))
            X = X.join(pd.DataFrame(comps, columns=[f"txt_{i}" for i in range(16)]))
        return X


def n_trees(X, yy, gg):
    tr, va = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(X, yy, gg))
    m = lgb.train(PARAMS, lgb.Dataset(X.iloc[tr], yy[tr]), 2000, valid_sets=[lgb.Dataset(X.iloc[va], yy[va])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.best_iteration


FOLDS = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(df, y, groups))


def cross_validate(text=False, photo=True):
    oof, trees = np.zeros(len(y)), []
    for tr, va in FOLDS:
        f = Featurizer(text, photo).fit(df.iloc[tr], photos[tr])
        Xtr, Xva = f.transform(df.iloc[tr], photos[tr]), f.transform(df.iloc[va], photos[va])
        n = n_trees(Xtr, y[tr], groups[tr])
        oof[va] = lgb.train(PARAMS, lgb.Dataset(Xtr, y[tr]), n).predict(Xva)
        trees.append(n)
    return oof, trees


t0 = time.time()
oof, trees = cross_validate()
print(f"out-of-fold AUC {roc_auc_score(y, oof):.3f}, trees per fold {trees}, {time.time() - t0:.0f}s")
''')

md("""
## 4. Is it better than simple rules?

A shelter could rank pets without any machine learning: oldest first, fewest photos first, or with a small logistic regression. A donor's question is: **if I can only help one pet in five, how many of the pets you picked would really have waited more than 100 days?**

The intervals come from resampling rescuers (500 draws), so that the pets of one shelter stay together.
""")

code(r'''
simple = pd.DataFrame({"log_age": np.log1p(df.Age), "cat": df.Type == 2, "photos": np.log1p(df.PhotoAmt),
                       "mixed": df.Breed1 == 307, "sterilized": df.Sterilized == 1, "fee": df.Fee > 0,
                       "quantity": df.Quantity}).astype(float).values
logit = np.zeros(len(y))
for tr, va in FOLDS:
    logit[va] = make_pipeline(StandardScaler(), LogisticRegression()).fit(simple[tr], y[tr]).predict_proba(simple[va])[:, 1]

rng = np.random.default_rng(0)
tie = rng.random(len(y)) * 1e-6  # breaks ties in integer rules
rankers = {"At random": rng.random(len(y)), "Oldest first": df.Age.values + tie,
           "Fewest photos first": -df.PhotoAmt.values + tie, "Logistic regression, 7 fields": logit,
           "Second Look model": oof}

codes = pd.factorize(groups)[0]
members = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
boots = [np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]) for _ in range(500)]


def top_share(score, idx, share=0.2):
    k = int(len(idx) * share)
    return y[idx][np.argsort(-score[idx])[:k]].mean()


rows = []
for name, s in rankers.items():
    b = [top_share(s, i) for i in boots]
    rows.append({"ranking": name, "AUC": roc_auc_score(y, s), "long wait in top 20%": top_share(s, np.arange(len(y))),
                 "95% interval": f"{np.percentile(b, 2.5):.1%} to {np.percentile(b, 97.5):.1%}"})
table = pd.DataFrame(rows).set_index("ranking")
display(table.style.format({"AUC": "{:.3f}", "long wait in top 20%": "{:.1%}"}))

gain = [top_share(oof, i) - top_share(logit, i) for i in boots]
print(f"gain over the logistic regression: {top_share(oof, np.arange(len(y))) - top_share(logit, np.arange(len(y))):+.1%} "
      f"(95% interval {np.percentile(gain, 2.5):+.1%} to {np.percentile(gain, 97.5):+.1%})")

fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(table.index[::-1], table["long wait in top 20%"][::-1], color=["#8b9aa3"] * 4 + ["#0b7672"])
ax.axvline(y.mean(), color="black", lw=1)
ax.set_xlabel("share of the top 20% that really waited over 100 days")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
plt.tight_layout()
plt.show()
''')

md("""
## 5. Calibration and groups

The app shows the estimate as a percentage, so it has to mean what it says. We sort listings into ten groups by estimate and compare each group's average estimate with what really happened.
""")

code(r'''
bins = pd.qcut(oof, 10, labels=False)
cal = pd.DataFrame({"estimate": oof, "real": y}).groupby(bins).mean()
print(f"Brier score: model {brier_score_loss(y, oof):.4f}, logistic {brier_score_loss(y, logit):.4f}, "
      f"constant {y.mean() * (1 - y.mean()):.4f}")
print(f"mean gap between estimate and reality: {(cal.estimate - cal.real).abs().mean():.1%}")

fig, ax = plt.subplots(figsize=(4, 4))
ax.plot([0, 0.8], [0, 0.8], color="#8b9aa3", lw=1)
ax.plot(cal.estimate, cal.real, "o-", color="#0b7672")
ax.set_xlabel("estimated chance of a long wait")
ax.set_ylabel("observed share")
plt.tight_layout()
plt.show()

states = pd.read_csv(DATA / "StateLabels.csv").set_index("StateID").StateName if (DATA / "StateLabels.csv").exists() else {}
slices = {"dogs": df.Type == 1, "cats": df.Type == 2, "under 4 months": df.Age < 4, "4 to 12 months": df.Age.between(4, 12),
          "over 1 year": df.Age > 12, "no photo": df.PhotoAmt == 0,
          **{states.get(s, str(s)): df.State == s for s in df.State.value_counts().index[:6]}}
display(pd.DataFrame([{"group": g, "listings": m.sum(), "AUC": roc_auc_score(y[m], oof[m]),
                       "estimated": oof[m].mean(), "observed": y[m].mean()} for g, m in ((g, m.values) for g, m in slices.items())])
        .set_index("group").style.format({"AUC": "{:.3f}", "estimated": "{:.1%}", "observed": "{:.1%}"}))
''')

md("""
## 6. What we tested and dropped

**The description text.** We compare the same model with and without a TF-IDF summary of the text, on the same folds.
""")

code(r'''
oof_text, _ = cross_validate(text=True, photo=True)
diff = [roc_auc_score(y[i], oof_text[i]) - roc_auc_score(y[i], oof[i]) for i in boots]
print(f"AUC with text {roc_auc_score(y, oof_text):.3f} vs without {roc_auc_score(y, oof):.3f}; "
      f"gain 95% interval {np.percentile(diff, 2.5):+.4f} to {np.percentile(diff, 97.5):+.4f}")
''')

md("""
The interval includes zero, so the app does not use the text, and we do not sell text rewriting.

## 7. What the model does not prove

The pack improves photos, so it is tempting to read the model as "more and better photos lead to faster adoption". We check how far the data supports that.

We fit a linear model of the long-wait rate twice: once across all listings, and once only *within* each rescuer, by removing each rescuer's average. Errors are clustered by rescuer.
""")

code(r'''
words = df.Description.fillna("").str.split().str.len()
A = pd.DataFrame({"photos 2 to 4 (vs 0 or 1)": df.PhotoAmt.between(2, 4), "photos 5+ (vs 0 or 1)": df.PhotoAmt >= 5,
                  "description 80+ words (vs under 20)": words >= 80, "has a fee": df.Fee > 0,
                  "cat": df.Type == 2, "log age": np.log1p(df.Age), "quantity": df.Quantity,
                  "sterilised": df.Sterilized == 1, "vaccinated": df.Vaccinated == 1, "mixed breed": df.Breed1 == 307}).astype(float)


def linear(A, target, within):
    if within:
        A = A - A.groupby(codes).transform("mean")
        target = target - pd.Series(target).groupby(codes).transform("mean").values
    else:
        A, target = A - A.mean(), target - target.mean()
    M = A.values
    beta = np.linalg.lstsq(M, target, rcond=None)[0]
    score = pd.DataFrame((target - M @ beta)[:, None] * M).groupby(codes).sum().values
    inv = np.linalg.inv(M.T @ M)
    return beta, np.sqrt(np.diag(inv @ score.T @ score @ inv))


(b1, s1), (b2, s2) = linear(A, y.astype(float), False), linear(A, y.astype(float), True)
display(pd.DataFrame({"all listings": [f"{100 * b:+.1f} ± {196 * s:.1f}" for b, s in zip(b1, s1)],
                      "same rescuer": [f"{100 * b:+.1f} ± {196 * s:.1f}" for b, s in zip(b2, s2)]},
                     index=A.columns).head(4).rename_axis("change in long-wait rate, points"))
''')

md("""
Across all listings, five photos or more go with a much lower long-wait rate. Within the same rescuer, most of that gap disappears and the interval includes zero. **Much of the difference comes from who posts the photos.**

This is why Second Look uses the model to decide **who should be helped first**, which is what sections 4 and 5 validate. It does not promise that a pack will speed up adoption. Testing that would need a trial: give packs at random to half of a group of similar pets and compare waiting times.

## 8. Export to the browser app

The final model is trained on all listings with the median number of trees from cross-validation. It is saved as plain JSON, which the app evaluates in about 40 lines of JavaScript: the trees, the PCA and the category lists.

To make sure the app gives the same numbers as this notebook, we re-implement the app's tree walk in Python and compare it with LightGBM.
""")

code(r'''
feat = Featurizer().fit(df, photos)
X = feat.transform(df, photos)
final = lgb.train(PARAMS, lgb.Dataset(X, y), int(np.median(trees)))


def pack(node, rows):
    """Leaf: [value]. Split: [feature, is_categorical, threshold(s), left, right, missing_goes_left]."""
    i = len(rows)
    rows.append(None)
    if "leaf_value" in node:
        rows[i] = [round(node["leaf_value"], 7)]
        return i
    cat = node["decision_type"] == "=="
    thr = [int(v) for v in node["threshold"].split("||")] if cat else node["threshold"]
    nan_left = 0 if cat else int(node["default_left"] if node["missing_type"] == "NaN" else 0 <= thr)
    left, right = pack(node["left_child"], rows), pack(node["right_child"], rows)
    rows[i] = [node["split_feature"], int(cat), thr, left, right, nan_left]
    return i


forest = []
for t in final.dump_model()["tree_info"]:
    rows = []
    pack(t["tree_structure"], rows)
    forest.append(rows)


def app_predict(x):
    """Same logic as predict() in app/js/model.js."""
    s = 0.0
    for tree in forest:
        node = tree[0]
        while len(node) > 1:
            f, is_cat, thr, left, right, nan_left = node
            v = x[f]
            go_left = nan_left if np.isnan(v) else (v in thr) if is_cat else v <= thr
            node = tree[left if go_left else right]
        s += node[0]
    return 1 / (1 + np.exp(-s))


codes_X = X.copy()
for c in CATEGORICAL:
    codes_X[c] = codes_X[c].cat.codes.replace(-1, np.nan)
sample = rng.choice(len(X), 500, replace=False)
gap = np.abs([app_predict(codes_X.values[i].astype(float)) for i in sample] - final.predict(X.iloc[sample]))
print(f"{len(forest)} trees; largest gap between app logic and LightGBM over 500 listings: {gap.max():.2e}")

risk = {"features": list(X.columns), "cats": {c: [int(v) for v in feat.cats[c]] for c in CATEGORICAL},
        "trees": forest, "pca_mean": np.round(feat.pca.mean_, 5).tolist(), "pca": np.round(feat.pca.components_, 5).tolist(),
        "quantiles": np.round(np.quantile(oof, np.linspace(0, 1, 101)), 4).tolist(), "base_rate": round(float(y.mean()), 4)}
(OUT / "risk.json").write_text(json.dumps(risk, separators=(",", ":")))
print(f"risk.json: {(OUT / 'risk.json').stat().st_size / 1e6:.2f} MB")
''')

md("""
The photo network is exported to ONNX with its ImageNet weights, plus two small heads: the probability of a dog or a cat, used to refuse photos without an animal, and a heat map, used to centre the crop. The export script is `src/export_web.py` in the repository. It needs the `onnx` and `onnxscript` packages, so we run it there rather than here.

The repository's browser test (`tools/test_app.py`) also checks the end of the chain. On 210 past listings, the app and LightGBM give the same result. When the browser computes the photo embedding itself, the gap is 1.2 points on average and 8 at most, over 60 photos.

## 9. Cost per 1,000 users

There is no server: the model runs on the visitor's device and the site is static. The photo model and its runtime are downloaded once, only by people who check a photo: about 35 MB.
""")

code(r'''
fee = lambda amount: 0.029 * amount + 0.30  # assumed card fee, to confirm with the provider
print(f"card fee on a US$3 pack: US${fee(3):.2f} ({fee(3) / 3:.0%}); on a US$15 five-pack: {fee(15) / 15:.1%}")
print(pd.DataFrame([{"users who give a pack": f"{r:.1%}", "packs": 1000 * r, "collected (US$)": 3000 * r,
                     "after card fees (US$)": 1000 * r * (3 - fee(3))} for r in (0.005, 0.01, 0.03)]).to_string(index=False))
''')

md("""
These rates are scenarios, not measurements. The main cost is the card fee on small payments, which is why five-pack gifts are our next step.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                               "language_info": {"name": "python"}})
dst = ROOT / "notebooks" / "second_look_model.ipynb"
dst.parent.mkdir(exist_ok=True)
nbf.write(nb, dst)
print(f"written {dst} ({len(cells)} cells)")
