"""
Extract EfficientNet-B0 image embeddings for the first photo of each pet.

The first photo is the listing's profile picture, so it carries most of the
"first impression" signal. Using all ~73k photos would take ~4x longer on CPU
for what is usually a small extra gain.

Output: outputs/effnet_b0_first.npz with
    pet_ids  -> (N,)       PetID of each row
    feats    -> (N, 1280)  global-average-pooled features, float16

Pets with no photo are simply absent; the training script fills them with NaN.

Usage:
    python src/extract_effnet.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "petfinder-adoption-prediction"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
DST = OUT / "effnet_b0_first.npz"

BATCH = 64
WORKERS = 4


class FirstPhotos(Dataset):
    def __init__(self, items, transform):
        self.items = items          # list of (pet_id, path)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, path = self.items[i]
        try:
            img = Image.open(path).convert("RGB")
        except OSError:
            # a handful of files can be truncated; a black image is a safe stand-in
            img = Image.new("RGB", (224, 224))
        return self.transform(img)


def list_first_photos():
    items = []
    for csv, folder in (("train/train.csv", "train_images"), ("test/test.csv", "test_images")):
        pet_ids = pd.read_csv(DATA / csv, usecols=["PetID"])["PetID"]
        for pid in pet_ids:
            path = DATA / folder / f"{pid}-1.jpg"
            if path.exists():
                items.append((pid, path))
    return items


def main():
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights)
    model.classifier = torch.nn.Identity()  # keep the 1280-d pooled vector
    model.eval()

    items = list_first_photos()
    print(f"{len(items)} pets with at least one photo")
    loader = DataLoader(FirstPhotos(items, weights.transforms()), batch_size=BATCH,
                        num_workers=WORKERS, shuffle=False)

    feats, t0 = [], time.time()
    with torch.inference_mode():
        for b, x in enumerate(loader):
            feats.append(model(x).numpy().astype(np.float16))
            if b % 20 == 0:
                done = (b + 1) * BATCH
                rate = done / (time.time() - t0)
                print(f"  {min(done, len(items))}/{len(items)}  {rate:.0f} img/s  "
                      f"~{(len(items) - done) / rate / 60:.1f} min left", flush=True)

    np.savez_compressed(DST, pet_ids=np.array([p for p, _ in items]), feats=np.concatenate(feats))
    print(f"saved {DST}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
