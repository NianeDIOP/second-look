# Second Look

Photo packs for the shelter pets most likely to keep waiting. An entry for the Kaggle hackathon **PetFinder.my – AI Fur Good**.

A model estimates how likely a listing is to still be waiting for an adopter after 100 days. Donors give a US$3 photo pack to the pets most at risk. The pack contains a cropped profile photo, a poster and two posts to share. A ledger shows where every cent goes.

**Live demo:** https://second-look-8ru.pages.dev (the pets are fictional and payments are simulated)

## How it runs

Everything runs in the browser: there is no server, database or paid API, and photos never leave the device.

- `app/models/risk.json`: LightGBM model (about 1 MB), evaluated in plain JavaScript.
- `app/models/vision.onnx`: EfficientNet-B0 (ImageNet weights) through ONNX Runtime Web. It is only downloaded when someone adds a photo.

## Model

- **Target:** AdoptionSpeed = 4, meaning no adopter after 100 days.
- **Inputs:** the listing form and the profile photo, nothing a new user could not provide.
- **Validation:** five folds grouped by rescuer, with preprocessing fitted inside each fold.

| How the top 20% are chosen | Really waited over 100 days |
|---|---|
| At random | 28% |
| Oldest first | 40% |
| Logistic regression, 7 fields | 53% |
| This model | 59% (AUC 0.766) |

The model ranks who needs help first. It does not show that a photo pack speeds up adoption: see `src/check_light_model.py`.

## Reproduce

The quickest way is the notebook `notebooks/second_look_model.ipynb`: it rebuilds the photo features, the model, every check and the app's `risk.json`.


The competition data is **not** included. Download it from Kaggle into `petfinder-adoption-prediction/`.

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python src/extract_effnet.py      # photo embeddings, about 20 min on CPU
python src/light_model.py         # train and compare the light variants
python src/audit_model.py         # compare with simple rules, check groups
python src/export_web.py          # export the models to app/models
python tools/serve_app.py         # http://localhost:8123
python tools/test_app.py http://localhost:8123 <screenshot folder>
```

`src/baseline_lgbm.py`, `src/lgbm_v2_all_photos.py` and `src/lgbm_v3_effnet.py` are earlier experiments on the 5-class task.

## Licences

- Code: MIT.
- Documentation: CC BY 4.0.
- ONNX Runtime Web: MIT.
- Outfit and Figtree fonts: SIL Open Font License.
- EfficientNet-B0 weights: torchvision, BSD-3-Clause.

This project is not affiliated with PetFinder.my and sends no requests to its site.
