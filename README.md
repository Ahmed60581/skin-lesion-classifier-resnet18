# DermaScan

Binary triage of dermoscopic skin lesions: **benign** or **malignant**, with a Grad-CAM heat map
that shows which part of the image moved the score. ResNet-18 pretrained on ImageNet, fine-tuned on
HAM10000, served by FastAPI on one page.

![The page](screenshot.jpg)

## Results

One run of `notebook/dermascan_HAM10000.ipynb` on a free Colab T4, 19 December 2026. The test split is
scored once, at the threshold tuned on validation.

| Metric | Value |
| --- | --- |
| Accuracy | 0.8768 |
| Precision | 0.6877 |
| Recall | 0.6970 |
| F1 | 0.6923 |
| ROC-AUC | 0.9155 |
| Threshold (tuned on validation) | 0.75 |
| Test images | 1494 |
| Confusion matrix | TN 1103 · FP 94 · FN 90 · TP 207 |
| Best validation AUC | 0.9135 |

Read it honestly. The threshold came out high, 0.75, which buys precision at the cost of recall: of the
297 malignant lesions in the test split, 90 (30.3%) were answered benign, and 94 of the 1197 benign
lesions were flagged malignant. Accuracy 87.7% is also only 7.6 points above always answering benign
(80.1% on this split), which is why the confusion matrix matters more than the headline. One run, one
seed, no repeats, so there is no confidence interval here.

## Dataset

**HAM10000** ("Human Against Machine with 10000 training images"), 10,015 **dermoscopic** images of
pigmented skin lesions from two sources, collected by the Medical University of Vienna and the
Department of Dermatology of the Medical University of Graz.

- Paper: Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of
  multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018).
  <https://doi.org/10.1038/sdata.2018.161>
- Dataset on Kaggle: `kmader/skin-cancer-mnist-ham10000` (CC BY-NC-SA 4.0 for the images, as
  published on Kaggle).
- Download route used here, with no credentials: `kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")`
  first, and if that raises, the anonymous Hugging Face mirror `marmal88/skin_cancer`, which serves the
  same `HAM10000_metadata.csv` plus the images inside eight parquet shards. `src/data.py` and the
  notebook both try Kaggle, fall back to the mirror, then assert the row count, the image files and
  all seven diagnoses before anything is trained.

What the images are: a dermatoscope pressed against the skin, one lesion per frame, 600×450, evenly
lit and magnified. That is a very different kind of image from a phone photo of a mole.

The seven raw diagnoses are folded into the two answers by one constant at the top of `src/data.py`:

```python
LABEL_MAP = {"akiec": 1, "bcc": 1, "mel": 1, "bkl": 0, "df": 0, "nv": 0, "vasc": 0}
```

`mel` (melanoma), `bcc` (basal cell carcinoma) and `akiec` (Bowen's disease) are malignant, the other
four are benign. 1,954 of the 10,015 images are malignant (19.5%), which is why the loss is weighted
binary cross-entropy.

## Split

Grouped by `lesion_id`, not by image: 7,470 lesions, shuffled with seed 42, cut 70 / 15 / 15. Every
image of a lesion lands in one split, and the code asserts that no lesion appears in two.

| Split | Images | Lesions | Malignant share |
| --- | --- | --- | --- |
| Train | 6,975 | 5,229 | 0.191 |
| Validation | 1,546 | 1,120 | 0.208 |
| Test | 1,494 | 1,121 | 0.199 |

These are counts of the dataset, computed from the metadata; they are not model results.

## Model

- ResNet-18, ImageNet weights, a new head (`Dropout(0.3)` → `Linear(512, 1)`), one logit, sigmoid at
  inference.
- Weighted `BCEWithLogitsLoss`, `pos_weight = negatives / positives` from the training split only.
- Two stages: 3 epochs with the backbone frozen at LR 1e-3, then 7 epochs with the whole network
  unfrozen at LR 1e-4 on the trunk and 1e-3 on the head, cosine schedule, BatchNorm kept in inference
  mode in stage two.
- Augmentation: random resized crop (0.75-1.0), horizontal and vertical flip, ±20° rotation, mild
  colour jitter. Evaluation: resize to 256, centre crop 224.
- The checkpoint with the best validation ROC-AUC is the one kept.
- The decision threshold is tuned on the **validation** split by F1 and then frozen. The test split is
  scored once, at that threshold, and never used to choose anything.

## Run it

**Train, on Colab.** Upload `notebook/dermascan_HAM10000.ipynb` at
<https://colab.research.google.com>, pick *Runtime → Change runtime type → T4 GPU*, then
*Runtime → Run all*. It installs what it needs, downloads HAM10000, trains, tunes the threshold,
scores the test split once, draws Grad-CAM and prints the results table to paste above. It writes
`resnet18_ham10000.pt`, `metrics.json` and `confusion_matrix.png`, zipped as `DermaX_model.zip`.

**Serve, locally.**

```bash
pip install -r requirements.txt
python -m src.train --data-dir data            # optional: reproduce training outside Colab
DERMASCAN_CHECKPOINT=checkpoints/resnet18_ham10000.pt uvicorn main:app --port 8000
```

Then open <http://127.0.0.1:8000>. One image at a time:

```bash
python -m src.predict --image path/to/lesion.jpg --out heatmap.png
```

`static/` also works opened on its own, but with no API behind it: the page says the backend is not
reachable instead of pretending to score anything.

## Testing on an image from another source

Anything that is not a HAM10000-style dermoscopic image is outside the training distribution, and the
score on it is not reliable. A phone photo of a mole brings different lighting, scale, focus, skin
tone coverage and framing, and the model has never seen that. The failure is not graceful: the score
can be confidently wrong in either direction, and the heat map then points at an artefact such as a
shadow, hair or the edge of the frame.

What to do instead: use dermoscopic images for a demo, say plainly when an image came from somewhere
else, and treat the score on it as a demonstration of the pipeline rather than a measurement. To use
phone photos for real, the model has to be trained or fine-tuned on them.

## Layout

```
README.md
LICENSE
requirements.txt
main.py                 FastAPI: POST /predict, GET /
src/init.py
src/data.py             download, label folding, group-aware split, loaders
src/model.py            backbone, head, freeze stages, checkpoints
src/train.py            two stages, threshold on validation, one test pass
src/predict.py          one image: answer, score, sentence, Grad-CAM
notebook/dermascan_HAM10000.ipynb   the Colab run that produces every number
static/index.html
static/style.css
static/app.js
screenshot.jpg
```

## Limits

- 10,015 images, 7,470 lesions, one dataset, two Austrian clinics. Not a population.
- The label is the histopathology of the lesion, not a clinical decision about a patient.
- Malignant is 19.5% of the data; on the test split, always answering benign scores 80.1% accuracy,
  which is why accuracy is reported next to recall and the confusion matrix.
- Not a medical device. No decision about a real lesion should rest on this.

## License

Code: MIT (see `LICENSE`). HAM10000 images keep their own license, CC BY-NC-SA 4.0 as published on
Kaggle; this repository does not redistribute the images, it downloads them.
