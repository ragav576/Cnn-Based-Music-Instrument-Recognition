# 🎻 CNN-Based Musical Instrument Recognition

A Convolutional Neural Network that listens to a 3-second audio clip and predicts which instrument is playing — trained on the **IRMAS** dataset and built with **TensorFlow / Keras** and **Librosa**.

This work was published as *"Robust CNN-Based Musical Instrument Recognition with Enhanced Feature Learning"* at the **ICICT Conference 2025 (IEEE)**.

![Model Accuracy and Loss](assets/accuracy_loss_curves.png)

---

## Table of Contents

1. [What this project does](#what-this-project-does)
2. [How it works, in plain English](#how-it-works-in-plain-english)
3. [Dataset](#dataset)
4. [Pipeline](#pipeline)
5. [Model architecture](#model-architecture)
6. [Training setup](#training-setup)
7. [Results](#results)
8. [Where the model gets confused](#where-the-model-gets-confused)
9. [How this compares to other research](#how-this-compares-to-other-research)
10. [Repository structure](#repository-structure)
11. [Getting started](#getting-started)
12. [Limitations & future work](#limitations--future-work)
13. [Authors](#authors)
14. [Citation](#citation)
15. [License](#license)

---

## What this project does

Given a short audio clip, the model identifies **which single instrument is playing** out of 11 possibilities:

`Acoustic Guitar` · `Clarinet` · `Electric Guitar` · `Cello` · `Violin` · `Organ` · `Saxophone` · `Trumpet` · `Flute` · `Piano` · `Voice`

Instrument recognition like this is used in music search engines, automatic transcription, music tagging, and audio production tools — anywhere software needs to understand "what" is making a sound, not just detect that a sound exists.

## How it works, in plain English

Neural networks can't "listen" to raw audio the way we do, so the first step is turning sound into a picture. Every audio clip is converted into a **Mel spectrogram** — a heatmap where:
- the x-axis is time,
- the y-axis is frequency (pitch), scaled the way the human ear perceives pitch,
- the color/brightness is how loud that frequency is at that moment.

Different instruments create distinctive shapes in this heatmap because of their unique overtones and timbre. A piano note and a violin note at the same pitch look different once converted this way — and that visual difference is what the CNN learns to recognize, using the same kind of convolutional layers that are normally used for image classification.

## Dataset

The model is trained on **[IRMAS](https://www.upf.edu/web/mtg/irmas)** (Instrument Recognition in Musical Audio Signals), a standard benchmark for this task. The training split used here contains **6,705 three-second `.wav` clips**, each labeled with a single predominant instrument:

| Instrument | Code | Samples |
|---|---|---|
| Acoustic Guitar | `gac` | 637 |
| Clarinet | `cla` | 505 |
| Electric Guitar | `gel` | 760 |
| Cello | `cel` | 388 |
| Violin | `vio` | 580 |
| Organ | `org` | 682 |
| Saxophone | `sax` | 615 |
| Trumpet | `tru` | 577 |
| Flute | `flu` | 595 |
| Piano | `pia` | 721 |
| Voice | `voi` | 778 |
| **Total** | | **6,705** |

Audio was loaded with **Librosa** at a **22,050 Hz** sample rate — a common choice that keeps enough audio fidelity for timbre analysis while staying computationally light.

> The dataset itself is **not included in this repository** due to its size and license. See [Getting started](#getting-started) for download instructions.

## Pipeline

The full process has four stages: **preprocess → design → train & evaluate → compare**.

```
Raw .wav audio
      │
      ▼
Load with Librosa @ 22,050 Hz
      │
      ▼
Compute Mel spectrogram (128 Mel bands, 2048-pt FFT, 512 hop length)
      │
      ▼
Convert power → decibels (librosa.power_to_db)
      │
      ▼
Pad / truncate every spectrogram to a fixed 128 × 128 shape
      │
      ▼
Normalize (min-max scaling to [0, 1])
      │
      ▼
Add channel dimension → (128, 128, 1)
      │
      ▼
Stratified 80 / 20 train-test split
      │
      ▼
             3-block CNN
      │
      ▼
 Predicted instrument (softmax over 11 classes)
```

**Why a Mel spectrogram, specifically?** It's computed by taking the Short-Time Fourier Transform of the signal, passing the resulting power spectrogram through a bank of 128 Mel-scaled filters, and converting the result to decibels. This mirrors how the human ear resolves frequency and gives the CNN a representation where perceptually similar sounds also look visually similar.

## Model architecture

A compact 3-block Sequential CNN — deliberately kept small so it trains fast and generalizes well on a mid-sized dataset:

| Layer | Details | Output Shape | Params |
|---|---|---|---|
| Input | Mel spectrogram | (128, 128, 1) | 0 |
| Conv2D | 64 filters, 3×3, ReLU, L2 reg. | (126, 126, 64) | 640 |
| BatchNorm | | (126, 126, 64) | 256 |
| MaxPool | 2×2 | (63, 63, 64) | 0 |
| Conv2D | 128 filters, 3×3, ReLU, L2 reg. | (61, 61, 128) | 73,856 |
| BatchNorm | | (61, 61, 128) | 512 |
| MaxPool | 2×2 | (30, 30, 128) | 0 |
| Conv2D | 256 filters, 3×3, ReLU, L2 reg. | (28, 28, 256) | 295,168 |
| BatchNorm | | (28, 28, 256) | 1,024 |
| MaxPool | 2×2 | (14, 14, 256) | 0 |
| GlobalAveragePooling2D | replaces Flatten to cut params & overfitting | (256) | 0 |
| Dense | 256 units, ReLU, L2 reg. | (256) | 65,792 |
| Dropout | 50% | (256) | 0 |
| Dense (output) | 11 units, Softmax | (11) | 2,827 |
| **Total** | | | **≈ 440,075 params** |

Design choices worth calling out:
- **Increasing filter counts (64 → 128 → 256)** — early layers pick up simple patterns (edges/textures in the spectrogram), deeper layers combine these into instrument-specific timbral signatures.
- **BatchNorm after every conv layer** — stabilizes and speeds up training.
- **GlobalAveragePooling2D instead of Flatten** — drastically cuts the parameter count going into the dense layers, which helps fight overfitting on a dataset of this size.
- **L2 regularization + 50% Dropout** — a second and third line of defense against overfitting, on top of BatchNorm.

## Training setup

| Setting | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Optimizer | Adam, learning rate `5e-4` |
| Loss | Categorical cross-entropy |
| Batch size | 32 |
| Max epochs | 60 |
| LR schedule | `ReduceLROnPlateau` — halves the LR (down to a `1e-6` floor) after 3 epochs without validation-loss improvement |
| Early stopping | Patience of 10 epochs on validation loss, best weights restored |
| Train / test split | 80 / 20, stratified by class |
| Labels | One-hot encoded via `to_categorical` |

The notebook in this repo (`notebooks/EOC+MFC.ipynb`) also contains earlier experiment variants (different optimizer, deeper dense head, different normalization) that were tried and compared before settling on the configuration above, which produced the best and most stable validation performance.

## Results

**Peak validation accuracy: 78.37%** (epoch 51) · **Final test accuracy: 78.31%** · Training accuracy converges to ~91%.

![Model Accuracy and Loss](assets/accuracy_loss_curves.png)

*Left: training vs. validation accuracy across 60 epochs. Right: training vs. validation loss.* Training accuracy climbs steadily to ~91% while validation accuracy plateaus around 78%, and validation loss flattens out near 0.73–0.78 after roughly epoch 30 — the gap between the two curves is a sign of mild overfitting that the regularization (BatchNorm, L2, Dropout, early stopping) keeps in check but doesn't fully eliminate.

### Confusion matrix

![Confusion Matrix](assets/confusion_matrix.png)

Reading the matrix: rows are the true instrument, columns are what the model predicted, and the diagonal is where it got things right. Piano (`pia`), voice (`voi`), organ (`org`), and acoustic guitar (`gac`) are recognized very reliably. The instruments that trip the model up tend to share overlapping frequency content or playing technique — see the next section.

## Where the model gets confused

A handful of instrument pairs account for most of the mistakes:

- **Clarinet ↔ Flute** — both are woodwinds with smooth, tonal timbres and overlapping spectral shape.
- **Electric Guitar ↔ Acoustic Guitar** — closely related harmonic structure, since it's fundamentally the same instrument family.
- **Saxophone ↔ Trumpet** — both brass-adjacent, occupying similar frequency ranges.

These are exactly the kinds of instruments that are hard to tell apart from timbre alone — even for a human ear, in isolation — and matches the type of error you'd expect from a spectrogram-only approach with no source-separation or temporal-sequence modeling.

## How this comparison to other research

| Method | Model Parameters | Test Accuracy |
|---|---|---|
| Han et al. | 1,442k | 76.5% |
| Pons et al. | 743k | 75.2% |
| MTF + DNN (handcrafted features) | — | 70.8% |
| **This project (proposed CNN)** | **440k** | **78.37%** |

Despite using roughly **3× fewer parameters** than the Han et al. model and **not** relying on sliding-window analysis or multi-window aggregation (both prior works process 1-second slices and aggregate predictions), this model reaches a higher single-shot accuracy — suggesting that the architecture and regularization choices are doing meaningful work rather than just "more capacity = better."

## Repository structure

```
.
├── README.md                       # you are here
├── notebooks/
│   └── EOC+MFC.ipynb               # full experiment notebook (data loading → training → evaluation)
├── paper/
│   ├── Music_Instrument.pdf        # published ICICT 2025 paper
│   ├── MFC+EOC.tex                 # paper LaTeX source
│   ├── Letter of Acceptance ICICT-902.pdf
│   └── Technical Comments ICICT-902.pdf
├── slides/
│   ├── EOC+MFC.pptx                # presentation deck
│   └── ICICT.pptx                  # conference presentation
└── assets/
    ├── accuracy_loss_curves.png    # training curves shown above
    └── confusion_matrix.png        # confusion matrix shown above
```

> This layout is the recommended organization for the repo. If your local copy still has these files flat inside a single folder, move them into the structure above (or run the equivalent `git mv` commands) before pushing to GitHub.

## Getting started

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd cnn-music-instrument-recognition
pip install tensorflow librosa scikit-learn matplotlib seaborn numpy
```

### 2. Get the dataset

Download **IRMAS-TrainingData** (and optionally IRMAS-TestingData) from the [official IRMAS page](https://www.upf.edu/web/mtg/irmas) and extract it locally, e.g.:

```
IRMAS-TrainingData/
├── cel/
├── cla/
├── flu/
├── gac/
├── gel/
├── org/
├── pia/
├── sax/
├── tru/
├── vio/
└── voi/
```

### 3. Update the path and run

Open `notebooks/EOC+MFC.ipynb` and set:

```python
IRMAS_PATH = 'path/to/IRMAS-TrainingData'
```

Then run all cells. The notebook will:
1. Load every `.wav` file and convert it to a normalized Mel spectrogram.
2. Split the data (80/20, stratified).
3. Build and train the CNN described above.
4. Save the trained model (`.h5`).
5. Plot the accuracy/loss curves and confusion matrix shown in this README.

Training takes roughly 5–10 minutes on a single GPU (e.g., a free Colab T4 instance) for the full 60 epochs.

## Limitations & future work

- **Predominant-instrument only** — the model assumes one instrument per clip; it does not do multi-label detection for polyphonic mixtures with several simultaneous instruments.
- **No source separation** — instruments that share overlapping frequency content (clarinet/flute, sax/trumpet) remain the main source of error.
- **Mild overfitting** — the train/validation accuracy gap suggests there's still headroom from more data or stronger augmentation.

Natural next steps: CRNNs or attention-based architectures to model temporal structure, heavier data augmentation, testing alternative time-frequency representations (e.g., CQT, modulation-based features), and evaluating robustness to background noise and variable-length clips.

## Authors

Ragav S · Aamith Kishore T J · Sri Krishna P · Yaswanth Reddy B · Padmesh Sivalingam · Lekshmi C. R.
Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore, India

## Citation

If you use this work, please cite the ICICT 2025 paper included in `paper/Music_Instrument.pdf`:

```
P. Sivalingam, A. Kishore T J, S. Krishna P, Y. Reddy B, R. S, and L. C. R.,
"Robust CNN-Based Musical Instrument Recognition with Enhanced Feature Learning,"
Proceedings of the IEEE ICICT Conference, 2025.
```

## License

Add a license of your choice (e.g., MIT) here before making the repository public. The IRMAS dataset has its own license/citation terms — check the [official IRMAS page](https://www.upf.edu/web/mtg/irmas) before redistributing it.
