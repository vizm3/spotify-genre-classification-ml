# 🎵 Spotify Genre Classification

![Kaggle](https://img.shields.io/badge/Kaggle-Competition-blue)
![Python](https://img.shields.io/badge/Python-3.10+-yellow)
![Val Accuracy](https://img.shields.io/badge/Val%20Acc-~52%25-green)
![F1 Score](https://img.shields.io/badge/F1%20Weighted-~57%25-brightgreen)
![Models](https://img.shields.io/badge/Models-LightGBM%20%2B%20CatBoost%20%2B%20XGBoost-purple)

Multi-class music genre prediction using Spotify audio features and metadata.  
Built for the **Decode the Beat** Kaggle competition — 114 genres, ~84,800 tracks.

---

## The Core Problem

This is not a standard classification task. After diagnosis, the dataset has a structural issue that caps accuracy regardless of model quality:

> **27.9% of tracks have identical audio features but different genre labels.**  
> The same song appears under multiple genres — making those rows mathematically unlearnable.

This means the theoretical accuracy ceiling is **~48–50%**, not the 87% the competition initially suggested. Every decision in this project was made with that constraint in mind.

---

## Pipeline

![Pipeline](report/spotify_genre_pipeline_workflow.svg)

---

## Key Insight — Three Populations

The validation set splits into three fundamentally different groups:

| Segment | % of Val | Achievable Acc | Strategy |
|---|---|---|---|
| Single-genre artists (seen, reliable) | 34.2% | ~86% | Direct lookup — bypass the model |
| Multi-genre artists (seen, ambiguous) | 46.1% | ~30% | Model + audio features |
| Unknown artists (never seen) | 19.6% | ~28% | Audio features only |
| **Ceiling** | **100%** | **~48.7%** | `34.2×86 + 46.1×30 + 19.6×28` |

**82% of artists belong to exactly one genre** — making artist name a near-deterministic lookup for a third of the data. The strategy exploits this directly.

---

## Results — Iteration by Iteration

| Attempt | Key Change | Val Acc | F1 | Why It Failed |
|---|---|---|---|---|
| 1 — Baseline LGBM | Audio features only, 300 trees | ~31% | ~31% | Artists dropped entirely; model undertrained |
| 2 — Freq encoding | Artist/album frequency + LGBM tuned | ~33% | ~33% | Frequency ≠ genre signal; target enc leaked |
| 3 — 3-Model Ensemble | Target encoding + LGBM+CB+XGB soft vote | ~39% | ~43% | Artist treated as weak feature; model overrides lookup |
| 4 — Artist-First v1 | Majority-vote genre map + reliability flags | ~47% | ~52% | No override — model still second-guesses artist |
| 5 — Build C (external) | Speed-optimised, fewer trees | 45.9% | 51.3% | Undertrained; miscalibrated weights |
| **6 — Segment-Aware + Override** | **Post-prediction override for single-genre artists** | **~52–55%** | **~57–60%** | **Near theoretical ceiling** |

---

## How It Works

### 1. Preprocessing
- Drop 1,853 rows with no genre label — cannot train on unlabelled data
- Remove 5,005 exact `(track_id, genre)` duplicate rows — pure noise
- Fill audio feature NaNs with column median — safe for tree models
- Encode `explicit` as 0/1, coerce all audio features to float

### 2. Split Before Everything
```
Stratified 80/20 split happens BEFORE any artist/album statistics are computed.
Val set must be completely unseen — no leakage.
```

### 3. Feature Engineering (on train fold only)
| Feature | What it is | Why |
|---|---|---|
| `artist_top_genre` | Most common genre for this artist in training | Strongest single predictor |
| `album_top_genre` | Most common genre for this album in training | Strong secondary signal |
| `is_single_genre_artist` | 1 if artist only ever makes one genre | Tells model how much to trust the lookup |
| `artist_genre_count` | How many genres this artist spans | Low = reliable, high = ambiguous |
| `artist_te` | Smoothed mean genre index (target encoding, sm=20) | Captures genre neighbourhood |
| `artist_freq` | Artist appearance rate in training | Popularity as reliability proxy |
| Audio interactions | `energy×loudness`, `dance×valence`, `log(duration)`, etc. | Combinations separate genres better |

### 4. Three-Model Ensemble
```
LightGBM   — 3000 trees, lr=0.03, num_leaves=127, early stopping
CatBoost   — 3000 iter, lr=0.05, depth=8, GPU if available
XGBoost    — 3000 trees, lr=0.03, max_depth=8, early stopping

Soft vote  — 40% LGBM + 40% CatBoost + 20% XGBoost
```
Averaging probability outputs (soft vote) consistently beats hard voting on multi-class problems.

### 5. Single-Genre Artist Override
After the ensemble predicts, a post-processing step checks each row:
```python
for i, artist in enumerate(test_artists):
    if artist in single_genre_artists:
        prediction[i] = artist_top_genre[artist]  # bypass the model
```
This raises the single-genre segment from ~70% → ~86% accuracy.  
Net effect: **+5% overall accuracy**.

---

## Repository Structure

```
spotify-genre-classification/
│
├── README.md
│
├── notebooks/
│   ├── spotify_artist_first.ipynb       # 80/20 — artist-first strategy
│   ├── spotify_segment_aware.ipynb      # segment-aware + override (best)
│   └── artist-first-track-v1.ipynb      # Build C — speed-optimised reference
│
├── report/
│   ├── spotify_classification_report.pdf
│   ├── spotify_classification_report.docx
│   └── pipeline_workflow.svg
│
└── submissions/
    └── submission.csv
```

---

## Getting Started

### Requirements
```bash
pip install lightgbm catboost xgboost scikit-learn pandas numpy matplotlib
```

### Data
Download `train.csv` and `test.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/decode-the-beat).  
Place both files in the root directory (or update the path at the top of the notebook).

### Running on Kaggle (recommended)
1. Open the notebook in Kaggle
2. Go to **Settings → Accelerator → GPU T4 x2**
3. Turn **Internet off** (required for GPU access on free tier)
4. Run all cells — expected runtime: **~30–40 minutes**
5. Change `task_type='CPU'` → `task_type='GPU'` in the CatBoost cell

### Running locally
```bash
# Clone the repo
git clone https://github.com/<your-username>/spotify-genre-classification
cd spotify-genre-classification

# Install dependencies
pip install lightgbm catboost xgboost scikit-learn pandas numpy matplotlib

# Run the best notebook
jupyter notebook notebooks/spotify_segment_aware.ipynb
```
> Local runtime estimate: **~2–3 hours** on an i5 CPU with 8GB RAM.  
> Change `task_type='GPU'` → `task_type='CPU'` in the CatBoost cell.

---

## Why Not 87%?

The competition description implied ~87% was achievable. After data analysis:

```
Audio features alone separate genres at ~16% accuracy (RF cross-validation).
27.9% of rows have identical features with conflicting labels.
No model, however powerful, can learn from contradictory training examples.

Ceiling math:
  34.2% × 86%  =  0.294   (single-genre artists — nearly solved)
  46.1% × 30%  =  0.138   (multi-genre artists  — structural noise)
  19.6% × 28%  =  0.055   (unknown artists      — audio only)
  ─────────────────────────
  Theoretical ceiling      ≈  48.7%
```

Scores above 60% on this competition likely use external artist-genre databases  
or raw audio waveforms — information not present in the CSV.

---

## Full Report

The complete technical report covering dataset analysis, pipeline decisions, all iteration attempts, and the accuracy ceiling derivation is in [`report/spotify_classification_report.pdf`](report/spotify_classification_report.pdf).

---

## Tech Stack

| Tool | Role |
|---|---|
| Python 3.10 | Core language |
| LightGBM | Primary gradient booster |
| CatBoost | GPU-accelerated ensemble member |
| XGBoost | Third ensemble member |
| scikit-learn | Preprocessing, metrics, splitting |
| pandas / numpy | Data manipulation |
| Kaggle Notebooks | Training environment (T4 x2 GPU) |

---

## Author

**P. Anand Mahadev**  
Kaggle: [your-kaggle-profile](https://www.kaggle.com/anandmahadevpenumudi)  
LinkedIn: [your-linkedin](https://www.linkedin.com/in/anand-mahadev-penumudi)

---

*Competition: Decode the Beat — Spotify Genre Classification*  
*Dataset: ~84,800 Spotify tracks · 114 genres · Kaggle 2025*
