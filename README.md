# Amharic POS Tagger (Supervised First-Order HMM + Log-Space Viterbi)

**Course:** Natural Language Processing (`TSC-7261`), Addis Ababa University (AAU CTBE SiTE)  
**Instructor:** Fantahun B. (PhD)  
**Date:** December 2026  

**Group Members**

| No. | Name | ID |
| ---: | :--- | :--- |
| 1 | Abel Tesfa | UGR/3106/15 |
| 2 | Abenezer Solomon | UGR/5844/15 |
| 3 | Dagmawi Kassa | UGR/1821/15 |
| 4 | Eyasu Getaneh | UGR/4953/15 |
| 5 | Feven Issayas | UGR/9815/15 |


## 1. Environment Setup

Run from the repository root. The tagger uses NumPy for the HMM and Viterbi, Matplotlib/Seaborn for plots and scikit-learn for metrics only. No HMM or POS library is used.

```bash
uv venv .venv --python 3.9
source .venv/bin/activate
uv pip install numpy==2.0.2 pandas==2.3.3 matplotlib==3.9.4 seaborn==0.13.2 scikit-learn==1.6.1
```

The recorded run used Python 3.9.6. For a full run, place the two course datasets in `data/raw/`:
- [WIC](https://nlp.fi.muni.cz/projects/habit/download/wic.vert.gz) → `data/raw/wic.vert.gz` (keep compressed)
- [GPAC](https://drive.google.com/file/d/1jEOAORylTBAiNKes_JerD6gFF7cnLFyr/view?usp=sharing) → `data/raw/GPAC.txt` (1,063,098,071 bytes)

## 2. One-Command Full Reproduction

With the inputs above, one command regenerates the processed splits, model, tables, plots, worked trace, demos, WIC scores and GPAC predictions and scores. The [report](report/technical_report.md) and [error analysis](outputs/error_analysis/error_analysis.md) are written interpretations of these results.

```bash
python src/main.py
```

Seed 42 fixes the article split and the GPAC shuffle. Only training sentences contribute counts. The validation set selects the unknown-word strategy, threshold and smoothing by token accuracy. Use `python src/train_hmm.py` for validation experiments; do not use test or GPAC scores to choose settings.

The [50 validation settings](outputs/hmm/validation_tuning.csv) compare five mappings, two rare-word thresholds and five smoothing values. The selected model uses **Morph25 + learned affixes + word families** (`family`, `k=2`, `α=0.0001`). This supervised extension learns its [observation classes](src/unknown.py) only from training words and their labels. A class such as `<UNK_FAMILY_V>` is an emission symbol, not a forced prediction. The saved model includes the fitted mapping, so the GUI and CLI need no training data.

The model scored **89.03% on validation** and **88.71% on WIC test** (90.01% known, 83.83% unknown). With `k=2`, the HMM treats words seen zero, one or two times in training as unknown. Full MFT remembers every word seen at least once. The [frequency breakdown](outputs/evaluation/results.json) compares them on identical tokens. The [WIC error table](outputs/evaluation/wic_errors.tsv) records each mismatch with its sentence ID and one-based position.

## 3. Running Individual Components

*(Assuming `.venv` is activated with `source .venv/bin/activate`.)*

- **1. Preprocessing & article-level 80/10/10 split:**
  ```bash
  python src/preprocess.py
  ```
- **2. HMM MLE parameter estimation, add-α smoothing & validation tuning:**
  ```bash
  python src/train_hmm.py
  ```
- **3. Viterbi verification, underflow demo & 3+ Amharic sentences:**
  ```bash
  python src/viterbi.py
  ```
  The worked example uses a three-tag teaching HMM, not the trained 31-tag model. The JSON includes the parameter tables, scores, backpointers, final argmax and reverse path. The 110-token stress test joins two validation sequences for numerical illustration only.
- **4. Integrated POS Tagger (loads saved parameters from `models/`, no retraining):**
  The CLI, GUI and automatic GPAC tagger share a raw tokenizer and use WIC normalization. The tokenizer keeps numbers like `በ1993/94` intact but cannot reproduce every WIC boundary. For example, it splits `በአዲስ አበባ` into two words where WIC sometimes uses one token.
  - Web GUI (recommended for live demo):
    ```bash
    python src/gui/tagger.py --gui
    ```
    Select any of the five examples, or enter Amharic text and press **Tag text** (Ctrl/⌘ + Enter). Each word sits above its predicted WIC tag. A sand-colored dot marks unknown words. Expand **Viterbi path** to see the exact `<UNK_…>` mappings, previous tags and log scores. Each sentence starts with `START`, including after a line break.

    The GUI works offline. 
  - Text from CLI:
    ```bash
    python src/gui/tagger.py --text "ሰውሰራሽ አስተውሎት በዘመናዊው አለም ፈጣን ለውጥ እያመጣ ይገኛል።"
    ```
  - Interactive CLI prompt / 5 non-WIC demo sentences:
    ```bash
    python src/gui/tagger.py
    python src/gui/tagger.py --demo5
    ```
- **5. Held-out WIC Test evaluation + Most-Frequent-Tag baseline:**
  ```bash
  python src/evaluate.py
  ```
- **6. GPAC extraction, auto-tagging (500 sentences) & manual scoring:**
  ```bash
  python src/gpac_apply.py
  python src/gpac_apply.py --score-manual
  ```
