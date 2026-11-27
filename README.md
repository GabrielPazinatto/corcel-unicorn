# UNICORN — Two-Stage Error Detection and Normalization for L2 Portuguese (CORCEL)

Official codebase for **UNICORN** (*Unified Candidate Retrieval and Reranking for CORCEL Normalization*), a two-stage pipeline for **lexical error detection** and **candidate generation + reranking** on Brazilian Portuguese learner writing from the **CORCEL** (*Corpus de Redações de Celpe-Bras*) dataset.

> [!NOTE]
> **Privacy & Data Notice**: Raw Celpe-Bras learner essays, examinee annotations, precomputed corpus caches, and binary JamSpell language models are intentionally excluded from this repository to protect examinee privacy and comply with corpus access terms. Deterministic linguistic rule tables used by the pipeline are provided under [`data/rules/`](data/rules/).

---

## Architecture Overview

UNICORN decouples learner text normalization into two specialized stages:

1. **Stage 1 — Error Detection (`src/detection/`)**
   - Token-level binary classification optimized for **$F_2$ recall** ($\beta = 2.0$, decision threshold $\theta^* = 0.15$) using 5-fold `GroupKFold` grouped by examinee essay/user.
   - Extracts lightweight lexical, orthographic, subword, and dictionary features (`TabularFeatureExtractor`) for a LightGBM classifier (`TabularErrorDetector`), avoiding examinee/metadata leakage.

2. **Stage 2A — Morphologically Expanded Candidate Retrieval (`src/retriever.py`, `src/expansion.py`)**
   - Combines a sanitized JamSpell Portuguese model (candidate pool $K = 20$) with deterministic L2 linguistic expansion (`MorphologicalExpander`):
     - Inflectional verbal/nominal suffix variations and diacritic/orthographic variants.
     - L1 Spanish $\rightarrow$ L2 Portuguese cross-linguistic transfer rules (`data/rules/l1_transfer_shifts.tsv`).
     - Curated cognate pairs (`data/rules/known_cognate_pairs.tsv`) and expanded OOV list (`data/rules/expanded_oov_words.txt`).

3. **Stage 2B — Dual-Encoder + Rank-Augmented Log-Linear Reranking (`src/rerankers/`)**
   - Scores each candidate in context with a **bidirectional MLM encoder** (`neuralmind/bert-base-portuguese-cased`) and an **autoregressive causal LM** (`Qwen/Qwen2.5-0.5B`) via `EnsembleReranker`.
   - Fuses contextual likelihoods with retriever rank and orthographic/cognate signals via `LogLinearReranker` (7 rank-augmented features) and `HeuristicScorer`.

---

## Benchmark Results (CORCEL)

All results below correspond to the evaluation on **15,125** 1-to-1 normalizations across **1,302** Celpe-Bras essays (**5,314** distinct error forms; **240,960** total word tokens with **15,123** error tokens in Stage 1).

### Stage 1: Error Detection (5-fold `GroupKFold`, optimized for $F_2$, $\theta^* = 0.15$)

| Classifier | Precision (%) | Recall (%) | $F_2$ (%) |
| --- | ---: | ---: | ---: |
| Hunspell `pt_BR` | 83.06 | 73.52 | 75.25 |
| Logistic Regression | 80.27 | 83.76 | 83.03 |
| MLP (`64x32`) | 82.36 | 87.74 | 86.61 |
| Random Forest (100 trees) | 81.90 | 89.79 | 88.08 |
| **LightGBM ($\theta^* = 0.15$)** | **84.09** | **88.84** | **87.85** |

*Global out-of-fold LightGBM performance: $87.73\%$ $F_2$ ($82.19\%$ Precision, $89.23\%$ Recall).*

### Stage 2A: Candidate Retrieval ($K = 20$)

- **Expanded Pool Coverage ($N = 14,362 / 15,125$)**: **94.96%**
- **Full Dataset**: **79.91%** Top-1 | **93.29%** Top-7
- **In-Pool ($\text{Oracle}=1$)**: **84.16%** Top-1 | **98.25%** Top-7 | **89.61%** MRR@7 | **75.97%** Macro Top-1

### Stage 2B: Contextual & Log-Linear Reranking ($K = 20$)

| Reranker Configuration | In-Pool Top-1 | In-Pool Top-7 | In-Pool MRR@7 | Macro Top-1 | Full Top-1 | Full Top-7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BERTimbau Pure Context | 74.43 | 96.11 | 82.61 | 69.77 | 70.68 | 91.27 |
| Qwen 2.5 0.5B Pure Context | 60.56 | 93.34 | 72.58 | 61.16 | 57.50 | 88.63 |
| Ensemble Pure Context (`0.5 / 0.5`) | 75.18 | 97.21 | 83.81 | 70.88 | 71.39 | 92.31 |
| Ensemble (+ Fixed Orth./Lex. Weights) | 88.78 | 99.18 | 93.07 | 84.07 | 84.30 | 94.18 |
| **UNICORN Rank-Augmented (7 signals)** | **92.05** | **99.78** | **95.23** | **86.20** | **87.40** | **94.75** |

### End-to-End Pipeline

- **Top-7 Coverage**: **84.55%** (`12,786 / 15,123` error tokens detected and covered in Top-7)
- **Token-Level Exact Agreement**: **97.40%** (`234,707 / 240,960` tokens), Cohen's $\kappa = 0.7879$

---

## Repository Structure

```text
corcel-unicorn/
├── benchmarks/
│   └── spot_check_classifiers.py   # 5-fold GroupKFold comparison of Stage 1 tabular classifiers
├── data/
│   └── rules/
│       ├── expanded_oov_words.txt  # Curated OOV target vocabulary (68 words)
│       ├── known_cognate_pairs.tsv # L1-L2 cognate pairs for adaptive heuristic scoring
│       └── l1_transfer_shifts.tsv  # L1 transfer orthographic/morphological substitution rules
├── src/
│   ├── config.py                   # Centralized paths, hyperparameters, and rule loaders
│   ├── dataset.py                  # Dataset loading helpers (CSV -> grouped samples)
│   ├── expansion.py                # MorphologicalExpander & cognate utilities
│   ├── metrics.py                  # Top-k, MRR@k, Macro Top-1 evaluation metrics
│   ├── normalizer.py               # End-to-end UnicornNormalizer API
│   ├── retriever.py                # CandidateRetriever (JamSpell + MorphologicalExpander)
│   ├── run_reranker.py             # CLI to score candidate pools with BERTimbau / Qwen / Ensemble
│   ├── sanitize_dict.py            # Sanitized JamSpell dictionary builder (Levels 1-3)
│   ├── train_log_linear_reranker.py# Cross-validated Stage 2B LogLinearReranker trainer
│   ├── detection/                  # Stage 1 error detection (CorcelTokenLoader, TabularFeatureExtractor, TabularErrorDetector)
│   └── rerankers/                  # HeuristicScorer, MLM/Causal/Ensemble/LogLinear rerankers & RerankerFactory
└── tests/                          # Offline unit tests (mocked encoders/retrievers)
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional extras:
- Candidate retrieval with JamSpell: `pip install -e ".[retrieval]"`
- Stage 1 PostgreSQL + Hunspell pipeline: `pip install -e ".[detection-db]"`

---

## Usage

### Python API (`UnicornNormalizer`)

```python
from src import UnicornNormalizer

normalizer = UnicornNormalizer.from_pretrained(
    model_name="ensemble-bert-qwen",
    device="cpu",
    enable_expansion=True,
    adaptive_heuristics=True,
)

suggestions = normalizer.suggest(
    original_token="portugués",
    pre_context="Eu gosto muito de estudar",
    post_context="na escola com amigos.",
    top_k=7,
)
print(suggestions)  # ["português", ...]
```

### CLI Workflows

```bash
# 1. Stage 1 classifier benchmark (requires PostgreSQL DATABASE_URL in .env)
cp .env.example .env
python -m src.detection.runner --mode all

# 2. Score candidate pools with BERTimbau, Qwen 2.5 0.5B, or Ensemble
python -m src.run_reranker \
    --model ensemble-bert-qwen \
    --expand-candidates \
    --adaptive-heuristics \
    --save-scores results/ensemble_scores.csv

# 3. Train/evaluate the 7-feature LogLinearReranker via 5-fold GroupKFold
python -m src.train_log_linear_reranker --scores-path results/ensemble_scores.csv
```

---

## Running Tests

The unit test suite runs completely offline without corpus CSVs, PostgreSQL, or binary model weights:

```bash
pytest -v
```

---

## License

This project is released under the [MIT License](LICENSE).
