# Fact-Centric Knowledge Extraction for Heterogeneous Streams in MAS

> **Submitted to Knowledge-Based Systems (Elsevier, ISSN 0950-7051)**  
> Scopus Q1 · CiteScore ~17 · Impact Factor ~8.8

**Authors:** M. Toshpulatov · J. Cho · W. Lee · O. Mamaraufov · D. Khujamberdiev

---

## What This Paper Does

Modern distributed multi-agent systems (MAS) must process heterogeneous streams — free-text service requests, machine logs, and video events — simultaneously. Existing approaches treat these as independent modalities with separate pipelines, losing the opportunity for unified knowledge management.

This paper proposes a **fact-centric framework** that:

1. Converts any stream record into a 7-tuple **fact** `f = ⟨k, s, r, h, t, d, w⟩`
2. Manages facts through formally defined **ILMUC operators** that maintain a live, auditable, evidence-linked repository
3. Provides **O(K log N)** top-K retrieval and a selective-routing mechanism that reduces inter-agent traffic by ~70%

```
Text / Log / Video records
         │
         ▼
  ┌──────────────────────────────┐
  │ Three-step extraction        │
  │  Pᵢ  Structural parsing     │
  │  Nᵢ  Semantic normalisation │  ← vocabulary V maps raw keys → canonical types
  │  Sᵢ  Fact synthesis         │
  └──────────────┬───────────────┘
                 │
                 ▼
  ┌──────────────────────────────┐
  │ Incremental Fact Repository  │
  │  Insert · Link · Merge       │  ← consolidates near-duplicate events
  │  Update · Close              │
  └──────────────┬───────────────┘
                 │
                 ▼
  ┌──────────────────────────────┐
  │  Top-K retrieval  O(K log N) │
  │  Selective routing           │  ← only ~30% of agents receive each query
  │  Federated aggregation       │
  └──────────────────────────────┘
```

---

## Key Results (3 independent seeds)

### Text Stream — NYC-311 service requests (N = 25,000, 5 classes)

| Method | P | R | F1 |
|---|---|---|---|
| Rule-based | 0.822 ± 0.000 | 0.606 ± 0.000 | 0.631 ± 0.000 |
| TF-IDF + LR | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BERT-base | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| RoBERTa-base | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| DeBERTa-v3-base | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| **Proposed (ILMUC)** | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** |

Repository consolidation: **11.27 ± 0.04×** — 20,000 raw records → ~1,775 auditable facts  
No pure classifier produces a deduplicated, evidence-linked repository.

---

### Service-Log Stream — BGL / HDFS anomaly detection (binary F1)

| Method | BGL (2k, real) | HDFS (synthetic) |
|---|---|---|
| DeepLog | 0.039 ± 0.002 | 0.720 ± 0.010 |
| LogRobust | 0.446 ± 0.349 | 0.993 ± 0.006 |
| LogBERT | 0.059 ± 0.006 | 0.004 ± 0.005 |
| **Proposed (ILMUC)** | 0.018 ± 0.025 | **0.981 ± 0.008** |

On HDFS, the proposed similarity-based detector is competitive with LogRobust **without requiring model training**.  
On BGL 2k, all methods collapse due to data sparsity (< 120 anomalous training windows).

---

### Video-Event Stream — UCSD Pedestrian 2 anomaly detection

| Method | AUC-ROC | F1 |
|---|---|---|
| AutoEncoder (Hasan et al. CVPR 2016) | 0.639 ± 0.008 | 0.912 ± 0.001 |
| MNAD (Park et al. CVPR 2020) | 0.638 ± 0.005 | 0.913 ± 0.000 |
| PatchCore (Roth et al. CVPR 2022) | **0.681 ± 0.008** | **0.915 ± 0.003** |
| Proposed (ILMUC-MAS motion buckets) | 0.498 ± 0.000 | 0.901 ± 0.000 |

The ILMUC-MAS approach is designed for knowledge consolidation in MAS, not as a standalone frame-level anomaly detector; the comparison situates it against learned vision baselines.

---

### Ablation Study — Component Contribution (NYC-311, N = 20,000)

| Configuration | Consolidation ratio | Evid. links/fact | Query agents (%) |
|---|---|---|---|
| Full system | 11.27 ± 0.04× | 11.27 | 30 |
| w/o ILMUC Merge | 1.00× | 1.00 | 30 |
| w/o Evidence linking | 11.27× | 0.00 | 30 |
| w/o Selective routing | 11.27× | 11.27 | 100 |
| w/o Semantic norm. (Nᵢ) | 8.31 ± 0.00× | 8.31 | 30 |

Semantic normalisation (Nᵢ) alone accounts for a **26% consolidation gain** over exact-string-only merging.

---

## Fact Model

Each fact is a 7-tuple:

```
f = ⟨k, s, r, h, t, d, w⟩
```

| Field | Type | Meaning |
|---|---|---|
| `k` | String | Canonical key (after Nᵢ normalisation) |
| `s` | CategorySet | Semantic event type |
| `r` | Entity | Referent (person, device, location) |
| `h` | String | Source-domain hash |
| `t` | [t₀, t₁] | Time interval |
| `d` | EvidenceSet | Pointers to originating stream records |
| `w` | [0, 1] | Reliability weight |

### ILMUC Operators

| Operator | Effect |
|---|---|
| **Insert** | Create a new fact from an incoming record |
| **Link** | Attach an additional evidence record to an existing fact |
| **Merge** | Consolidate two facts with the same referent; transfer evidence |
| **Update** | Revise a fact's attributes (e.g., extend time interval) |
| **Close** | Mark a fact as inactive when the underlying event concludes |

All operators are proved to preserve three repository invariants: *uniqueness*, *evidence integrity*, and *temporal consistency*.

---

## Repository Structure

```
.
├── README.md
└── src/
    ├── run_log_exp.py      # Log anomaly detection (BGL + HDFS, 3 seeds, mean±std)
    ├── run_text_exp.py     # Text classification (NYC-311, 3 seeds, mean±std)
    └── run_video_exp.py    # Video anomaly detection (UCSD Ped2, AE/MNAD/PatchCore/Proposed)
```

---

## Running the Experiments

### Requirements

```bash
pip install scikit-learn numpy torch torchvision transformers datasets \
            accelerate opencv-python-headless
```

GPU recommended (experiments were run on NVIDIA Titan Xp, CUDA 12.1).

### Log anomaly detection

```bash
# Downloads BGL_2k.log and HDFS_2k.log automatically from loghub
python src/run_log_exp.py \
    --data_dir ~/kbs_factmas/data/log \
    --results_dir results/log \
    --seeds 3
```

Output: `results/log/log_results.json` with per-method mean ± std across 3 seeds.

### Text classification

```bash
python src/run_text_exp.py \
    --data_dir ~/kbs_factmas/data/nyc311 \
    --results_dir results/text \
    --seeds 3 --skip_transformers   # omit --skip_transformers to run BERT/RoBERTa/DeBERTa
```

Output: `results/text/text_results.json` with per-method F1 and consolidation ratio.

### Video anomaly detection

```bash
# Requires UCSD Ped2 dataset: http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm
# Expected layout: UCSDped2/Train/Train001/*.tif  and  UCSDped2/Test/Test001_gt/*.bmp
python src/run_video_exp.py \
    --data_dir /path/to/UCSDped2 \
    --results_dir results/video \
    --seeds 3 --epochs 20 --img_size 96 --gpu 0
```

Output: `results/video/video_results.json` with AUC-ROC and F1 per method.

---

## Datasets

| Benchmark | Source | Notes |
|---|---|---|
| NYC-311 | Synthetic structured sample (8 templates × 5 classes × modifiers) | Reproducible without API |
| BGL 2k | [loghub](https://github.com/logpai/loghub) | 2,000-line sample of BlueGene/L logs |
| HDFS 2k | [loghub](https://github.com/logpai/loghub) | HDFS-like controlled synthetic stream |
| UCSD Ped2 | [SVCL UCSD Anomaly Dataset](http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm) | 16 clips, 2,010 test frames |

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{Toshpulatov2026FactCentric,
  author    = {Toshpulatov, Mukhiddin and Cho, Jinsoo and Lee, Wookey and
               Mamaraufov, Odil and Khujamberdiev, Dilmurod},
  title     = {Fact-Centric Knowledge Extraction and Incremental Repository
               Management for Heterogeneous Digital Data Streams in
               Multi-Agent Systems},
  journal   = {Knowledge-Based Systems},
  publisher = {Elsevier},
  year      = {2026},
  note      = {Under review}
}
```

---

## Funding

This work was supported by the IITP grant funded by the Korea government (XVoice, RS-2022-II220641), the National Research Foundation of Korea (NRF) (RS-2025-24534935), Inha University, and Delta\_AI.

---

## License

Source code: [MIT License](LICENSE)  
LaTeX manuscript: for academic reproduction only; contact corresponding author for permission.
