"""
run_text_exp.py
Text-stream experiment: classify NYC-311 service requests.

Baselines compared:
  1. Rule-based
  2. TF-IDF + Logistic Regression
  3. BERT-base-uncased (fine-tuned)
  4. roberta-base (fine-tuned)
  5. DeBERTa-v3-base (fine-tuned)
  6. Proposed Hybrid (TF-IDF + LR + semantic normalisation + ILMUC)

Metrics: macro-averaged Precision, Recall, F1
Statistical significance: --seeds N seeds; report mean ± std.
"""
import os, csv, json, argparse, random, time
from pathlib import Path
from collections import defaultdict

os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ── CLI ────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--data_dir",        default=str(Path.home() / "kbs_factmas/data/nyc311"))
parser.add_argument("--results_dir",     default=str(Path.home() / "kbs_factmas/results/text"))
parser.add_argument("--checkpoints_dir", default=str(Path.home() / "kbs_factmas/checkpoints"))
parser.add_argument("--max_epochs",      type=int, default=5)
parser.add_argument("--batch_size",      type=int, default=32)
parser.add_argument("--lr",              type=float, default=2e-5)
parser.add_argument("--max_length",      type=int, default=128)
parser.add_argument("--seeds",           type=int, default=3,
                    help="Number of random seeds for statistical significance")
parser.add_argument("--skip_transformers", action="store_true",
                    help="Skip transformer baselines (faster debugging)")
parser.add_argument("--gpu",             default="0")
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
Path(args.results_dir).mkdir(parents=True, exist_ok=True)
Path(args.checkpoints_dir).mkdir(parents=True, exist_ok=True)
RESULTS_FILE = Path(args.results_dir) / "text_results.json"

MODELS = {
    "bert-base":       "bert-base-uncased",
    "roberta-base":    "roberta-base",
    "deberta-v3-base": "microsoft/deberta-v3-base",
}

# ── Data loading ────────────────────────────────────────────────────────────
def load_split(path):
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["text"])
            labels.append(row["label"])
    return texts, labels

print("Loading NYC-311 splits ...")
train_texts_all, train_labels_all = load_split(Path(args.data_dir) / "train.csv")
test_texts,      test_labels      = load_split(Path(args.data_dir) / "test.csv")
all_classes = sorted(set(train_labels_all))
print(f"  Train: {len(train_texts_all)}, Test: {len(test_texts)}, Classes: {all_classes}")
print(f"  Seeds: {args.seeds}")

le = LabelEncoder().fit(all_classes)
y_test    = le.transform(test_labels)
n_classes = len(all_classes)

# ── Rule-based classifier (deterministic — single run) ─────────────────────
RULES = {
    "noise":      ["noise", "loud", "music", "party", "sound"],
    "parking":    ["parking", "blocked", "driveway", "vehicle"],
    "street":     ["street", "pothole", "light", "sign", "tree"],
    "water":      ["water", "leak", "pipe", "plumbing", "pressure"],
    "sanitation": ["sanitation", "garbage", "trash", "dirty", "dumping"],
}

def rule_predict(text):
    text = text.lower()
    scores = {c: sum(k in text for k in kws) for c, kws in RULES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "sanitation"

rb_preds = [rule_predict(t) for t in test_texts]
p_rb, r_rb, f1_rb, _ = precision_recall_fscore_support(
    test_labels, rb_preds, average="macro", zero_division=0)
print(f"\n[Rule-based] P={p_rb:.4f} R={r_rb:.4f} F1={f1_rb:.4f}")

# ── Semantic normalisation (ILMUC simulation) ──────────────────────────────
def semantic_normalize(texts, labels):
    """
    ILMUC normalisation: merge near-duplicate entries.
    Vectorised sparse cosine similarity to avoid O(N^2).
    """
    vect = TfidfVectorizer(max_features=10000)
    X = vect.fit_transform(texts)
    from sklearn.preprocessing import normalize
    X_norm = normalize(X, norm="l2")

    CHUNK = 500
    n = X_norm.shape[0]
    merged_texts, merged_labels, weights = [], [], []
    used = set()
    for i in range(n):
        if i in used:
            continue
        row_i = X_norm[i]
        sims_chunk = (X_norm[i:i+CHUNK] @ row_i.T).toarray().ravel()
        cluster = {i}
        for offset, sim_val in enumerate(sims_chunk):
            j = i + offset
            if j != i and j not in used and sim_val > 0.85:
                cluster.add(j)
        merged_texts.append(texts[i])
        merged_labels.append(labels[i])
        weights.append(len(cluster))
        used.update(cluster)
    return merged_texts, merged_labels, weights

# ── Transformer fine-tuning helper ─────────────────────────────────────────
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.enc = tokenizer(texts, truncation=True, padding=True,
                             max_length=max_len, return_tensors="pt")
        self.labels = torch.tensor(labels, dtype=torch.long)
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return {k: v[i] for k, v in self.enc.items()} | {"labels": self.labels[i]}

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    pred_labels = le.inverse_transform(preds)
    true_labels = le.inverse_transform(labels)
    p, r, f1, _ = precision_recall_fscore_support(
        true_labels, pred_labels, average="macro", zero_division=0)
    return {"precision": p, "recall": r, "f1": f1}

# ── Per-seed runner ─────────────────────────────────────────────────────────
def run_one_seed(seed_idx: int):
    seed = SEED + seed_idx * 17
    print(f"\n{'='*60}")
    print(f"Seed {seed_idx+1}/{args.seeds}  (seed={seed})")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    # Reshuffle training set — test set is fixed for comparability
    idx = list(range(len(train_texts_all)))
    random.shuffle(idx)
    train_texts  = [train_texts_all[i]  for i in idx]
    train_labels = [train_labels_all[i] for i in idx]
    y_train      = le.transform(train_labels)

    seed_res = {}

    # 1. Rule-based (deterministic — same result every seed)
    p, r, f1 = p_rb, r_rb, f1_rb
    seed_res["rule-based"] = {"precision": round(p, 6), "recall": round(r, 6), "f1": round(f1, 6)}

    # 2. TF-IDF + LR
    print(f"\n  [TF-IDF+LR] ...")
    tfidf = TfidfVectorizer(max_features=30000, ngram_range=(1, 2))
    X_tr  = tfidf.fit_transform(train_texts)
    X_te  = tfidf.transform(test_texts)
    lr    = LogisticRegression(max_iter=500, C=1.0, random_state=seed, n_jobs=-1)
    lr.fit(X_tr, y_train)
    lr_preds = le.inverse_transform(lr.predict(X_te))
    p, r, f1, _ = precision_recall_fscore_support(test_labels, lr_preds, average="macro", zero_division=0)
    seed_res["tfidf-lr"] = {"precision": round(p, 6), "recall": round(r, 6), "f1": round(f1, 6)}
    print(f"    P={p:.4f} R={r:.4f} F1={f1:.4f}")

    # 3. Proposed Hybrid
    print(f"\n  [Proposed Hybrid] ...")
    norm_texts, norm_lbls, sw = semantic_normalize(train_texts, train_labels)
    consolidation = round(len(train_texts) / max(len(norm_texts), 1), 3)
    print(f"    After ILMUC norm: {len(train_texts)} → {len(norm_texts)} "
          f"(ratio={consolidation}×)")
    tfidf_h = TfidfVectorizer(max_features=30000, ngram_range=(1, 2))
    X_tr_h  = tfidf_h.fit_transform(norm_texts)
    X_te_h  = tfidf_h.transform(test_texts)
    norm_y  = le.transform(norm_lbls)
    lr_h    = LogisticRegression(max_iter=500, C=1.0, random_state=seed, n_jobs=-1)
    lr_h.fit(X_tr_h, norm_y, sample_weight=sw)
    hyb_preds = le.inverse_transform(lr_h.predict(X_te_h))
    p, r, f1, _ = precision_recall_fscore_support(test_labels, hyb_preds, average="macro", zero_division=0)
    seed_res["proposed-hybrid"] = {"precision": round(p, 6), "recall": round(r, 6),
                                   "f1": round(f1, 6),
                                   "consolidation_ratio": consolidation,
                                   "n_facts": len(norm_texts),
                                   "n_raw":   len(train_texts)}
    print(f"    P={p:.4f} R={r:.4f} F1={f1:.4f}")

    if args.skip_transformers:
        return seed_res

    # 4–6. Transformer fine-tuning
    for model_name, model_id in MODELS.items():
        print(f"\n  [{model_name}] ...")
        ckpt_dir = Path(args.checkpoints_dir) / f"{model_name}_seed{seed}"
        try:
            tok   = AutoTokenizer.from_pretrained(model_id, use_fast=True)
            tr_ds = TextDataset(train_texts, y_train, tok, args.max_length)
            te_ds = TextDataset(test_texts,  y_test,  tok, args.max_length)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_id, num_labels=n_classes,
                use_safetensors=True if "deberta" in model_id else None)
            import inspect as _inspect
            _ta_params = _inspect.signature(TrainingArguments.__init__).parameters
            _eval_kw = "eval_strategy" if "eval_strategy" in _ta_params else "evaluation_strategy"
            t_args = TrainingArguments(
                output_dir=str(ckpt_dir),
                num_train_epochs=args.max_epochs,
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=64,
                learning_rate=args.lr,
                weight_decay=0.01,
                **{_eval_kw: "epoch"},
                save_strategy="epoch",
                load_best_model_at_end=True,
                metric_for_best_model="f1",
                logging_steps=50,
                seed=seed,
                fp16=True,
                report_to="none",
            )
            trainer = Trainer(
                model=model, args=t_args,
                train_dataset=tr_ds, eval_dataset=te_ds,
                compute_metrics=compute_metrics,
                data_collator=DataCollatorWithPadding(tok),
            )
            trainer.train()
            eval_res = trainer.evaluate()
            p  = eval_res["eval_precision"]
            r  = eval_res["eval_recall"]
            f1 = eval_res["eval_f1"]
            seed_res[model_name] = {"precision": round(p, 6), "recall": round(r, 6), "f1": round(f1, 6)}
            print(f"    P={p:.4f} R={r:.4f} F1={f1:.4f}")
        except Exception as e:
            print(f"    ERROR: {e}")
            seed_res[model_name] = {"precision": None, "recall": None, "f1": None, "error": str(e)}

    return seed_res

# ── Multi-seed loop ─────────────────────────────────────────────────────────
all_seed_results = []
for si in range(args.seeds):
    sr = run_one_seed(si)
    all_seed_results.append(sr)

# ── Aggregate ───────────────────────────────────────────────────────────────
METHOD_ORDER = ["rule-based", "tfidf-lr", "bert-base", "roberta-base",
                "deberta-v3-base", "proposed-hybrid"]

agg = {}
for method in METHOD_ORDER:
    runs  = [sr[method] for sr in all_seed_results if method in sr]
    valid = [r for r in runs if r.get("f1") is not None]
    if not valid:
        agg[method] = {"mean_f1": None, "std_f1": None, "per_seed": runs}
        continue
    f1s = [r["f1"] for r in valid]
    ps  = [r["precision"] for r in valid]
    rs  = [r["recall"]    for r in valid]
    agg[method] = {
        "mean_f1": round(float(np.mean(f1s)), 4),
        "std_f1":  round(float(np.std(f1s)),  4),
        "mean_p":  round(float(np.mean(ps)),   4),
        "std_p":   round(float(np.std(ps)),    4),
        "mean_r":  round(float(np.mean(rs)),   4),
        "std_r":   round(float(np.std(rs)),    4),
        "per_seed": runs,
    }

# Also compute consolidation ratio statistics for proposed
proposed_runs = [sr.get("proposed-hybrid", {}) for sr in all_seed_results]
cons_ratios = [r.get("consolidation_ratio") for r in proposed_runs if r.get("consolidation_ratio")]
if cons_ratios:
    agg["proposed-hybrid"]["mean_consolidation"] = round(float(np.mean(cons_ratios)), 3)
    agg["proposed-hybrid"]["std_consolidation"]  = round(float(np.std(cons_ratios)),  3)

# ── Print summary ────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("=== NYC-311 Text Experiment — Final Results (mean ± std) ===")
print(f"{'Method':<22} {'P mean±std':>18} {'R mean±std':>18} {'F1 mean±std':>18}")
print("-" * 78)
METHOD_LABEL = {
    "rule-based":      "Rule-based",
    "tfidf-lr":        "TF-IDF + LR",
    "bert-base":       "BERT-base",
    "roberta-base":    "RoBERTa-base",
    "deberta-v3-base": "DeBERTa-v3-base",
    "proposed-hybrid": "Proposed Hybrid",
}
for m in METHOD_ORDER:
    v     = agg.get(m, {})
    label = METHOD_LABEL.get(m, m)
    if v.get("mean_f1") is not None:
        print(f"{label:<22}  "
              f"{v['mean_p']:.3f}±{v['std_p']:.3f}   "
              f"{v['mean_r']:.3f}±{v['std_r']:.3f}   "
              f"{v['mean_f1']:.3f}±{v['std_f1']:.3f}")
    else:
        print(f"{label:<22}  -- not run --")

# Ablation stats
ph = agg.get("proposed-hybrid", {})
if ph.get("mean_consolidation"):
    print(f"\nConsolidation ratio: {ph['mean_consolidation']:.3f} ± {ph['std_consolidation']:.3f}×")

result_data = {"NYC311": {"agg": agg, "per_seed": all_seed_results}}
with open(RESULTS_FILE, "w") as f:
    json.dump(result_data, f, indent=2)
print(f"\nResults saved to {RESULTS_FILE}")
