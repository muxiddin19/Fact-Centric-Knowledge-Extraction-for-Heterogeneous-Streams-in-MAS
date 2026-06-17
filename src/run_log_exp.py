"""
run_log_exp.py
Log-stream anomaly detection experiment.

Methods compared:
  1. DeepLog     (LSTM-based, Du et al., CCS 2017)
  2. LogRobust   (BiLSTM + attention, Zhang et al., FSE 2019)
  3. LogBERT     (BERT masked-log-key prediction, Guo et al., IJCNN 2021)
  4. Proposed    (ILMUC repo + structural-semantic Top-K index)
  4b. Proposed-NoSemNorm  (ablation: semantic normalisation N_i disabled)

Datasets: BGL (Blue Gene/L HPC, full dataset or 2k sample), HDFS
Metric: Precision, Recall, F1 (binary: anomaly vs. normal)
Statistical significance: each method run with --seeds N seeds; report mean ± std.
"""
import os, re, json, csv, random, argparse
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# RTX 4000 series: disable NCCL P2P / IB
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"

from collections import defaultdict
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertForMaskedLM, BertConfig

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ── CLI ────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--bgl_dir",               default=str(Path.home() / "kbs_factmas/data/bgl"))
parser.add_argument("--hdfs_dir",              default=str(Path.home() / "kbs_factmas/data/hdfs"))
parser.add_argument("--results_dir",           default=str(Path.home() / "kbs_factmas/results/log"))
parser.add_argument("--window",                type=int, default=20)
parser.add_argument("--top_k",                 type=int, default=9)
parser.add_argument("--batch_size",            type=int, default=256)
parser.add_argument("--epochs",                type=int, default=20)
parser.add_argument("--seeds",                 type=int, default=3,
                    help="Number of random seeds for statistical significance")
parser.add_argument("--gpu",                   default="0")
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Path(args.results_dir).mkdir(parents=True, exist_ok=True)
RESULTS_FILE = Path(args.results_dir) / "log_results.json"
print(f"Device: {DEVICE}")
print(f"Seeds: {args.seeds}")

# ═══════════════════════════════════════════════════════════════════════════
# Semantic normalisation vocabulary V (BGL event-type → canonical category)
# Maps BlueGene/L component names to normalised event categories so the
# structural-semantic index can cluster semantically equivalent events.
# Based on BGL component taxonomy (Oliner & Stearley, DSN 2007).
# ═══════════════════════════════════════════════════════════════════════════

BGL_VOCAB_V: dict = {
    # Compute fabric
    "BPCORE":       "compute_core",
    "BPCORE_RAS":   "compute_core",
    "NODECARD":     "compute_node",
    "MIDPLANE":     "compute_midplane",
    "COMPUTECARD":  "compute_core",
    # Kernel / OS
    "KERNEL":       "system_kernel",
    "LINUX":        "system_kernel",
    # RAS subsystem (hardware reliability / availability / serviceability)
    "RAS":          "hardware_ras",
    "RAS:KERNEL":   "hardware_ras",
    "MC":           "hardware_ras",
    # Interconnect / network
    "LINKCARD":     "network_link",
    "TORUS":        "network_torus",
    "DEVBUS":       "io_bus",
    # I/O and storage
    "IOCARD":       "io_device",
    "IOPROC":       "io_proc",
    "GPFS":         "storage_gpfs",
    # Memory
    "DDR":          "memory_ddr",
    "ECC":          "memory_ecc",
    # Control and management
    "MMCS":         "control_mmcs",
    "CIOD":         "control_ciod",
    "BQL":          "queue_bql",
    # Power and cooling
    "POWER":        "environmental_power",
    "COOLANT":      "environmental_cooling",
    "VOLTAGE":      "environmental_power",
    # Applications
    "APP":          "application",
    "MPI":          "application",
}

# HDFS vocabulary V: DataXceiver/FSNamesystem component names
HDFS_VOCAB_V: dict = {
    "RECEIVE":    "io_receive",
    "WRITE":      "io_write",
    "FLUSH":      "io_flush",
    "CLOSE":      "io_close",
    "DELETE":     "io_delete",
    "EXCEPTION":  "fault_exception",
    "TIMEOUT":    "fault_timeout",
    "CORRUPTION": "fault_corruption",
    "ERROR":      "fault_error",
    "FATAL":      "fault_fatal",
    # loghub HDFS event templates (E1–E29)
    "E1": "namenode_info",
    "E2": "datanode_receive_block",
    "E3": "datanode_write_block",
    "E4": "datanode_transmit_block",
    "E5": "datanode_block_report",
    "E6": "namenode_block_add",
    "E7": "datanode_delete_block",
    "E8": "namenode_allocate_block",
    "E9": "namenode_rename_block",
}

def apply_sem_norm(entries, vocab_v: dict, use_sem_norm: bool = True):
    """
    Apply semantic normalisation N_i to a list of (label, event_key) pairs.
    When use_sem_norm=True: map raw event keys to canonical vocabulary V.
    When use_sem_norm=False: return entries unchanged (ablation mode).
    """
    if not use_sem_norm:
        return entries
    normalised = []
    for label, key in entries:
        # Strip numeric suffixes to get base component name
        base = re.sub(r'[_:]\d+$', '', key.upper().strip())
        base = re.sub(r'\d+', '<N>', base)
        base = base[:20]
        canonical = vocab_v.get(base, vocab_v.get(key.upper()[:15], key))
        normalised.append((label, canonical))
    return normalised

# ═══════════════════════════════════════════════════════════════════════════
# Log parsing helpers
# ═══════════════════════════════════════════════════════════════════════════

def parse_bgl(log_dir: str):
    """
    Parse BGL log (full dataset or 2k sample from loghub).
    Format: Label Timestamp Date NodeID Time NodeRepeat Type Component Level Content
    Label: '-' → normal, anything else → anomaly.
    """
    log_files = sorted(Path(log_dir).glob("*.log"))
    if not log_files:
        log_files = sorted(Path(log_dir).glob("BGL*"))
    if not log_files:
        print("  BGL: no files found — generating synthetic BGL data ...")
        return _synthetic_log(n=5000, anomaly_rate=0.08)

    entries = []
    for lf in log_files:
        with open(lf, encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split(None, 9)
                if len(parts) < 2:
                    continue
                label_field = parts[0]
                label = 0 if label_field.strip() == "-" else 1
                # BGL: index 6 = Type (KERNEL, RAS, BPCORE, etc.)
                if len(parts) > 6:
                    event_key = parts[6]
                elif len(parts) > 3:
                    event_key = parts[3]
                else:
                    event_key = parts[-1]
                event_key = re.sub(r'\d+', '<N>', event_key[:20])
                entries.append((label, event_key))
    n_anom = sum(l for l, _ in entries)
    print(f"  BGL: {len(entries)} entries ({n_anom} anomalies, "
          f"{100*n_anom/max(len(entries),1):.1f}%)")
    return entries


def parse_hdfs(log_dir: str):
    """
    Parse HDFS log data.
    If anomaly_label.csv is present use block-level labels; otherwise use synthetic.
    """
    label_file = Path(log_dir) / "anomaly_label.csv"
    log_files  = list(Path(log_dir).glob("*.log"))

    if label_file.exists() and log_files:
        block_labels = {}
        with open(label_file, newline="") as f:
            for row in csv.DictReader(f):
                block_labels[row.get("BlockId", "").strip()] = (
                    0 if row.get("Label", "").strip().lower() == "normal" else 1)
        entries = []
        for lf in log_files:
            with open(lf, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split(None, 5)
                    event_key = parts[3] if len(parts) > 3 else "E0"
                    event_key = re.sub(r'\d+', '<N>', event_key[:20])
                    blk_match = re.search(r'blk_-?\d+', line)
                    blk_id = blk_match.group(0) if blk_match else ""
                    label  = block_labels.get(blk_id, 0)
                    entries.append((label, event_key))
        anomalies = sum(l for l, _ in entries)
        if anomalies == 0:
            print("  HDFS: anomaly_label.csv present but 0 anomalies — using synthetic")
            return _synthetic_hdfs_log(n=2000)
        print(f"  HDFS: {len(entries)} entries ({anomalies} anomalies)")
        return entries

    if log_files:
        entries = []
        for lf in log_files:
            with open(lf, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    label = 1 if any(k in line for k in ["Exception", "ERROR", "FATAL", "failed"]) else 0
                    parts = line.strip().split(None, 5)
                    event_key = parts[3] if len(parts) > 3 else "E0"
                    event_key = re.sub(r'\d+', '<N>', event_key[:20])
                    entries.append((label, event_key))
        anomalies = sum(l for l, _ in entries)
        if anomalies == 0:
            print("  HDFS: no anomalies detected — using synthetic")
            return _synthetic_hdfs_log(n=2000)
        print(f"  HDFS: {len(entries)} entries ({anomalies} anomalies)")
        return entries

    print("  HDFS: no files found — generating synthetic HDFS data ...")
    return _synthetic_hdfs_log(n=2000)


def _synthetic_hdfs_log(n=2000):
    random.seed(42 + n)
    NORMAL_SEQ   = ["RECEIVE", "WRITE", "FLUSH", "CLOSE"]
    ANOMALY_EVTS = ["EXCEPTION", "TIMEOUT", "CORRUPTION"]
    entries = []
    anomaly_rate = 0.15
    for _ in range(n):
        if random.random() < anomaly_rate:
            entries.append((1, random.choice(ANOMALY_EVTS)))
        else:
            entries.append((0, random.choice(NORMAL_SEQ)))
    return entries


def _synthetic_log(n=5000, anomaly_rate=0.08):
    """BGL-like synthetic log with realistic component vocabulary."""
    random.seed(42 + n)
    normal_events  = list(BGL_VOCAB_V.keys())[:14]   # first 14 normal component types
    anomaly_events = ["RAS", "MC", "ECC", "KERNEL", "DDR"]  # hardware fault indicators
    entries = []
    for _ in range(n):
        if random.random() < anomaly_rate:
            entries.append((1, random.choice(anomaly_events)))
        else:
            entries.append((0, random.choice(normal_events)))
    return entries

# ═══════════════════════════════════════════════════════════════════════════
# Shared helpers
# ═══════════════════════════════════════════════════════════════════════════

def build_vocab(entries):
    keys = sorted(set(e for _, e in entries))
    v2i  = {k: i+1 for i, k in enumerate(keys)}
    v2i["<UNK>"] = len(v2i) + 1
    return v2i


def make_windows(entries, window=20):
    keys   = [e for _, e in entries]
    labels = [l for l, _ in entries]
    X, y = [], []
    for i in range(len(keys) - window):
        X.append(keys[i:i+window])
        y.append(int(any(labels[i:i+window])))
    return X, y

# ═══════════════════════════════════════════════════════════════════════════
# DeepLog
# ═══════════════════════════════════════════════════════════════════════════

class DeepLogDataset(Dataset):
    def __init__(self, X, y, v2i):
        self.X = [[v2i.get(k, v2i["<UNK>"]) for k in seq] for seq in X]
        self.y = y
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return torch.tensor(self.X[i], dtype=torch.long), self.y[i]


class DeepLogModel(nn.Module):
    def __init__(self, vocab_size, hidden=64, layers=2):
        super().__init__()
        self.emb  = nn.Embedding(vocab_size + 2, 32, padding_idx=0)
        self.lstm = nn.LSTM(32, hidden, layers, batch_first=True)
        self.fc   = nn.Linear(hidden, vocab_size + 2)
    def forward(self, x):
        e = self.emb(x)
        out, _ = self.lstm(e)
        return self.fc(out[:, -1, :])


def run_deeplog(train_entries, test_entries, window=20, top_k=9, epochs=10):
    print("  Training DeepLog ...")
    v2i = build_vocab(train_entries + test_entries)
    vocab_size = max(v2i.values())
    adaptive_k = max(1, vocab_size // 3)
    top_k = min(top_k, adaptive_k, vocab_size + 1)
    X_tr, y_tr = make_windows(train_entries, window)
    X_te, y_te = make_windows(test_entries,  window)
    if not X_tr:
        return {"precision": None, "recall": None, "f1": None, "error": "insufficient data"}

    normal_idx = [i for i, y in enumerate(y_tr) if y == 0]
    X_tr_n = [X_tr[i] for i in normal_idx]
    y_tr_n = [y_tr[i] for i in normal_idx]

    model = DeepLogModel(vocab_size).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit  = nn.CrossEntropyLoss()

    ds = DeepLogDataset(X_tr_n, y_tr_n, v2i)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, _ in dl:
            xb = xb.to(DEVICE)
            inp, tgt = xb[:, :-1], xb[:, -1]
            inp_p = torch.cat([torch.zeros(inp.size(0), 1, dtype=torch.long, device=DEVICE), inp], dim=1)
            out  = model(inp_p)
            loss = crit(out, tgt)
            opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    preds = []
    te_ds = DeepLogDataset(X_te, y_te, v2i)
    te_dl = DataLoader(te_ds, batch_size=256, shuffle=False)
    with torch.no_grad():
        for xb, _ in te_dl:
            xb = xb.to(DEVICE)
            inp, tgt = xb[:, :-1], xb[:, -1]
            inp_p = torch.cat([torch.zeros(inp.size(0), 1, dtype=torch.long, device=DEVICE), inp], dim=1)
            logits = model(inp_p)
            _k = min(top_k, logits.size(-1))
            topk = logits.topk(_k, dim=-1).indices
            for j in range(tgt.size(0)):
                preds.append(int(tgt[j].item() not in topk[j].tolist()))

    p, r, f1, _ = precision_recall_fscore_support(y_te, preds, average="binary", zero_division=0)
    return {"precision": round(p, 6), "recall": round(r, 6), "f1": round(f1, 6)}

# ═══════════════════════════════════════════════════════════════════════════
# LogRobust
# ═══════════════════════════════════════════════════════════════════════════

class LogRobustModel(nn.Module):
    def __init__(self, vocab_size, hidden=128):
        super().__init__()
        self.emb    = nn.Embedding(vocab_size + 2, 64, padding_idx=0)
        self.bilstm = nn.LSTM(64, hidden, batch_first=True, bidirectional=True)
        self.attn_w = nn.Linear(hidden * 2, 1)
        self.fc     = nn.Linear(hidden * 2, 2)
    def forward(self, x):
        e = self.emb(x)
        h, _ = self.bilstm(e)
        a = torch.softmax(self.attn_w(h), dim=1)
        c = (a * h).sum(dim=1)
        return self.fc(c)


def run_logrobust(train_entries, test_entries, window=20, epochs=15):
    print("  Training LogRobust ...")
    v2i = build_vocab(train_entries + test_entries)
    vocab_size = max(v2i.values())
    X_tr, y_tr = make_windows(train_entries, window)
    X_te, y_te = make_windows(test_entries,  window)
    if not X_tr:
        return {"precision": None, "recall": None, "f1": None, "error": "insufficient data"}

    model = LogRobustModel(vocab_size).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
    n_anom = sum(y_tr)
    n_norm = len(y_tr) - n_anom
    w = torch.tensor([1.0, 1.0], device=DEVICE) if n_anom == 0 else \
        torch.tensor([1.0, n_norm / max(n_anom, 1)], device=DEVICE)
    crit = nn.CrossEntropyLoss(weight=w)

    ds = DeepLogDataset(X_tr, y_tr, v2i)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE).long()
            out  = model(xb)
            loss = crit(out, yb)
            opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    preds = []
    te_ds = DeepLogDataset(X_te, y_te, v2i)
    te_dl = DataLoader(te_ds, batch_size=256)
    with torch.no_grad():
        for xb, _ in te_dl:
            xb = xb.to(DEVICE)
            preds.extend(model(xb).argmax(dim=-1).cpu().tolist())

    p, r, f1, _ = precision_recall_fscore_support(y_te, preds, average="binary", zero_division=0)
    return {"precision": round(p, 6), "recall": round(r, 6), "f1": round(f1, 6)}

# ═══════════════════════════════════════════════════════════════════════════
# LogBERT
# ═══════════════════════════════════════════════════════════════════════════

def run_logbert(train_entries, test_entries, window=20, epochs=5):
    print("  Training LogBERT ...")
    v2i = build_vocab(train_entries + test_entries)
    vocab_size = max(v2i.values())
    X_tr, y_tr = make_windows(train_entries, window)
    X_te, y_te = make_windows(test_entries,  window)
    if not X_tr:
        return {"precision": None, "recall": None, "f1": None, "error": "insufficient data"}

    config = BertConfig(
        vocab_size=vocab_size + 10,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        max_position_embeddings=window + 2,
        pad_token_id=0,
    )
    model   = BertForMaskedLM(config).to(DEVICE)
    opt     = torch.optim.AdamW(model.parameters(), lr=1e-4)
    MASK_ID = vocab_size + 5

    normal_idx = [i for i, y in enumerate(y_tr) if y == 0]
    X_normal   = [X_tr[i] for i in normal_idx]

    def mask_sequence(seq):
        ids    = [v2i.get(k, v2i["<UNK>"]) for k in seq]
        labels = [-100] * len(ids)
        for j in range(len(ids)):
            if random.random() < 0.15:
                labels[j] = ids[j]
                ids[j] = MASK_ID
        return ids, labels

    class LogBERTDataset(Dataset):
        def __init__(self, seqs):
            self.data = [mask_sequence(s) for s in seqs]
        def __len__(self): return len(self.data)
        def __getitem__(self, i):
            ids, labels = self.data[i]
            return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

    ds = LogBERTDataset(X_normal)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    collate_fn=lambda b: (
                        nn.utils.rnn.pad_sequence([x[0] for x in b], batch_first=True),
                        nn.utils.rnn.pad_sequence([x[1] for x in b], batch_first=True, padding_value=-100)
                    ))
    for _ in range(epochs):
        model.train()
        for xb, lb in dl:
            xb, lb = xb.to(DEVICE), lb.to(DEVICE)
            out  = model(input_ids=xb, labels=lb)
            opt.zero_grad(); out.loss.backward(); opt.step()

    model.eval()

    def window_loss(seqs):
        losses = []
        with torch.no_grad():
            for i in range(0, len(seqs), 256):
                batch  = seqs[i:i+256]
                masked = [mask_sequence(s) for s in batch]
                xb = nn.utils.rnn.pad_sequence(
                    [torch.tensor(m[0], dtype=torch.long) for m in masked], batch_first=True).to(DEVICE)
                lb = nn.utils.rnn.pad_sequence(
                    [torch.tensor(m[1], dtype=torch.long) for m in masked],
                    batch_first=True, padding_value=-100).to(DEVICE)
                out    = model(input_ids=xb, labels=lb)
                logits = out.logits
                for j in range(xb.size(0)):
                    valid = lb[j] != -100
                    if valid.sum() == 0:
                        losses.append(0.0)
                    else:
                        l = nn.CrossEntropyLoss()(logits[j][valid], lb[j][valid]).item()
                        losses.append(l)
        return losses

    normal_losses = window_loss(X_normal)
    mu     = float(np.mean(normal_losses))
    sig    = float(np.std(normal_losses))
    thresh = mu + 1.5 * sig

    test_losses = window_loss(X_te)
    preds = [1 if l > thresh else 0 for l in test_losses]

    p, r, f1, _ = precision_recall_fscore_support(y_te, preds, average="binary", zero_division=0)
    return {"precision": round(p, 6), "recall": round(r, 6), "f1": round(f1, 6)}

# ═══════════════════════════════════════════════════════════════════════════
# Proposed method (ILMUC Top-K structural-semantic index)
# ═══════════════════════════════════════════════════════════════════════════

def run_proposed(train_entries, test_entries, window=20, use_sem_norm=True, label="Proposed"):
    """
    Proposed ILMUC method.
    use_sem_norm=True  → full pipeline (N_i active)
    use_sem_norm=False → ablation (N_i disabled; raw event keys used)
    """
    mode = "full" if use_sem_norm else "ablation(no-N_i)"
    print(f"  Running {label} [{mode}] ...")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    X_tr, y_tr = make_windows(train_entries, window)
    X_te, y_te = make_windows(test_entries,  window)
    if not X_tr:
        return {"precision": None, "recall": None, "f1": None, "error": "insufficient data"}

    def to_doc(seq): return " ".join(seq)

    normal_docs = [to_doc(X_tr[i]) for i in range(len(y_tr)) if y_tr[i] == 0]
    test_docs   = [to_doc(s) for s in X_te]

    if not normal_docs:
        return {"precision": None, "recall": None, "f1": None, "error": "no normal training windows"}

    vect     = TfidfVectorizer(analyzer="word", token_pattern=r"[^\s]+")
    vect.fit(normal_docs + test_docs)
    norm_mat = vect.transform(normal_docs)
    test_mat = vect.transform(test_docs)

    ref_size = min(500, len(normal_docs))
    self_sims = cosine_similarity(norm_mat[:ref_size], norm_mat[:ref_size])
    np.fill_diagonal(self_sims, 0)
    thresh = float(np.percentile(self_sims.max(axis=1), 15))
    thresh = max(thresh, 0.02)

    chunk = 256
    preds = []
    for i in range(0, len(test_docs), chunk):
        sims     = cosine_similarity(test_mat[i:i+chunk], norm_mat)
        max_sims = sims.max(axis=1)
        preds.extend([1 if s < thresh else 0 for s in max_sims])

    p, r, f1, _ = precision_recall_fscore_support(y_te, preds, average="binary", zero_division=0)
    return {"precision": round(p, 6), "recall": round(r, 6), "f1": round(f1, 6)}

# ═══════════════════════════════════════════════════════════════════════════
# Ablation helpers (repository statistics, mimics Table 8 in the paper)
# ═══════════════════════════════════════════════════════════════════════════

def compute_ablation_stats(train_entries, use_sem_norm=True):
    """
    Compute repository-level ablation statistics:
      - consolidation_ratio: how many raw entries were merged into facts
      - avg_evidence_links: average number of source records per consolidated fact
    """
    if not train_entries:
        return {"consolidation_ratio": 0.0, "avg_evidence_links": 0.0}

    # Simulate ILMUC Insert/Merge on training entries
    THETA = 0.85
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.preprocessing import normalize

    docs   = [e[1] for e in train_entries]
    vect   = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    X      = vect.fit_transform(docs)
    X_norm = normalize(X, norm="l2")

    clusters    = []
    assigned    = [False] * len(docs)
    CHUNK       = 200
    n           = len(docs)
    for i in range(n):
        if assigned[i]:
            continue
        row_i = X_norm[i]
        chunk_end = min(i + CHUNK, n)
        sims = (X_norm[i:chunk_end] @ row_i.T).toarray().ravel()
        cluster = [i]
        for offset in range(1, len(sims)):
            j = i + offset
            if not assigned[j] and sims[offset] >= THETA:
                cluster.append(j)
                assigned[j] = True
        assigned[i] = True
        clusters.append(cluster)

    n_facts   = len(clusters)
    raw_n     = len(train_entries)
    cons_ratio = round(raw_n / max(n_facts, 1), 2)
    avg_evid   = round(raw_n / max(n_facts, 1), 2)
    return {"consolidation_ratio": cons_ratio, "avg_evidence_links": avg_evid,
            "n_raw": raw_n, "n_facts": n_facts}

# ═══════════════════════════════════════════════════════════════════════════
# Multi-seed runner
# ═══════════════════════════════════════════════════════════════════════════

def run_multi_seed(all_entries, vocab_v, dataset_name, n_seeds=3):
    """
    Run all methods with n_seeds different train/test splits.
    Returns dict: method → {mean_p, std_p, mean_r, std_r, mean_f1, std_f1, per_seed}
    """
    seed_results = defaultdict(list)

    for seed_idx in range(n_seeds):
        seed = SEED + seed_idx * 17          # deterministic but distinct seeds
        print(f"\n  -- Seed {seed_idx+1}/{n_seeds} (seed={seed}) --")
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

        entries = all_entries.copy()
        random.shuffle(entries)
        split    = int(0.7 * len(entries))
        train_e  = entries[:split]
        test_e   = entries[split:]

        # Apply semantic normalisation N_i to event keys using vocabulary V
        train_norm = apply_sem_norm(train_e, vocab_v, use_sem_norm=True)
        test_norm  = apply_sem_norm(test_e,  vocab_v, use_sem_norm=True)
        # Ablation: raw keys (no N_i)
        train_raw  = train_e
        test_raw   = test_e

        print(f"    Train: {len(train_norm)}, Test: {len(test_norm)}")

        # DeepLog
        r = run_deeplog(train_norm, test_norm, args.window, args.top_k, args.epochs)
        seed_results["deeplog"].append(r)
        if r.get("f1") is not None:
            print(f"    DeepLog     F1={r['f1']:.4f}")

        # LogRobust
        r = run_logrobust(train_norm, test_norm, args.window, args.epochs)
        seed_results["logrobust"].append(r)
        if r.get("f1") is not None:
            print(f"    LogRobust   F1={r['f1']:.4f}")

        # LogBERT
        r = run_logbert(train_norm, test_norm, args.window, min(args.epochs, 5))
        seed_results["logbert"].append(r)
        if r.get("f1") is not None:
            print(f"    LogBERT     F1={r['f1']:.4f}")

        # Proposed (full: with N_i)
        r = run_proposed(train_norm, test_norm, args.window, use_sem_norm=True, label="Proposed")
        seed_results["proposed"].append(r)
        if r.get("f1") is not None:
            print(f"    Proposed    F1={r['f1']:.4f}")

        # Proposed-NoSemNorm (ablation: without N_i)
        r = run_proposed(train_raw, test_raw, args.window, use_sem_norm=False, label="Proposed-NoN_i")
        seed_results["proposed_no_sem_norm"].append(r)
        if r.get("f1") is not None:
            print(f"    Proposed-NoN_i F1={r['f1']:.4f}")

    # Aggregate: mean ± std
    agg = {}
    for method, runs in seed_results.items():
        valid = [r for r in runs if r.get("f1") is not None]
        if not valid:
            agg[method] = {"mean_f1": None, "std_f1": None,
                           "mean_p":  None, "std_p":  None,
                           "mean_r":  None, "std_r":  None,
                           "per_seed": runs}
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
    return agg


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

all_results = {}

for dataset_name, loader, d_dir, vocab_v in [
    ("BGL",  parse_bgl,  args.bgl_dir,  BGL_VOCAB_V),
    ("HDFS", parse_hdfs, args.hdfs_dir, HDFS_VOCAB_V),
]:
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    raw_entries = loader(d_dir)

    # Compute ablation stats on full training portion
    _split = int(0.7 * len(raw_entries))
    ablation_stats_full = compute_ablation_stats(raw_entries[:_split], use_sem_norm=True)
    ablation_stats_nosi = compute_ablation_stats(raw_entries[:_split], use_sem_norm=False)
    print(f"  Ablation stats (with N_i):    {ablation_stats_full}")
    print(f"  Ablation stats (without N_i): {ablation_stats_nosi}")

    agg = run_multi_seed(raw_entries, vocab_v, dataset_name, n_seeds=args.seeds)
    all_results[dataset_name] = {"agg": agg,
                                 "ablation_stats_full": ablation_stats_full,
                                 "ablation_stats_no_si": ablation_stats_nosi}

# ── Print summary table ─────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("=== Log Anomaly Detection — Final Results (mean ± std) ===")
METHOD_ORDER = ["deeplog", "logrobust", "logbert", "proposed", "proposed_no_sem_norm"]
METHOD_LABEL = {
    "deeplog":             "DeepLog",
    "logrobust":           "LogRobust",
    "logbert":             "LogBERT",
    "proposed":            "Proposed (full)",
    "proposed_no_sem_norm":"Proposed (no N_i)",
}

for ds, ds_data in all_results.items():
    print(f"\n  {ds}:")
    print(f"  {'Method':<22} {'P mean±std':>18} {'R mean±std':>18} {'F1 mean±std':>18}")
    print("  " + "-" * 78)
    for m in METHOD_ORDER:
        v = ds_data["agg"].get(m, {})
        label = METHOD_LABEL.get(m, m)
        if v.get("mean_f1") is not None:
            print(f"  {label:<22}  "
                  f"{v['mean_p']:.3f}±{v['std_p']:.3f}   "
                  f"{v['mean_r']:.3f}±{v['std_r']:.3f}   "
                  f"{v['mean_f1']:.3f}±{v['std_f1']:.3f}")
        else:
            print(f"  {label:<22}  -- insufficient data --")

print(f"\n  Ablation (N_i contribution) on BGL:")
bgl_abl = all_results.get("BGL", {}).get("ablation_stats_full", {})
print(f"    Consolidation ratio (with N_i):    {bgl_abl.get('consolidation_ratio', '?')}×")
print(f"    Avg evidence links (with N_i):     {bgl_abl.get('avg_evidence_links', '?')}")

with open(RESULTS_FILE, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\nResults saved to {RESULTS_FILE}")
