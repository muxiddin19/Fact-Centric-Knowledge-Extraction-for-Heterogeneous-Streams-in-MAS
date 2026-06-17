"""
run_video_exp.py
Video anomaly detection experiment — UCSD Ped2 benchmark.

Methods compared:
  1. AutoEncoder   (frame-level reconstruction baseline)
  2. MNAD          (Memory-augmented Normality-Directed AE; Park et al. CVPR 2020)
  3. PatchCore     (coreset patch-level anomaly scoring; Roth et al. CVPR 2022, adapted)
  4. Proposed      (ILMUC MAS fact repository applied to spatio-temporal clip events)

Dataset: UCSD Ped2 (standard video anomaly benchmark).
  Expected path: --data_dir ~/kbs_factmas/data/ucsd/UCSDped2
    Subfolders: Train/Train001/*.tif, Test/Test001/*.tif, Test/Test001_gt/*.bmp
  Falls back to synthetic if dataset not found.

Metric: frame-level AUC-ROC (standard for video anomaly detection).
         Also reports frame-level F1 at optimal threshold.
Statistical significance: --seeds N runs.
"""
import os, json, random, argparse
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"

import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ── CLI ────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--data_dir",    default=str(Path.home() / "kbs_factmas/data/ucsd/UCSDped2"))
parser.add_argument("--results_dir", default=str(Path.home() / "kbs_factmas/results/video"))
parser.add_argument("--batch_size",  type=int, default=32)
parser.add_argument("--epochs",      type=int, default=20)
parser.add_argument("--seeds",       type=int, default=3)
parser.add_argument("--img_size",    type=int, default=96,   help="Resize frames to img_size×img_size")
parser.add_argument("--patch_size",  type=int, default=16,   help="Patch size for PatchCore")
parser.add_argument("--memory_size", type=int, default=100,  help="Memory slots for MNAD")
parser.add_argument("--clip_len",    type=int, default=16,   help="Temporal window for Proposed method")
parser.add_argument("--gpu",         default="0")
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Path(args.results_dir).mkdir(parents=True, exist_ok=True)
RESULTS_FILE = Path(args.results_dir) / "video_results.json"
print(f"Device: {DEVICE} | Seeds: {args.seeds} | Image size: {args.img_size}")

# ═══════════════════════════════════════════════════════════════════════════
# UCSD Ped2 data loading
# ═══════════════════════════════════════════════════════════════════════════

def load_ucsd_ped2(data_dir: str, img_size: int):
    """
    Load UCSD Ped2 dataset.
    Directory structure expected:
      data_dir/Train/Train001/*.tif   (normal training frames)
      data_dir/Test/Test001/*.tif     (test frames)
      data_dir/Test/Test001_gt/*.bmp  (per-frame GT: 8-bit BMP, >0 = anomaly pixel)

    Returns:
      train_frames: (N_train, C, H, W)  float32 [0,1]
      test_frames:  (N_test,  C, H, W)  float32 [0,1]
      test_labels:  (N_test,)  int {0=normal, 1=anomaly}
    """
    try:
        import cv2
    except ImportError:
        print("  opencv-python not available → synthetic fallback")
        return _synthetic_video(img_size)

    dp = Path(data_dir)
    if not dp.exists():
        print(f"  Data dir not found: {data_dir} → synthetic fallback")
        return _synthetic_video(img_size)

    train_dir = dp / "Train"
    test_dir  = dp / "Test"
    if not train_dir.exists() or not test_dir.exists():
        print(f"  Train/Test dirs missing → synthetic fallback")
        return _synthetic_video(img_size)

    def load_clip_dir(clip_dir, ext=(".tif", ".png", ".jpg")):
        frames = []
        all_files = sorted(clip_dir.iterdir())
        for fp in all_files:
            if fp.suffix.lower() not in ext:
                continue
            img = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (img_size, img_size))
            frames.append(img)
        return frames  # list of (H, W) uint8

    # ── Training frames (all clips are normal) ───────────────────────────
    train_frames_raw = []
    train_clips = sorted([d for d in train_dir.iterdir() if d.is_dir()])
    print(f"  Loading {len(train_clips)} training clips ...")
    for clip_dir in train_clips:
        fs = load_clip_dir(clip_dir)
        train_frames_raw.extend(fs)
    print(f"  Training frames: {len(train_frames_raw)}")

    if not train_frames_raw:
        print("  No training frames found → synthetic fallback")
        return _synthetic_video(img_size)

    # ── Test frames + ground truth ────────────────────────────────────────
    test_clips = sorted([d for d in test_dir.iterdir()
                         if d.is_dir() and not d.name.endswith("_gt")])
    gt_clips   = sorted([d for d in test_dir.iterdir()
                         if d.is_dir() and d.name.endswith("_gt")])

    # Map test clip → gt clip by stem name
    gt_map = {d.name.replace("_gt", ""): d for d in gt_clips}

    test_frames_raw, test_labels_list = [], []
    print(f"  Loading {len(test_clips)} test clips ...")
    for clip_dir in test_clips:
        clip_name = clip_dir.name
        gt_dir    = gt_map.get(clip_name)
        clip_frames = load_clip_dir(clip_dir)

        if gt_dir is not None:
            gt_files = sorted([f for f in gt_dir.iterdir()
                                if f.suffix.lower() in (".bmp", ".png")])
            # Align GT to frame count
            for i, frame in enumerate(clip_frames):
                if i < len(gt_files):
                    gt_img = cv2.imread(str(gt_files[i]), cv2.IMREAD_GRAYSCALE)
                    label  = 1 if (gt_img is not None and gt_img.max() > 0) else 0
                else:
                    label = 0
                test_frames_raw.append(frame)
                test_labels_list.append(label)
        else:
            # No GT → treat all as normal (conservative)
            for frame in clip_frames:
                test_frames_raw.append(frame)
                test_labels_list.append(0)

    print(f"  Test frames: {len(test_frames_raw)}, "
          f"anomalies: {sum(test_labels_list)} ({100*sum(test_labels_list)/max(len(test_labels_list),1):.1f}%)")

    if not test_frames_raw:
        print("  No test frames → synthetic fallback")
        return _synthetic_video(img_size)

    # Convert to (N, C, H, W) — grayscale → replicate to 3 channels
    def to_tensor(frames_list):
        arr = np.array(frames_list, dtype=np.float32) / 255.0  # (N, H, W)
        return np.stack([arr, arr, arr], axis=1)                # (N, 3, H, W)

    train_frames = to_tensor(train_frames_raw)
    test_frames  = to_tensor(test_frames_raw)
    test_labels  = np.array(test_labels_list, dtype=np.int32)

    return train_frames, test_frames, test_labels


def _synthetic_video(img_size=64, n_train=2000, n_test=1000, anomaly_rate=0.15):
    """
    Synthetic video fallback: correlated frame sequences.
    Normal: slowly drifting background (small inter-frame difference).
    Anomaly: sudden high-magnitude perturbation.
    """
    rng = np.random.RandomState(42)
    C   = 3
    print(f"  Generating synthetic video: train={n_train}, test={n_test} ({anomaly_rate*100:.0f}% anomaly)")

    # Normal training: random walk in pixel space (small steps)
    base = rng.rand(C, img_size, img_size).astype(np.float32)
    train_frames = []
    for _ in range(n_train):
        base = np.clip(base + rng.randn(C, img_size, img_size).astype(np.float32) * 0.02, 0, 1)
        train_frames.append(base.copy())
    train_frames = np.stack(train_frames, axis=0)

    # Test: same random walk but with injected anomaly bursts
    base = rng.rand(C, img_size, img_size).astype(np.float32)
    test_frames, test_labels = [], []
    n_anom  = int(n_test * anomaly_rate)
    anom_frames = set(rng.choice(n_test, n_anom, replace=False).tolist())
    for i in range(n_test):
        if i in anom_frames:
            anomaly = np.clip(base + rng.randn(C, img_size, img_size).astype(np.float32) * 0.5, 0, 1)
            test_frames.append(anomaly)
            test_labels.append(1)
        else:
            base = np.clip(base + rng.randn(C, img_size, img_size).astype(np.float32) * 0.02, 0, 1)
            test_frames.append(base.copy())
            test_labels.append(0)
    test_frames = np.stack(test_frames, axis=0)
    test_labels = np.array(test_labels, dtype=np.int32)
    return train_frames, test_frames, test_labels


class FrameDataset(Dataset):
    def __init__(self, frames):
        self.frames = torch.from_numpy(frames)
    def __len__(self): return len(self.frames)
    def __getitem__(self, i): return self.frames[i]

# ═══════════════════════════════════════════════════════════════════════════
# AutoEncoder baseline
# ═══════════════════════════════════════════════════════════════════════════

class AutoEncoder(nn.Module):
    def __init__(self, C=3, img_size=96):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(C, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
        )
        dummy = torch.zeros(1, C, img_size, img_size)
        flat  = self.enc(dummy).view(1, -1).shape[1]
        self.fc_enc = nn.Linear(flat, 256)
        self.fc_dec = nn.Linear(256, flat)
        s = img_size // 8
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64,  32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32,   C, 4, 2, 1), nn.Sigmoid(),
        )
        self.s = s

    def forward(self, x):
        h   = self.enc(x)
        B   = h.shape[0]
        z   = self.fc_enc(h.view(B, -1))
        h2  = self.fc_dec(z).view(B, 128, self.s, self.s)
        return self.dec(h2)


def run_autoencoder(train_frames, test_frames, test_labels, epochs=20):
    print("  Training AutoEncoder ...")
    C = train_frames.shape[1]
    model = AutoEncoder(C, args.img_size).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
    ds    = FrameDataset(train_frames)
    dl    = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                       num_workers=4, pin_memory=True)
    for ep in range(epochs):
        model.train()
        total = 0.0
        for xb in dl:
            xb = xb.to(DEVICE)
            loss = F.mse_loss(model(xb), xb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        if (ep + 1) % 5 == 0:
            print(f"    ep {ep+1}/{epochs}  loss={total/len(dl):.5f}")

    model.eval()
    scores = []
    te_dl  = DataLoader(FrameDataset(test_frames), batch_size=128, shuffle=False)
    with torch.no_grad():
        for xb in te_dl:
            xb  = xb.to(DEVICE)
            err = F.mse_loss(model(xb), xb, reduction="none").mean(dim=(1,2,3))
            scores.extend(err.cpu().tolist())
    return _score_to_metrics(np.array(scores), test_labels)

# ═══════════════════════════════════════════════════════════════════════════
# MNAD  (Memory-augmented Normality-Directed AE; Park et al. CVPR 2020)
# ═══════════════════════════════════════════════════════════════════════════

class MemModule(nn.Module):
    def __init__(self, M=100, dim=256):
        super().__init__()
        self.mem = nn.Parameter(torch.randn(M, dim))
    def forward(self, z):
        attn  = F.softmax(z @ self.mem.T, dim=-1)
        z_hat = attn @ self.mem
        return z_hat, attn


class MNADModel(nn.Module):
    def __init__(self, C=3, img_size=96, M=100):
        super().__init__()
        self.enc  = nn.Sequential(
            nn.Conv2d(C, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
        )
        dummy = torch.zeros(1, C, img_size, img_size)
        flat  = self.enc(dummy).view(1, -1).shape[1]
        self.fc_enc = nn.Linear(flat, 256)
        self.mem    = MemModule(M, 256)
        self.fc_dec = nn.Linear(256, flat)
        s = img_size // 8
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32,  C, 4, 2, 1), nn.Sigmoid(),
        )
        self.s = s

    def forward(self, x):
        h     = self.enc(x)
        B     = h.shape[0]
        z     = self.fc_enc(h.view(B, -1))
        z_hat, attn = self.mem(z)
        h2    = self.fc_dec(z_hat).view(B, 128, self.s, self.s)
        recon = self.dec(h2)
        return recon, z, z_hat, attn


def run_mnad(train_frames, test_frames, test_labels, epochs=20):
    print("  Training MNAD ...")
    C = train_frames.shape[1]
    model = MNADModel(C, args.img_size, args.memory_size).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
    ds    = FrameDataset(train_frames)
    dl    = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                       num_workers=4, pin_memory=True)
    for ep in range(epochs):
        model.train()
        total = 0.0
        for xb in dl:
            xb = xb.to(DEVICE)
            recon, z, z_hat, attn = model(xb)
            rec_loss = F.mse_loss(recon, xb)
            eps = 1e-8
            ent_loss = (-attn * (attn + eps).log()).sum(dim=1).mean()
            loss = rec_loss + 0.0002 * ent_loss
            opt.zero_grad(); loss.backward(); opt.step()
            total += rec_loss.item()
        if (ep + 1) % 5 == 0:
            print(f"    ep {ep+1}/{epochs}  recon_loss={total/len(dl):.5f}")

    model.eval()
    scores = []
    te_dl  = DataLoader(FrameDataset(test_frames), batch_size=64, shuffle=False)
    with torch.no_grad():
        for xb in te_dl:
            xb = xb.to(DEVICE)
            recon, _, _, _ = model(xb)
            err = F.mse_loss(recon, xb, reduction="none").mean(dim=(1,2,3))
            scores.extend(err.cpu().tolist())
    return _score_to_metrics(np.array(scores), test_labels)

# ═══════════════════════════════════════════════════════════════════════════
# PatchCore  (adapted from Roth et al. CVPR 2022 for video frames)
# ═══════════════════════════════════════════════════════════════════════════

class PatchExtractor(nn.Module):
    def __init__(self, C=3, feat_dim=128, patch_size=16):
        super().__init__()
        self.P = patch_size
        self.net = nn.Sequential(
            nn.Conv2d(C, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, feat_dim, 3, 1, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )

    def forward_patches(self, x):
        B, C, H, W = x.shape
        P = self.P
        ph, pw = H // P, W // P
        patches = x.unfold(2, P, P).unfold(3, P, P)          # (B,C,ph,pw,P,P)
        flat    = patches.contiguous().view(B*ph*pw, C, P, P)
        feats   = self.net(flat)                              # (B*ph*pw, dim)
        return feats.view(B, ph*pw, -1)


def _coreset(feats: np.ndarray, n=400):
    N = min(feats.shape[0], n)
    idx = [np.random.randint(feats.shape[0])]
    dists = np.full(feats.shape[0], np.inf)
    for _ in range(N - 1):
        d = np.linalg.norm(feats - feats[idx[-1]], axis=1)
        dists = np.minimum(dists, d)
        idx.append(int(np.argmax(dists)))
    return feats[np.array(idx)]


def run_patchcore(train_frames, test_frames, test_labels):
    print("  Running PatchCore ...")
    C = train_frames.shape[1]
    ext = PatchExtractor(C, feat_dim=128, patch_size=args.patch_size).to(DEVICE)
    dec = nn.Sequential(
        nn.Linear(128, 256), nn.ReLU(),
        nn.Linear(256, C * args.patch_size * args.patch_size), nn.Sigmoid(),
    ).to(DEVICE)
    opt = torch.optim.Adam(list(ext.parameters()) + list(dec.parameters()), lr=1e-3)
    ds  = FrameDataset(train_frames)
    dl  = DataLoader(ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)

    print("    Pre-training patch extractor ...")
    for ep in range(min(args.epochs, 8)):
        ext.train(); dec.train()
        for xb in dl:
            xb  = xb.to(DEVICE)
            B, C_, H, W = xb.shape; P = args.patch_size
            ph, pw = H // P, W // P
            patches = xb.unfold(2, P, P).unfold(3, P, P).contiguous().view(B*ph*pw, C_, P, P)
            feats   = ext.net(patches)
            recon   = dec(feats).view(B*ph*pw, C_, P, P)
            loss    = F.mse_loss(recon, patches)
            opt.zero_grad(); loss.backward(); opt.step()

    print("    Building coreset ...")
    ext.eval()
    all_feats = []
    dl2 = DataLoader(FrameDataset(train_frames), batch_size=32, shuffle=False)
    with torch.no_grad():
        for xb in dl2:
            feats = ext.forward_patches(xb.to(DEVICE)).view(-1, 128).cpu().numpy()
            all_feats.append(feats)
    coreset = _coreset(np.concatenate(all_feats, 0), n=400)
    print(f"    Coreset: {len(coreset)} patches")

    scores = []
    te_dl  = DataLoader(FrameDataset(test_frames), batch_size=32, shuffle=False)
    with torch.no_grad():
        for xb in te_dl:
            feats = ext.forward_patches(xb.to(DEVICE)).cpu().numpy()  # (B, N_p, 128)
            for b in range(feats.shape[0]):
                dists = np.linalg.norm(feats[b][:, None, :] - coreset[None, :, :], axis=-1)
                scores.append(float(dists.min(axis=1).max()))
    return _score_to_metrics(np.array(scores), test_labels)

# ═══════════════════════════════════════════════════════════════════════════
# Proposed: ILMUC on spatio-temporal motion events
# ═══════════════════════════════════════════════════════════════════════════

def _motion_energy(clip: np.ndarray):
    """Mean absolute frame difference across a clip (T,C,H,W)."""
    if clip.shape[0] < 2:
        return 0.0
    diffs = np.abs(np.diff(clip.astype(np.float32), axis=0))
    return float(diffs.mean())


def run_proposed_video(train_frames, test_frames, test_labels, clip_len=16):
    print("  Running Proposed (ILMUC video) ...")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    def frames_to_event_docs(frames, clip_len):
        docs, frame_starts = [], []
        n = len(frames)
        for i in range(0, n - clip_len + 1, clip_len // 2):
            clip    = frames[i:i+clip_len]
            energy  = _motion_energy(clip)
            # Use continuous energy buckets + spatial texture feature
            texture = float(frames[i].std())
            # Encode as structured token string for TF-IDF
            e_lvl = "low" if energy < 0.01 else ("mid" if energy < 0.04 else "high")
            t_lvl = "plain" if texture < 0.15 else ("medium" if texture < 0.30 else "rich")
            doc = f"energy_{e_lvl} texture_{t_lvl}"
            docs.append(doc)
            frame_starts.append(i)
        return docs, frame_starts

    train_docs, _ = frames_to_event_docs(train_frames, clip_len)
    test_docs, te_starts = frames_to_event_docs(test_frames, clip_len)

    if not train_docs or not test_docs:
        return {"auc": None, "f1": None, "error": "insufficient frames"}

    vect = TfidfVectorizer(analyzer="word", token_pattern=r"\S+")
    vect.fit(train_docs + test_docs)
    norm_mat = vect.transform(train_docs)
    test_mat = vect.transform(test_docs)

    # Percentile threshold on self-similarities
    ref_n    = min(300, len(train_docs))
    ssims    = cosine_similarity(norm_mat[:ref_n], norm_mat[:ref_n])
    np.fill_diagonal(ssims, 0)
    thresh   = max(float(np.percentile(ssims.max(axis=1), 10)), 0.05)

    # Clip-level anomaly scores
    sims         = cosine_similarity(test_mat, norm_mat)
    clip_scores  = 1.0 - sims.max(axis=1)            # (N_clips,)

    # Propagate to frame level (average over overlapping clips)
    n_test       = len(test_frames)
    f_scores     = np.zeros(n_test)
    f_hits       = np.zeros(n_test)
    for ci, fs in enumerate(te_starts):
        for fi in range(fs, min(fs + clip_len, n_test)):
            f_scores[fi] += clip_scores[ci]
            f_hits[fi]   += 1
    f_hits      = np.maximum(f_hits, 1)
    f_scores    = f_scores / f_hits

    n = min(len(f_scores), len(test_labels))
    return _score_to_metrics(f_scores[:n], test_labels[:n])

# ═══════════════════════════════════════════════════════════════════════════
# Common metrics
# ═══════════════════════════════════════════════════════════════════════════

def _score_to_metrics(scores: np.ndarray, labels: np.ndarray):
    n = min(len(scores), len(labels))
    scores, labels = scores[:n], labels[:n]
    if labels.sum() == 0 or labels.sum() == n:
        return {"auc": None, "f1": None, "error": "degenerate labels"}
    auc = float(roc_auc_score(labels, scores))
    best_f1 = 0.0
    for q in np.linspace(0, 100, 200):
        t = float(np.percentile(scores, q))
        p_ = (scores >= t).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(labels, p_, average="binary", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
    return {"auc": round(auc, 4), "f1": round(best_f1, 4)}

# ═══════════════════════════════════════════════════════════════════════════
# Multi-seed runner
# ═══════════════════════════════════════════════════════════════════════════

from collections import defaultdict

def run_multi_seed(train_f, test_f, test_y, n_seeds=3):
    seed_res = defaultdict(list)
    for si in range(n_seeds):
        seed = SEED + si * 17
        print(f"\n  -- Seed {si+1}/{n_seeds} (seed={seed}) --")
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

        idx    = np.random.permutation(len(train_f))
        tr     = train_f[idx]

        r = run_autoencoder(tr, test_f, test_y, epochs=args.epochs)
        seed_res["autoencoder"].append(r)
        print(f"    AutoEncoder  AUC={r.get('auc','?')}  F1={r.get('f1','?')}")

        r = run_mnad(tr, test_f, test_y, epochs=args.epochs)
        seed_res["mnad"].append(r)
        print(f"    MNAD         AUC={r.get('auc','?')}  F1={r.get('f1','?')}")

        r = run_patchcore(tr, test_f, test_y)
        seed_res["patchcore"].append(r)
        print(f"    PatchCore    AUC={r.get('auc','?')}  F1={r.get('f1','?')}")

        r = run_proposed_video(tr, test_f, test_y, clip_len=args.clip_len)
        seed_res["proposed"].append(r)
        print(f"    Proposed     AUC={r.get('auc','?')}  F1={r.get('f1','?')}")

    agg = {}
    for m, runs in seed_res.items():
        va = [r["auc"] for r in runs if r.get("auc") is not None]
        vf = [r["f1"]  for r in runs if r.get("f1")  is not None]
        agg[m] = {
            "mean_auc": round(float(np.mean(va)), 4) if va else None,
            "std_auc":  round(float(np.std(va)),  4) if va else None,
            "mean_f1":  round(float(np.mean(vf)), 4) if vf else None,
            "std_f1":   round(float(np.std(vf)),  4) if vf else None,
            "per_seed": runs,
        }
    return agg

# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

print("Loading dataset ...")
train_frames, test_frames, test_labels = load_ucsd_ped2(args.data_dir, args.img_size)
print(f"Dataset: train={len(train_frames)}, test={len(test_frames)}, "
      f"anomalies={test_labels.sum()} ({100*test_labels.mean():.1f}%)")

agg = run_multi_seed(train_frames, test_frames, test_labels, n_seeds=args.seeds)

print(f"\n{'='*60}")
print("=== Video Anomaly Detection — Final Results (mean ± std) ===")
ORDER = ["autoencoder", "mnad", "patchcore", "proposed"]
LABEL = {"autoencoder":"AutoEncoder","mnad":"MNAD (Park 2020)",
         "patchcore":"PatchCore (Roth 2022)","proposed":"Proposed (ILMUC-MAS)"}
print(f"{'Method':<26} {'AUC mean±std':>18} {'F1 mean±std':>15}")
print("-" * 62)
for m in ORDER:
    v = agg.get(m, {})
    lb = LABEL.get(m, m)
    if v.get("mean_auc") is not None:
        print(f"{lb:<26}  {v['mean_auc']:.3f}±{v['std_auc']:.3f}      {v['mean_f1']:.3f}±{v['std_f1']:.3f}")
    else:
        print(f"{lb:<26}  -- no data --")

with open(RESULTS_FILE, "w") as f:
    json.dump({"UCSDped2": {"agg": agg}}, f, indent=2)
print(f"\nResults saved to {RESULTS_FILE}")
