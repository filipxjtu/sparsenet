from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

BLUE_II = {
    "dark":  "#081d58",
    "navy":  "#253494",
    "ocean": "#1d91c0",
    "sky":   "#41b6c4",
    "gray":  "#2c2c2c",
}


# ─────────────────────────────────────────────────────────────────────────────
# Unified collector
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _collect(model, loader, device, sae=None, codebook=None):
    """
    Single forward pass collector.

    For SparseNet: calls model(x_stft, x_iq, return_mask=True) → (logits, fp, mask).
    For SimpleCNN (or any model that ignores return_mask and returns a plain tensor):
      falls back to model(x_stft, x_iq) + extract_embedding for the fp; mask = None.

    OSR score = SAE recon error  +  min Hamming distance to nearest prototype.
    Either sae or codebook can be None; score accumulates whatever is present.
    If mask is None (SimpleCNN) the OSR score is always zero.

    Returns dict:
        y_true, y_pred, y_scores   — classification
        embeddings                 — fingerprint fp  (B, D)
        osr_score                  — higher = more likely unknown  (B,)
    """
    model.eval()
    acc = {"y_true": [], "y_pred": [], "y_scores": [],
           "embeddings": [], "osr_score": []}

    for x_stft, x_iq, y in loader:
        x_stft = x_stft.to(device)
        x_iq   = x_iq.to(device)

        out = model(x_stft, x_iq, return_mask=True)
        if isinstance(out, tuple):
            logits, fp, mask = out
        else:
            # Model doesn't produce a mask (e.g. SimpleCNN)
            logits = out
            fp     = model.extract_embedding(x_stft, x_iq)
            mask   = None

        score = torch.zeros(logits.size(0), device=device)
        if sae is not None and mask is not None:
            score = score + sae.reconstruction_error(mask)
        if codebook is not None and mask is not None:
            score = score + codebook.hamming_distance_all_classes(mask).min(dim=1).values

        acc["y_true"].append(y.numpy())
        acc["y_pred"].append(logits.argmax(dim=1).cpu().numpy())
        acc["y_scores"].append(F.softmax(logits, dim=1).cpu().numpy())
        acc["embeddings"].append(fp.cpu().numpy())
        acc["osr_score"].append(score.cpu().numpy())

    return {k: np.concatenate(v) for k, v in acc.items()}

def _tsne(embeddings: np.ndarray) -> np.ndarray:
    return TSNE(n_components=2, perplexity=30,
                init="pca", random_state=42).fit_transform(embeddings)


# ─────────────────────────────────────────────────────────────────────────────
# Classification diagnostics  (known samples only)
# ─────────────────────────────────────────────────────────────────────────────

def generate_confusion_outputs(
        model,
        loader,
        device,
        out_dir: Path,
        n_classes: int = 10,
) -> None:
    """
    Confusion matrix + per-class ROC curves + accuracy JSON.
    Expects loader of known samples only (y >= 0).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    d = _collect(model, loader, device)
    y_true   = d["y_true"]
    y_pred   = d["y_pred"]
    y_scores = d["y_scores"]

    # filter out any stray -1 labels defensively
    mask = y_true >= 0
    y_true, y_pred, y_scores = y_true[mask], y_pred[mask], y_scores[mask]

    # ── confusion matrix ─────────────────────────────────────────────────
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = np.nan_to_num(
            cm.astype(float) / cm.sum(axis=1, keepdims=True))

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(
        "Proportion", rotation=270, labelpad=14)
    ax.set_xlabel("Predicted class", fontweight="bold", color=BLUE_II["dark"])
    ax.set_ylabel("True class",      fontweight="bold", color=BLUE_II["dark"])
    ax.set_title("Normalised confusion matrix",
                 fontweight="bold", color=BLUE_II["dark"])
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}",
                    ha="center", va="center", fontsize=7,
                    color="white" if cm_norm[i, j] > 0.55 else BLUE_II["dark"])
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    # ── ROC curves ───────────────────────────────────────────────────────
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    fig, ax = plt.subplots(figsize=(6, 5))
    palette = sns.color_palette("tab10", n_classes)
    for c in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, c], y_scores[:, c])
        ax.plot(fpr, tpr, color=palette[c], linewidth=1.2,
                label=f"Class {c} (AUC={auc(fpr, tpr):.2f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Per-class ROC curves",
                 fontweight="bold", color=BLUE_II["dark"])
    ax.legend(fontsize=7, frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curves.png", dpi=300)
    plt.close(fig)

    # ── per-class accuracy JSON ───────────────────────────────────────────
    per_class = {
        f"class_{c}": float(np.mean(y_pred[y_true == c] == c))
        if np.sum(y_true == c) > 0 else 0.0
        for c in range(n_classes)
    }
    with open(out_dir / "per_class_accuracy.json", "w") as f:
        json.dump(per_class, f, indent=2)


def plot_cnn_feature_embedding(
        model,
        loader,
        device,
        out_dir: Path,
        n_classes: int = 10,
        title: str = "Feature embedding (t-SNE)",
) -> None:
    """
    t-SNE of SparseNet fingerprint space — known classes only.
    Pass a known-only loader; unknowns are filtered defensively.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    d      = _collect(model, loader, device)
    mask   = d["y_true"] >= 0
    emb_2d = _tsne(d["embeddings"][mask])
    labels = d["y_true"][mask]

    fig, ax = plt.subplots(figsize=(7, 6))
    palette = sns.color_palette("tab10", n_classes)
    for c in range(n_classes):
        idx = labels == c
        if idx.any():
            ax.scatter(emb_2d[idx, 0], emb_2d[idx, 1],
                       s=10, alpha=0.65, color=palette[c],
                       label=f"Class {c}", edgecolors="none")
    ax.legend(markerscale=2.5, frameon=False,
              bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    ax.set_title(title, fontweight="bold", color=BLUE_II["dark"])
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(out_dir / "feature_embedding.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# OSR diagnostics  (known + unknown loaders)
# ─────────────────────────────────────────────────────────────────────────────

def generate_osr_confusion_outputs(
        model,
        loader_known,
        loader_osr,
        device,
        out_dir: Path,
        n_classes:  int = 10,
        snr_label:  str | None = None,
        sae=None,
        codebook=None,
        threshold:  float = 0.5,
) -> None:
    """
    OSR confusion matrix (known classes + Unknown row/col).
    Rejection decision: osr_score > threshold → predicted Unknown.
    Unknown ground-truth samples arrive with y = -1.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    k_data = _collect(model, loader_known, device, sae, codebook)
    u_data = _collect(model, loader_osr,   device, sae, codebook)

    def _reject(d):
        preds = d["y_pred"].copy()
        preds[d["osr_score"] > threshold] = n_classes   # n_classes = Unknown slot
        return preds

    y_true = np.concatenate([
        k_data["y_true"],
        np.full(len(u_data["y_true"]), n_classes, dtype=int),  # map -1 → n_classes
    ])
    y_pred = np.concatenate([_reject(k_data), _reject(u_data)])

    sz = n_classes + 1
    cm = np.zeros((sz, sz), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = np.nan_to_num(
            cm.astype(float) / cm.sum(axis=1, keepdims=True))

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(
        "Proportion", rotation=270, labelpad=14)
    ticks = [str(c) for c in range(n_classes)] + ["Unk"]
    ax.set_xticks(range(sz)); ax.set_xticklabels(ticks, rotation=45, ha="right")
    ax.set_yticks(range(sz)); ax.set_yticklabels(ticks)
    ax.set_xlabel("Predicted", fontweight="bold", color=BLUE_II["dark"])
    ax.set_ylabel("True",      fontweight="bold", color=BLUE_II["dark"])
    suffix = f" — {snr_label}" if snr_label else ""
    ax.set_title(f"OSR confusion matrix{suffix}",
                 fontweight="bold", color=BLUE_II["dark"])
    for i in range(sz):
        for j in range(sz):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}",
                    ha="center", va="center", fontsize=7,
                    color="white" if cm_norm[i, j] > 0.55 else BLUE_II["dark"])
    plt.tight_layout()
    tag = snr_label.replace(" ", "") if snr_label else "eval"
    plt.savefig(out_dir / f"osr_confusion_{tag}.png", dpi=300)
    plt.close(fig)

    per_class = {
        (f"class_{c}" if c < n_classes else "unknown"):
            float(np.mean(y_pred[y_true == c] == c))
            if np.sum(y_true == c) > 0 else 0.0
        for c in range(sz)
    }
    with open(out_dir / "osr_per_class_accuracy.json", "w") as f:
        json.dump(per_class, f, indent=4)


def plot_osr_eval_feature_embedding(
        model,
        loader_known,
        loader_osr,
        device,
        out_dir: Path,
        n_classes:    int = 10,
        title_suffix: str = "",
        snr_label:    str | None = None,
) -> None:
    """
    t-SNE of fingerprint space — known classes coloured, unknowns as ✕.
    Uses a single forward pass per loader via _collect.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    k_data = _collect(model, loader_known, device)
    u_data = _collect(model, loader_osr,   device)

    embeddings = np.concatenate([k_data["embeddings"], u_data["embeddings"]])
    labels     = np.concatenate([k_data["y_true"],
                                  np.full(len(u_data["y_true"]), -1, dtype=int)])
    emb_2d     = _tsne(embeddings)

    fig, ax = plt.subplots(figsize=(9, 7))
    palette = sns.color_palette("tab20", n_classes)
    for c in range(n_classes):
        idx = labels == c
        if idx.any():
            ax.scatter(emb_2d[idx, 0], emb_2d[idx, 1],
                       s=12, alpha=0.65, color=palette[c],
                       label=f"Class {c}", edgecolors="none")
    idx_unk = labels == -1
    if idx_unk.any():
        ax.scatter(emb_2d[idx_unk, 0], emb_2d[idx_unk, 1],
                   s=30, color=BLUE_II["dark"], marker="X",
                   alpha=0.85, label="Unknown")
    ax.legend(markerscale=1.5, frameon=False,
              bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    ax.set_title(f"OSR feature embedding (t-SNE){title_suffix}",
                 fontweight="bold", color=BLUE_II["dark"])
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    sns.despine(ax=ax)
    plt.tight_layout()
    safe = (title_suffix.replace(" ", "_").replace("+", "p")
            .replace("-", "m").replace("—", "").strip("_"))
    fname = f"osr_embedding{'_'+safe if safe else ''}.png"
    plt.savefig(out_dir / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_snr_vs_accuracy(
        results:     list[dict],
        seed_to_snr: dict[int, float],
        out_dir:     Path,
        ckpt_tag:    str = "",
) -> None:
    """AUROC, Unknown Recall, and FAR vs SNR."""
    out_dir.mkdir(parents=True, exist_ok=True)

    points = sorted(
        [(seed_to_snr[r["eval_dataset"]["seed"]], r["metrics"])
         for r in results if r["eval_dataset"]["seed"] in seed_to_snr],
        key=lambda t: t[0],
    )
    if not points:
        return

    snr    = [p[0] for p in points]
    auroc  = [p[1]["auroc"] for p in points]
    recall = [100.0 * p[1]["unknown_recall"]   for p in points]
    far    = [100.0 * p[1]["false_alarm_rate"]  for p in points]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(snr, auroc, "o-",  lw=2, color=BLUE_II["ocean"], label="AUROC")
    ax.set_ylabel("AUROC", fontweight="bold", color=BLUE_II["dark"])
    ax.set_ylim(0, 1.05)

    ax2 = ax.twinx()
    ax2.plot(snr, recall, "s--", lw=2, color=BLUE_II["navy"], label="Unknown recall (%)")
    ax2.plot(snr, far,    "^:",  lw=2, color=BLUE_II["sky"],  label="False alarm rate (%)")
    ax2.set_ylabel("(%)", fontweight="bold", color=BLUE_II["dark"])
    ax2.set_ylim(0, 105)

    ax.set_xlabel("SNR (dB)", fontweight="bold", color=BLUE_II["dark"])
    ax.set_title(f"OSR metrics vs SNR — {ckpt_tag}",
                 fontweight="bold", color=BLUE_II["dark"])
    ax.set_xticks(snr)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=False)
    sns.despine(right=False)
    plt.tight_layout()
    plt.savefig(out_dir / f"snr_vs_performance_{ckpt_tag}.png", dpi=300)
    plt.close(fig)