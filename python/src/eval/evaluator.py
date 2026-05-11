from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                              f1_score, confusion_matrix,
                              classification_report, roc_auc_score)

from ..dataio        import load_artifact
from ..models        import SparseNet, SparseAutoencoder, HammingCodebook, SimpleCNN
from ..preprocessing import build_feature_tensor
from ..utils         import (create_eval_loader, resolve_device,
                              FeatureTensorDataset, prepare_unique_file)
from ..analysis      import (generate_osr_confusion_outputs,
                              plot_osr_eval_feature_embedding)

try:
    from ..legacy_models import (LiteratureBaseline_ResNet18,
                                 LiteratureBaseline_DenseNet121,
                                 LiteratureBaseline_VGG16)
    _LEGACY = {
        "resnet18":    LiteratureBaseline_ResNet18,
        "densenet121": LiteratureBaseline_DenseNet121,
        "vgg_16":      LiteratureBaseline_VGG16,
    }
except ImportError:
    _LEGACY = {}

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "sparse_net": SparseNet,
    "simple_cnn": SimpleCNN,
    **_LEGACY,
}

# Default architecture constants — must match the values used during training.
NUM_CLASSES     = 10
K_PROTOTYPES    = 4
FINGERPRINT_DIM = 256


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ckpt_path(project_root: Path, model_name: str,
               seed: int, n: int) -> Path:
    return (project_root / "artifacts" / "checkpoints"
            / f"{model_name}_seed{seed}_n{n}.pt")


def _sae_path(project_root: Path, seed: int, n: int) -> Path:
    return (project_root / "artifacts" / "checkpoints"
            / f"sparse_net_sae_seed{seed}_n{n}.pt")


def _codebook_path(project_root: Path, seed: int, n: int) -> Path:
    return (project_root / "artifacts" / "checkpoints"
            / f"sparse_net_codebook_seed{seed}_n{n}.pt")


def _known_loader(project_root, spec, seed, n, batch_size, device):
    path = (project_root / "artifacts" / "datasets" / "impaired"
            / f"impaired_dataset_{spec}_seed{seed}_n{n}_eval.mat")
    if not path.exists():
        raise FileNotFoundError(f"Known eval dataset not found: {path}")
    art = load_artifact(str(path), load_params=False)
    x_stft, x_iq, y = build_feature_tensor(art)
    return create_eval_loader(FeatureTensorDataset(x_stft, x_iq, y),
                              batch_size, device)


def _unknown_loader(project_root, spec, seed, n, batch_size, device):
    path = (project_root / "artifacts" / "datasets" / "unknown"
            / f"unknown_dataset_{spec}_seed{seed}_n{n}_test.mat")
    if not path.exists():
        raise FileNotFoundError(f"Unknown eval dataset not found: {path}")
    art = load_artifact(str(path), load_params=False)
    x_stft, x_iq, _ = build_feature_tensor(art)
    yu = torch.full((x_stft.size(0),), -1, dtype=torch.long)
    return create_eval_loader(FeatureTensorDataset(x_stft, x_iq, yu),
                              batch_size, device)


def _load_sparse_net(project_root, ckpt_seed, ckpt_n, device):
    path = _ckpt_path(project_root, "sparse_net", ckpt_seed, ckpt_n)
    if not path.exists():
        raise FileNotFoundError(f"SparseNet checkpoint not found: {path}")
    model = SparseNet(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def _load_sae(project_root, ckpt_seed, ckpt_n, device):
    path = _sae_path(project_root, ckpt_seed, ckpt_n)
    sae  = SparseAutoencoder(
        input_dim    = FINGERPRINT_DIM,
        num_classes  = NUM_CLASSES,
        k_prototypes = K_PROTOTYPES,
    ).to(device)
    if path.exists():
        sae.load_state_dict(torch.load(path, map_location=device))
    else:
        print(f"  [warn] SAE checkpoint not found at {path} — using uninitialised SAE")
    sae.eval()
    return sae


def _load_codebook(project_root, ckpt_seed, ckpt_n, device):
    path     = _codebook_path(project_root, ckpt_seed, ckpt_n)
    codebook = HammingCodebook(
        num_classes  = NUM_CLASSES,
        code_dim     = FINGERPRINT_DIM,
        k            = K_PROTOTYPES,
    ).to(device)
    if path.exists():
        codebook.load_state_dict(torch.load(path, map_location=device))
    else:
        print(f"  [warn] Codebook checkpoint not found at {path} — using uninitialised codebook")
    codebook.eval()
    return codebook


def _run_osr_metrics(
        model, sae, codebook,
        k_loader, u_loader,
        threshold: float,
        device,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Shared inner loop for OSR metric computation.
    Returns (metrics_dict, labels, scores, preds, final_preds).
    OSR score = SAE reconstruction error + min Hamming distance to nearest prototype.
    """
    all_labels, all_scores, all_preds, all_final = [], [], [], []

    with torch.no_grad():
        for loader in (k_loader, u_loader):
            for x_s, x_i, y in loader:
                x_s, x_i = x_s.to(device), x_i.to(device)

                logits, _fp, mask = model(x_s, x_i, return_mask=True)
                preds  = logits.argmax(dim=1)
                score  = sae.reconstruction_error(mask)
                if codebook is not None:
                    score = score + codebook.hamming_distance_all_classes(mask).min(dim=1).values

                final = preds.clone()
                final[score > threshold] = -1

                all_labels.append(y.numpy())
                all_scores.append(score.cpu().numpy())
                all_preds.append(preds.cpu().numpy())
                all_final.append(final.cpu().numpy())

    labels = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)
    preds  = np.concatenate(all_preds)
    final  = np.concatenate(all_final)

    known_m = labels != -1
    unk_m   = labels == -1

    known_acc  = accuracy_score(labels[known_m], final[known_m]) if known_m.any() else 0.0
    backbone   = accuracy_score(labels[known_m], preds[known_m]) if known_m.any() else 0.0
    unk_recall = float(np.mean(final[unk_m] == -1))              if unk_m.any()   else 0.0
    far        = float(np.mean(final[known_m] == -1))            if known_m.any() else 0.0

    try:
        auroc = roc_auc_score((labels == -1).astype(int), scores)
    except ValueError:
        auroc = 0.5

    metrics = {
        "known_accuracy":    round(float(known_acc),  6),
        "backbone_accuracy": round(float(backbone),   6),
        "auroc":             round(float(auroc),       6),
        "unknown_recall":    round(float(unk_recall),  6),
        "false_alarm_rate":  round(float(far),         6),
    }
    return metrics, labels, scores, preds, final


# ─────────────────────────────────────────────────────────────────────────────
# Closed-set evaluation  (SparseNet + baselines)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_closed_set_model(
        model_name:        str,
        ckpt_seed:         int,
        ckpt_n_per_class:  int,
        eval_seed:         int,
        eval_n_per_class:  int,
        eval_spec_version: str,
        project_root:      Path,
        batch_size:        int  = 32,
        device_str:        str  = "auto",
) -> dict:
    """Closed-set classification metrics for any model in MODEL_REGISTRY."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. "
                         f"Available: {list(MODEL_REGISTRY)}")

    device = resolve_device(device_str)
    print(f"\n{'='*60}")
    print(f"Closed-set eval : {model_name}")
    print(f"Checkpoint      : seed={ckpt_seed}  n={ckpt_n_per_class}")
    print(f"Eval dataset    : seed={eval_seed}  n={eval_n_per_class} "
          f" spec={eval_spec_version}")
    print(f"Device          : {device}\n")

    ckpt = _ckpt_path(project_root, model_name, ckpt_seed, ckpt_n_per_class)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    model = MODEL_REGISTRY[model_name](num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device), strict=True)
    model.eval()

    loader = _known_loader(project_root, eval_spec_version,
                           eval_seed, eval_n_per_class, batch_size, device)
    n_samples = len(loader.dataset)
    print(f"  Eval samples : {n_samples}")

    y_true, y_pred = [], []
    with torch.no_grad():
        for x_s, x_i, yb in loader:
            x_s, x_i = x_s.to(device), x_i.to(device)
            logits = model(x_s, x_i)
            y_pred.extend(logits.argmax(1).cpu().tolist())
            y_true.extend(yb.tolist())

    acc     = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    f1_mac  = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    f1_wtd  = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm_arr  = confusion_matrix(y_true, y_pred,
                               labels=list(range(NUM_CLASSES)))
    report  = classification_report(y_true, y_pred,
                                    labels=list(range(NUM_CLASSES)),
                                    zero_division=0, output_dict=True)
    per_cls = {
        f"class_{c}": float(cm_arr[c, c] / cm_arr[c].sum())
        if cm_arr[c].sum() > 0 else 0.0
        for c in range(NUM_CLASSES)
    }

    print(f"  Accuracy          : {100*acc:.2f}%")
    print(f"  Balanced accuracy : {100*bal_acc:.2f}%")
    print(f"  F1 macro          : {f1_mac:.4f}")

    result = {
        "created_utc":  datetime.now(timezone.utc).isoformat(),
        "model_name":   model_name,
        "checkpoint":   {"seed": ckpt_seed, "n_per_class": ckpt_n_per_class,
                         "path": str(ckpt)},
        "eval_dataset": {"seed": eval_seed, "n_per_class": eval_n_per_class,
                         "spec_version": eval_spec_version,
                         "n_samples": n_samples},
        "metrics": {
            "accuracy":              round(float(acc),     6),
            "balanced_accuracy":     round(float(bal_acc), 6),
            "f1_macro":              round(float(f1_mac),  6),
            "f1_weighted":           round(float(f1_wtd),  6),
            "per_class_accuracy":    per_cls,
            "confusion_matrix":      cm_arr.tolist(),
            "classification_report": report,
        },
    }

    log_dir = project_root / "artifacts" / "logs" / "evaluation"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_name = (f"{model_name}_ckpt{ckpt_seed}n{ckpt_n_per_class}"
                f"_eval{eval_seed}n{eval_n_per_class}_{eval_spec_version}")
    log_path = prepare_unique_file(log_dir, f"{log_name}.json")
    with log_path.open("w") as f:
        json.dump(result, f, indent=2)
    print(f"  Log → {log_path}\n{'='*60}\n")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# OSR evaluation  (SparseNet + SAE + Codebook)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_osr_model(
        *,
        ckpt_seed:         int,
        ckpt_n_per_class:  int,
        eval_seed:         int,
        eval_n_per_class:  int,
        unk_n_per_class:   int,
        eval_spec_version: str,
        project_root:      Path,
        batch_size:        int   = 64,
        device_str:        str   = "auto",
        verbose:           bool  = True,
        threshold:         float = 0.5,
) -> dict:
    """
    OSR metrics for SparseNet + SAE + Codebook.

    OSR score = SAE reconstruction error + min Hamming distance to nearest prototype.
    Rejection: score > threshold → predicted unknown (-1).
    """
    device   = resolve_device(device_str)
    model    = _load_sparse_net(project_root, ckpt_seed, ckpt_n_per_class, device)
    sae      = _load_sae(project_root, ckpt_seed, ckpt_n_per_class, device)
    codebook = _load_codebook(project_root, ckpt_seed, ckpt_n_per_class, device)

    if verbose:
        print(f"\n{'='*60}")
        print(f"OSR eval  | ckpt seed={ckpt_seed} n={ckpt_n_per_class}")
        print(f"          | eval seed={eval_seed}  threshold={threshold}")
        print(f"{'='*60}")

    k_loader = _known_loader(project_root, eval_spec_version,
                             eval_seed, eval_n_per_class, batch_size, device)
    u_loader = _unknown_loader(project_root, eval_spec_version,
                               eval_seed, unk_n_per_class, batch_size, device)

    metrics, labels, scores, preds, final = _run_osr_metrics(
        model, sae, codebook, k_loader, u_loader, threshold, device)

    if verbose:
        print(f"  Known accuracy   : {100*metrics['known_accuracy']:.2f}%")
        print(f"  Backbone accuracy: {100*metrics['backbone_accuracy']:.2f}%")
        print(f"  AUROC            : {metrics['auroc']:.4f}")
        print(f"  Unknown recall   : {100*metrics['unknown_recall']:.2f}%")
        print(f"  False alarm rate : {100*metrics['false_alarm_rate']:.2f}%")

    ckpt = _ckpt_path(project_root, "sparse_net", ckpt_seed, ckpt_n_per_class)
    result = {
        "created_utc":  datetime.now(timezone.utc).isoformat(),
        "checkpoint":   {"seed": ckpt_seed, "n_per_class": ckpt_n_per_class,
                         "path": str(ckpt)},
        "eval_dataset": {"seed": eval_seed, "n_per_class": eval_n_per_class},
        "threshold":    threshold,
        "metrics":      metrics,
    }

    log_dir = project_root / "artifacts" / "logs" / "osr_evaluations"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_name = f"osr_eval_ckpt{ckpt_seed}n{ckpt_n_per_class}_eval{eval_seed}"
    log_path = prepare_unique_file(log_dir, f"{log_name}.json")
    with log_path.open("w") as f:
        json.dump(result, f, indent=2)

    return result


def evaluate_osr_model_with_diagnostics(
        *,
        ckpt_seed:         int,
        ckpt_n_per_class:  int,
        eval_seed:         int,
        eval_n_per_class:  int,
        unk_n_per_class:   int,
        eval_spec_version: str,
        project_root:      Path,
        fig_dir:           Path,
        batch_size:        int   = 32,
        device_str:        str   = "auto",
        snr_label:         str | None = None,
        threshold:         float = 0.5,
) -> dict:
    """
    evaluate_osr_model + OSR confusion matrix + t-SNE.
    Model, SAE, and codebook are loaded once and reused for metrics and plots.
    """
    device   = resolve_device(device_str)
    model    = _load_sparse_net(project_root, ckpt_seed, ckpt_n_per_class, device)
    sae      = _load_sae(project_root, ckpt_seed, ckpt_n_per_class, device)
    codebook = _load_codebook(project_root, ckpt_seed, ckpt_n_per_class, device)

    k_loader = _known_loader(project_root, eval_spec_version,
                             eval_seed, eval_n_per_class, batch_size, device)
    u_loader = _unknown_loader(project_root, eval_spec_version,
                               eval_seed, unk_n_per_class, batch_size, device)

    metrics, labels, scores, preds, final = _run_osr_metrics(
        model, sae, codebook, k_loader, u_loader, threshold, device)

    print(f"  Known acc={100*metrics['known_accuracy']:.2f}%  "
          f"AUROC={metrics['auroc']:.4f}  "
          f"Unk recall={100*metrics['unknown_recall']:.2f}%  "
          f"FAR={100*metrics['false_alarm_rate']:.2f}%")

    ckpt = _ckpt_path(project_root, "sparse_net", ckpt_seed, ckpt_n_per_class)
    result = {
        "created_utc":  datetime.now(timezone.utc).isoformat(),
        "checkpoint":   {"seed": ckpt_seed, "n_per_class": ckpt_n_per_class,
                         "path": str(ckpt)},
        "eval_dataset": {"seed": eval_seed, "n_per_class": eval_n_per_class},
        "threshold":    threshold,
        "metrics":      metrics,
    }

    log_dir = project_root / "artifacts" / "logs" / "osr_evaluations"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_name = f"osr_eval_ckpt{ckpt_seed}n{ckpt_n_per_class}_eval{eval_seed}"
    log_path = prepare_unique_file(log_dir, f"{log_name}.json")
    with log_path.open("w") as f:
        json.dump(result, f, indent=2)

    # ── diagnostics — loaders reused, no second model load ───────────────
    fig_dir.mkdir(parents=True, exist_ok=True)
    print("  Confusion matrix …")
    generate_osr_confusion_outputs(
        model, k_loader, u_loader, device, fig_dir,
        n_classes=NUM_CLASSES, snr_label=snr_label,
        sae=sae, codebook=codebook, threshold=threshold,
    )
    print("  t-SNE …")
    plot_osr_eval_feature_embedding(
        model, k_loader, u_loader, device, fig_dir,
        n_classes=NUM_CLASSES,
        title_suffix=f" — {snr_label}" if snr_label else "",
        snr_label=snr_label,
    )
    return result