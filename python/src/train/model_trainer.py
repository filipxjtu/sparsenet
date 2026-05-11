from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

from ..analysis   import generate_confusion_outputs, plot_cnn_feature_embedding
from ..dataio     import load_artifact
from ..models     import SparseNet, SparseAutoencoder, HammingCodebook, SimpleCNN
from ..preprocessing import build_feature_tensor, split_dataset
from ..train      import train_one_epoch, evaluate, HParams
from ..utils      import (create_train_loader, create_eval_loader,
                          resolve_device, FeatureTensorDataset,
                          prepare_unique_file, SupConLoss)

MODEL_REGISTRY = {
    "sparse_net": SparseNet,
    "simple_cnn": SimpleCNN,
}


def train_model(
        seed:         int,
        project_root: Path,
        model_name:   str,
        n_per_class:  int,
        spec_version: str,
        n_epochs:     int,
        hparams:      HParams | None = None,
) -> nn.Module:

    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {list(MODEL_REGISTRY)}"
        )

    # ── paths ────────────────────────────────────────────────────────────
    dataset_dir = project_root / "artifacts" / "datasets"
    train_file  = (dataset_dir / "impaired"
                   / f"impaired_dataset_{spec_version}_seed{seed}_n{n_per_class}_train.mat")
    eval_file   = (dataset_dir / "impaired"
                   / f"impaired_dataset_{spec_version}_seed{seed}_n{n_per_class}_eval.mat")
    val_report  = (project_root / "reports" / "validations"
                   / f"validation_seed{seed}_n{n_per_class}_{spec_version}.json")

    if not val_report.exists():
        raise RuntimeError(
            f"Validation report not found: {val_report}\n"
            "Run run_validation.py first."
        )

    # ── hparams ──────────────────────────────────────────────────────────
    if hparams is None:
        hparams = HParams(epochs=n_epochs, seed=seed)
    else:
        hparams.epochs = n_epochs
        hparams.seed   = seed

    if hparams.seed is not None:
        torch.manual_seed(hparams.seed)

    device = resolve_device(hparams.device)
    print(f"\n{'='*60}")
    print(f"Training : {model_name}  |  seed={seed}  |  n={n_per_class}")
    print(f"Device   : {device}")
    print(f"Epochs   : {hparams.epochs}  |  batch={hparams.batch_size}")
    print(f"λ_supcon={hparams.lambda_supcon}  λ_sae={hparams.lambda_sae}")
    print(f"{'='*60}\n")

    # ── data ─────────────────────────────────────────────────────────────
    train_artifact = load_artifact(str(train_file), load_params=False)
    eval_artifact  = load_artifact(str(eval_file),  load_params=False)

    x_stft_tr, x_iq_tr, y_tr = build_feature_tensor(train_artifact)
    x_stft_ev, x_iq_ev, y_ev = build_feature_tensor(eval_artifact)

    train_set, val_set = split_dataset(
        x_stft_tr, x_iq_tr, y_tr,
        train_ratio=0.8, seed=hparams.seed,
    )
    test_set = FeatureTensorDataset(x_stft_ev, x_iq_ev, y_ev)

    train_loader = create_train_loader(train_set, hparams.batch_size, device)
    val_loader   = create_eval_loader(val_set,   hparams.batch_size, device)
    test_loader  = create_eval_loader(test_set,  hparams.batch_size, device)

    # ── model ─────────────────────────────────────────────────────────────
    model_cls = MODEL_REGISTRY[model_name]

    if model_name == "sparse_net":
        model = model_cls(
            num_classes      = hparams.num_classes,
            branch_dim       = hparams.branch_dim,
            fingerprint_dim  = hparams.fingerprint_dim,
            supcon_dim       = hparams.supcon_dim,
            cosine_scale     = hparams.cosine_scale,
            stochastic_depth = hparams.stochastic_depth,
        ).to(device)
    else:
        model = model_cls(num_classes=hparams.num_classes).to(device)

    # ── SAE + Codebook (SparseNet only) ──────────────────────────────────
    use_sparse = (model_name == "sparse_net")

    sae = codebook = None
    if use_sparse:
        sae = SparseAutoencoder(
            input_dim    = hparams.fingerprint_dim,
            num_classes  = hparams.num_classes,
            k_prototypes = hparams.k_prototypes,
            top_k        = hparams.sae_top_k,
            lambda_l1    = hparams.sae_lambda_l1,
        ).to(device)

        codebook = HammingCodebook(
            num_classes  = hparams.num_classes,
            code_dim     = hparams.fingerprint_dim,
            k            = hparams.k_prototypes,
        ).to(device)

        dict_size = hparams.num_classes * hparams.k_prototypes
        top_k_eff = sae.top_k
        print(f"SAE  : dict_size={dict_size} ({hparams.num_classes}×{hparams.k_prototypes})"
              f"  top_k={top_k_eff}")
        print(f"Codebook : {hparams.num_classes} classes × {hparams.k_prototypes} prototypes\n")

    # ── losses + optimiser ───────────────────────────────────────────────
    criterion_ce     = nn.CrossEntropyLoss(label_smoothing=0.1)
    criterion_supcon = SupConLoss(temperature=0.1).to(device)

    opt_params = list(model.parameters())
    if sae is not None:
        opt_params += list(sae.parameters())

    optimizer = torch.optim.Adam(
        opt_params,
        lr=hparams.lr,
        weight_decay=hparams.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=hparams.epochs
    )

    # ── training loop ────────────────────────────────────────────────────
    metrics_log = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model":       model_name,
        "seed":        seed,
        "n_per_class": n_per_class,
        "hparams":     {k: getattr(hparams, k)
                        for k in hparams.__dataclass_fields__
                        if k != "device"},
        "epochs":      [],
    }

    best_val_acc        = 0.0
    best_model_state    = None
    best_sae_state      = None
    best_codebook_state = None

    for epoch in range(1, hparams.epochs + 1):

        if use_sparse:
            t_loss, t_ce, t_supcon, t_sae = train_one_epoch(
                model, train_loader, optimizer,
                criterion_ce, criterion_supcon, sae,
                device,
                lambda_supcon=hparams.lambda_supcon,
                lambda_sae=hparams.lambda_sae,
                codebook=codebook,
            )
        else:
            t_loss, t_ce, t_supcon, t_sae = _train_simple(
                model, train_loader, optimizer,
                criterion_ce, criterion_supcon,
                device, hparams.lambda_supcon,
            )

        val_loss, val_acc = evaluate(model, val_loader, criterion_ce, device)
        scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc    = val_acc
            best_model_state = {k: v.cpu().clone()
                                for k, v in model.state_dict().items()}
            if sae is not None:
                best_sae_state = {k: v.cpu().clone()
                                  for k, v in sae.state_dict().items()}
            if codebook is not None:
                best_codebook_state = {k: v.cpu().clone()
                                       for k, v in codebook.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Ep {epoch:03d} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | "
                f"loss={t_loss:.4f} "
                f"(ce={t_ce:.4f} sc={t_supcon:.4f} sae={t_sae:.4f}) | "
                f"val_acc={100*val_acc:.2f}%"
            )

        metrics_log["epochs"].append({
            "epoch":        epoch,
            "train_loss":   round(t_loss,    5),
            "ce_loss":      round(t_ce,      5),
            "supcon_loss":  round(t_supcon,  5),
            "sae_loss":     round(t_sae,     5),
            "val_loss":     round(val_loss,  5),
            "val_acc":      round(val_acc,   5),
            "lr":           round(scheduler.get_last_lr()[0], 8),
        })

    # ── restore best ─────────────────────────────────────────────────────
    model.load_state_dict(best_model_state)
    if sae is not None:
        sae.load_state_dict(best_sae_state)
    if codebook is not None:
        codebook.load_state_dict(best_codebook_state)

    # ── test evaluation ───────────────────────────────────────────────────
    test_loss, test_acc = evaluate(model, test_loader, criterion_ce, device)
    print(f"\nTest acc: {100*test_acc:.2f}%  |  loss: {test_loss:.4f}")
    print(f"Best val acc: {100*best_val_acc:.2f}%")
    metrics_log["test"] = {
        "test_loss": round(test_loss, 5),
        "test_acc":  round(test_acc,  5),
    }

    # ── diagnostics ───────────────────────────────────────────────────────
    fig_name  = f"{model_name}_seed{seed}_n{n_per_class}"
    fig_dir   = prepare_unique_file(
        project_root / "reports" / "figures", fig_name
    )
    generate_confusion_outputs(
        model, val_loader, device, fig_dir,
        n_classes=hparams.num_classes,
    )
    plot_cnn_feature_embedding(
        model, val_loader, device, fig_dir,
        n_classes=hparams.num_classes,
    )

    # ── save checkpoints ─────────────────────────────────────────────────
    ckpt_dir = project_root / "artifacts" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model_ckpt = prepare_unique_file(
        ckpt_dir, f"{model_name}_seed{seed}_n{n_per_class}.pt"
    )
    torch.save(best_model_state, model_ckpt)

    if use_sparse:
        sae_ckpt = prepare_unique_file(
            ckpt_dir, f"{model_name}_sae_seed{seed}_n{n_per_class}.pt"
        )
        codebook_ckpt = prepare_unique_file(
            ckpt_dir, f"{model_name}_codebook_seed{seed}_n{n_per_class}.pt"
        )
        torch.save(best_sae_state,      sae_ckpt)
        torch.save(best_codebook_state, codebook_ckpt)
        print(f"SAE ckpt      : {sae_ckpt}")
        print(f"Codebook ckpt : {codebook_ckpt}")

    # ── save training log ────────────────────────────────────────────────
    log_dir = project_root / "artifacts" / "logs" / "training"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = prepare_unique_file(
        log_dir, f"{model_name}_training_seed{seed}_n{n_per_class}.json"
    )
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_log, f, indent=2)

    print(f"\nModel ckpt : {model_ckpt}")
    print(f"Log        : {log_path}")
    print(f"Figures    : {fig_dir}")

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Fallback loop for SimpleCNN (no mask, no SAE, no codebook)
# ─────────────────────────────────────────────────────────────────────────────

def _train_simple(
        model:            nn.Module,
        loader:           torch.utils.data.DataLoader,
        optimizer:        torch.optim.Optimizer,
        criterion_ce:     nn.Module,
        criterion_supcon: nn.Module,
        device:           torch.device,
        lambda_supcon:    float,
) -> tuple[float, float, float, float]:
    model.train()
    t_total = t_ce = t_supcon = 0.0
    n = 0

    for x_stft, x_iq, y in loader:
        x_stft, x_iq, y = x_stft.to(device), x_iq.to(device), y.to(device)
        optimizer.zero_grad()

        logits = model(x_stft, x_iq)
        z      = torch.nn.functional.normalize(
                     model.extract_embedding(x_stft, x_iq), p=2, dim=1)

        ce_loss     = criterion_ce(logits, y)
        supcon_loss = criterion_supcon(z, y)
        loss        = ce_loss + lambda_supcon * supcon_loss
        loss.backward()
        optimizer.step()

        bs       = y.size(0)
        t_total  += loss.item()        * bs
        t_ce     += ce_loss.item()     * bs
        t_supcon += supcon_loss.item() * bs
        n        += bs

    if n == 0:
        raise RuntimeError("_train_simple: empty DataLoader.")

    return t_total / n, t_ce / n, t_supcon / n, 0.0