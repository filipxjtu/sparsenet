from __future__ import annotations

from pathlib import Path

import torch

from python.src.train import train_model, HParams


def find_project_root() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "artifacts").exists():
            return p
    raise RuntimeError("Project root not found.")


def main():
    project_root = find_project_root()

    # ── what to train ────────────────────────────────────────────────────
    # "sparse_net" is the primary model — trains backbone + SAE together
    # in a single phase.
    # "simple_cnn" is the lightweight baseline.
    model_name   = "sparse_net"
    seeds        = [55]
    n_per_class_list = [2500]
    spec_version = "v2"
    n_epochs     = 50

    # ── hyperparameters ──────────────────────────────────────────────────
    # Override any default here; leave as None to use HParams defaults.
    hparams = HParams(
        lr              = 1e-3,
        weight_decay    = 1e-4,
        epochs          = n_epochs,
        batch_size      = 32,
        lambda_supcon   = 0.1,
        lambda_sae      = 0.1,
        sae_dict_size   = 512,
        sae_top_k       = 32,
        sae_lambda_l1   = 1e-3,
        num_classes     = 10,
        branch_dim      = 128,
        fingerprint_dim = 256,
        cosine_scale    = 16.0,
        stochastic_depth= 0.10,
        device          = "auto",
    )

    for seed in seeds:
        for n in n_per_class_list:
            hparams.seed = seed
            print(f"\n=== Training {model_name} | seed={seed} | n={n} ===")

            trained_model = train_model(
                seed=seed,
                project_root=project_root,
                model_name=model_name,
                n_per_class=n,
                spec_version=spec_version,
                n_epochs=n_epochs,
                hparams=hparams,
            )

            del trained_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()