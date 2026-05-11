from __future__ import annotations

from pathlib import Path

from python.src.eval import (evaluate_osr_model_with_diagnostics,
                              evaluate_closed_set_model)
from python.src.analysis import plot_snr_vs_accuracy
from python.src.utils import prepare_unique_file


def find_project_root() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "artifacts").exists():
            return p
    raise RuntimeError("Project root not found.")


# ── seed → SNR (dB) mapping ──────────────────────────────────────────────────
EVAL_SEED_TO_SNR: dict[int, float] = {
    410:  10,
    118:   8,
    276:   6,
    314:   4,
    152:   2,
    340:   0,
    142:  -2,
    264:  -4,
    336:  -6,
    608:  -8,
    530: -10,
    472: -12,
    214: -14,
}

# ── config ───────────────────────────────────────────────────────────────────
CKPT_SEEDS       = [55]
CKPT_N_PER_CLASS = [2500]
EVAL_N_PER_CLASS = [500]
UNK_N_PER_CLASS  = 500
SPEC_VERSION     = "v2"
BATCH_SIZE       = 32
OSR_THRESHOLD    = 0.5    # SAE recon error rejection threshold

# Set to a subset of eval seeds for selective t-SNE, or None for all.
TSNE_SEEDS: list[int] | None = [410, 340, 214]

# Set to True to run legacy baselines (SimpleCNN, VGG, etc.) for comparison.
RUN_BASELINES = False
BASELINE_MODELS  = ["simple_cnn", "resnet18", "densenet121", "vgg_16"]


def main():
    project_root  = find_project_root()
    eval_seeds    = list(EVAL_SEED_TO_SNR.keys())

    # ── SparseNet: full evaluation (classification + OSR) at every SNR ───
    for ckpt_seed in CKPT_SEEDS:
        for ckpt_n in CKPT_N_PER_CLASS:
            ckpt_tag    = f"s{ckpt_seed}_n{ckpt_n}"
            all_results = []

            for eval_seed in eval_seeds:
                for eval_n in EVAL_N_PER_CLASS:
                    snr_label = f"{EVAL_SEED_TO_SNR[eval_seed]:+d} dB"
                    want_tsne = (TSNE_SEEDS is None
                                 or eval_seed in TSNE_SEEDS)

                    fig_dir = prepare_unique_file(
                        project_root / "reports" / "figures",
                        f"sparse_net_{ckpt_tag}",
                    ) if want_tsne else None

                    print(f"\n{'='*60}")
                    print(f"SparseNet eval | ckpt={ckpt_tag} | "
                          f"eval=seed{eval_seed}_n{eval_n} | SNR={snr_label}"
                          + (" | +diagnostics" if want_tsne else ""))

                    if want_tsne and fig_dir is not None:
                        result = evaluate_osr_model_with_diagnostics(
                            ckpt_seed=ckpt_seed,
                            ckpt_n_per_class=ckpt_n,
                            eval_seed=eval_seed,
                            eval_n_per_class=eval_n,
                            unk_n_per_class=UNK_N_PER_CLASS,
                            eval_spec_version=SPEC_VERSION,
                            project_root=project_root,
                            fig_dir=fig_dir,
                            batch_size=BATCH_SIZE,
                            snr_label=snr_label,
                            threshold=OSR_THRESHOLD,
                        )
                    else:
                        from python.src.eval import evaluate_osr_model
                        result = evaluate_osr_model(
                            ckpt_seed=ckpt_seed,
                            ckpt_n_per_class=ckpt_n,
                            eval_seed=eval_seed,
                            eval_n_per_class=eval_n,
                            unk_n_per_class=UNK_N_PER_CLASS,
                            eval_spec_version=SPEC_VERSION,
                            project_root=project_root,
                            batch_size=BATCH_SIZE,
                            threshold=OSR_THRESHOLD,
                        )

                    all_results.append(result)

            # ── SNR curve plot across all eval points ─────────────────
            if all_results:
                snr_fig_dir = prepare_unique_file(
                    project_root / "reports" / "figures",
                    f"snr_curve_{ckpt_tag}",
                )
                plot_snr_vs_accuracy(
                    results=all_results,
                    seed_to_snr=EVAL_SEED_TO_SNR,
                    out_dir=snr_fig_dir,
                    ckpt_tag=ckpt_tag,
                )
                print(f"\nSNR curve → {snr_fig_dir}")

    # ── Baselines: classification metrics only ────────────────────────────
    if RUN_BASELINES:
        for model_name in BASELINE_MODELS:
            for ckpt_seed in CKPT_SEEDS:
                for ckpt_n in CKPT_N_PER_CLASS:
                    for eval_seed in eval_seeds:
                        for eval_n in EVAL_N_PER_CLASS:
                            try:
                                evaluate_closed_set_model(
                                    model_name=model_name,
                                    ckpt_seed=ckpt_seed,
                                    ckpt_n_per_class=ckpt_n,
                                    eval_seed=eval_seed,
                                    eval_n_per_class=eval_n,
                                    eval_spec_version=SPEC_VERSION,
                                    project_root=project_root,
                                    batch_size=BATCH_SIZE,
                                )
                            except FileNotFoundError as e:
                                print(f"  [skip] {model_name}: {e}")


if __name__ == "__main__":
    main()