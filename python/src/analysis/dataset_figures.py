from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from ..dataio import load_artifact
from ..preprocessing import build_feature_tensor
from ..utils import prepare_unique_file

BLUE_II = {
    "dark":    "#081d58",
    "navy":    "#253494",
    "ocean":   "#1d91c0",
    "sky":     "#41b6c4",
    "electric":"#ffffd9",
    "gray":    "#2c2c2c",
}


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Individual plot functions (all unchanged except internal usage of x_feat)
# ─────────────────────────────────────────────────────────────────────────────

def plot_time_domain_features(x_raw, y, out_dir: Path) -> None:
    _ensure_dir(out_dir / "time_domain_plots")
    y = np.asarray(y).reshape(-1)
    sns.set_theme(style="whitegrid")

    for c in sorted(np.unique(y)):
        idxs = np.where(y == c)[0]
        if len(idxs) == 0:
            continue
        sig = x_raw[:, idxs[0]]
        if np.iscomplexobj(sig):
            sig = np.abs(sig)

        plt.figure(figsize=(12, 4))
        plt.plot(sig, linewidth=0.8, color=BLUE_II["navy"])
        plt.title(f"Class {c} — time domain",
                  color=BLUE_II["dark"], fontweight="bold")
        plt.xlim(0, len(sig))
        plt.xlabel("Sample index")
        plt.ylabel("Amplitude")
        plt.tight_layout()
        safe_save_path = prepare_unique_file(out_dir / "time_domain_plots", f"class_{c}_time_domain.png")
        plt.savefig(safe_save_path, dpi=300)
        plt.close()


def plot_stft_features(x_feat: np.ndarray, y: np.ndarray, out_dir: Path) -> None:
    _ensure_dir(out_dir / "stft_plots")
    y = np.asarray(y).reshape(-1)

    with plt.style.context("seaborn-v0_8-white"):
        plt.rcParams.update({"font.size": 10, "axes.titlesize": 13})
        for c in sorted(np.unique(y)):
            idxs = np.where(y == c)[0]
            if len(idxs) == 0:
                continue
            spec = x_feat[idxs[0], 0]
            vmin, vmax = np.percentile(spec, [5, 99.9])

            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(spec, aspect="auto", origin="lower",
                           cmap="viridis", vmin=vmin, vmax=vmax,
                           interpolation="bicubic")
            ax.set_xlabel("Time bin")
            ax.set_ylabel("Frequency bin")
            ax.set_title(f"Class {c} — STFT log1p magnitude",
                         color=BLUE_II["dark"], fontweight="bold", pad=14)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label("log1p(|STFT|)", rotation=270, labelpad=18, fontsize=10)
            sns.despine(ax=ax, trim=True)
            plt.tight_layout()
            safe_save_path = prepare_unique_file(out_dir/ "stft_plots", f"class_{c}_stft.png")
            plt.savefig(safe_save_path, dpi=300, bbox_inches="tight")
            plt.close(fig)


def plot_feature_energy(x_feat: np.ndarray, y: np.ndarray, out_dir: Path) -> None:
    y   = np.asarray(y).reshape(-1)
    mag = x_feat[:, 0]
    energy = (mag.reshape(mag.shape[0], -1) ** 2).sum(axis=1)

    df = pd.DataFrame({
        "Energy": energy,
        "Class":  [f"Class {int(c)}" for c in y],
    })
    sns.set_theme(style="white", rc={"axes.facecolor": (0, 0, 0, 0)})
    pal = sns.color_palette("Blues_r", 14)[:10]
    g   = sns.FacetGrid(df, row="Class", hue="Class",
                        aspect=10, height=0.8, palette=pal)
    g.map(sns.kdeplot, "Energy", bw_adjust=0.5,
          clip_on=False, fill=True, alpha=0.8, linewidth=1.5)
    g.map(sns.kdeplot, "Energy", clip_on=False,
          color="w", lw=2, bw_adjust=0.5)

    def _label(x, color, label):
        plt.gca().text(0, 0.2, label, fontweight="bold",
                       color=BLUE_II["dark"], ha="left", va="center",
                       transform=plt.gca().transAxes)
    g.map(_label, "Energy")
    g.figure.subplots_adjust(hspace=-0.4)
    g.set_titles("")
    g.set(yticks=[], ylabel="")
    g.despine(bottom=True, left=True)
    plt.suptitle("Feature energy distribution by class",
                 y=0.98, color=BLUE_II["dark"], fontweight="bold")
    safe_save_path = prepare_unique_file(out_dir, "feature_energy_distribution.png")
    plt.savefig(safe_save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_feature_mean_spectrum(x_feat: np.ndarray, y: np.ndarray,
                               out_dir: Path) -> None:
    y = np.asarray(y).reshape(-1)
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 5))
    palette = sns.color_palette("mako", len(np.unique(y)))
    for i, c in enumerate(np.unique(y)):
        mean_spec = x_feat[y == c, 0].mean(axis=(0, 2))
        plt.plot(mean_spec, label=f"Class {c}",
                 color=palette[i], linewidth=1.5)
    plt.xlabel("Frequency bin")
    plt.ylabel("Mean log-magnitude")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", frameon=False)
    plt.title("Mean spectral signature",
              color=BLUE_II["dark"], fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "mean_spectrum.png", dpi=300)
    plt.close()


def plot_tsne_embedding(x_feat: np.ndarray, y: np.ndarray,
                        out_dir: Path) -> None:
    y      = np.asarray(y).reshape(-1)
    x_flat = x_feat.reshape(x_feat.shape[0], -1)
    emb    = TSNE(n_components=2, perplexity=30,
                  learning_rate="auto", init="pca",
                  random_state=42).fit_transform(x_flat)

    sns.set_theme(style="white")
    plt.figure(figsize=(8, 8))
    palette = sns.color_palette("tab10", len(np.unique(y)))
    for i, c in enumerate(np.unique(y)):
        idx = y == c
        plt.scatter(emb[idx, 0], emb[idx, 1], s=15, alpha=0.7,
                    color=palette[i], label=f"Class {c}", edgecolors="none")
    plt.legend(markerscale=2, bbox_to_anchor=(1.05, 1),
               loc="upper left", frameon=False)
    plt.title("t-SNE — STFT features",
              color=BLUE_II["dark"], fontweight="bold")
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    sns.despine()
    plt.tight_layout()
    plt.savefig(out_dir / "tsne_embedding.png", dpi=300)
    plt.close()


def plot_class_distribution(y, out_dir: Path) -> None:
    y = np.asarray(y).reshape(-1)
    classes, counts = np.unique(y, return_counts=True)
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 4))
    sns.barplot(x=classes, y=counts, hue=classes,
                palette="Blues_d", legend=False)
    plt.xlabel("Class ID")
    plt.ylabel("Samples")
    plt.title("Class distribution", color=BLUE_II["dark"], fontweight="bold")
    sns.despine()
    plt.savefig(out_dir / "class_distribution.png", dpi=300)
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset_figures(
        seed:         int,
        n_per_class:  int,
        project_root: Path,
        spec_version: str = "v2",
) -> None:
    dataset_dir = project_root / "artifacts" / "datasets"
    fig_dir     = (project_root / "reports" / "figures"
                   / f"dataset_seed{seed}_n{n_per_class}_{spec_version}")
    fig_unk_dir = (project_root / "reports" / "figures"
                   / f"unknown_seed{seed}_n{n_per_class}_{spec_version}")

    _ensure_dir(fig_dir)
    _ensure_dir(fig_unk_dir)

    train_file = (dataset_dir / "impaired"
                  / f"impaired_dataset_{spec_version}_seed{seed}_n{n_per_class}_train.mat")
    unk_file   = (dataset_dir / "unknown"
                  / f"unknown_dataset_{spec_version}_seed{seed}_n{n_per_class}.mat")

    train_art = load_artifact(train_file, load_params=False)
    unk_art   = load_artifact(unk_file,   load_params=False)

    # raw signals for time-domain plots
    x_raw = train_art.X
    x_unk = unk_art.X
    y_raw = np.asarray(train_art.y).reshape(-1)
    y_unk = np.asarray(unk_art.y).reshape(-1)

    # build_feature_tensor now returns (x_stft, x_iq, y) — 3 tensors
    x_stft_t, _, y_t = build_feature_tensor(train_art)
    x_stft_u, _, y_u = build_feature_tensor(unk_art)

    x_feat   = x_stft_t[:, :1].numpy()   # log-mag channel only for vis
    x_ufeat  = x_stft_u[:, :1].numpy()
    y_feat   = y_t.numpy().reshape(-1)
    y_ufeat  = y_u.numpy().reshape(-1)

    print("Time-domain plots …")
    plot_time_domain_features(x_raw, y_raw, fig_dir)
    plot_time_domain_features(x_unk, y_unk, fig_unk_dir)

    print("STFT plots …")
    plot_stft_features(x_feat,  y_feat,  fig_dir)
    plot_stft_features(x_ufeat, y_ufeat, fig_unk_dir)

    print("Class distribution …")
    plot_class_distribution(y_raw, fig_dir)
    plot_class_distribution(y_unk, fig_unk_dir)

    print("Feature energy …")
    plot_feature_energy(x_feat,  y_feat,  fig_dir)
    plot_feature_energy(x_ufeat, y_ufeat, fig_unk_dir)

    print("Mean spectrum …")
    plot_feature_mean_spectrum(x_feat,  y_feat,  fig_dir)
    plot_feature_mean_spectrum(x_ufeat, y_ufeat, fig_unk_dir)

    print("t-SNE …")
    plot_tsne_embedding(x_feat,  y_feat,  fig_dir)
    plot_tsne_embedding(x_ufeat, y_ufeat, fig_unk_dir)

    print(f"\nDataset figures → {fig_dir}")
    print(f"Unknown figures → {fig_unk_dir}")