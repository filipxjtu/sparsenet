from __future__ import annotations

from pathlib import Path

from python.src.analysis import generate_dataset_figures


def find_project_root() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "artifacts").exists():
            return p
    raise RuntimeError("Project root not found.")


def main():
    project_root  = find_project_root()
    spec_version  = "v2"
    seeds         = [340]
    n_per_class_list = [500]

    for seed in seeds:
        for n in n_per_class_list:
            generate_dataset_figures(
                seed=seed,
                n_per_class=n,
                project_root=project_root,
                spec_version=spec_version,
            )


if __name__ == "__main__":
    main()