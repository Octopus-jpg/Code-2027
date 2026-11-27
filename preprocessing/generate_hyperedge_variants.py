#!/usr/bin/env python3
"""Generate hyperedge-count variants for HTC datasets.

Each variant is written under:
  <data-root>/<dataset>/hyperedge_variants/<variant>/

The variant directory contains at least:
  - hyperedges.txt
  - hyperedge_thresholds_uniform.txt
  - hyperedge_thresholds_exponential.txt
  - hyperedge_thresholds_mixed_three.txt
  - hyperedge_thresholds.txt

Use the ordinary edge file from the dataset directory and the hyperedge and
threshold files from the selected variant directory.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence


DATASET_ALIASES = {
    "blogcatalog": "BlogCatalog",
    "BlogCatalog": "BlogCatalog",
    "flickr": "Flickr",
    "Flickr": "Flickr",
    "ciaodvd": "CiaoDVD",
    "CiaoDVD": "CiaoDVD",
    "github": "GitHub",
    "GitHub": "GitHub",
    "epinions": "Epinions",
    "Epinions": "Epinions",
    "yelp": "Yelp",
    "Yelp": "Yelp",
    "pokec": "pokec",
    "Pokec": "pokec",
}

DEFAULT_DATASETS = [
    "BlogCatalog",
    "Flickr",
    "CiaoDVD",
    "GitHub",
    "Epinions",
    "Yelp",
    "pokec",
]

SCRIPT_DIR = Path(__file__).resolve().parent
VARIANTS = ("base", "high", "xhigh")

BLOG_FLICKR_PARAMS = {
    "base": {"top_k": "30", "max_support": "100"},
    "high": {"top_k": "40", "max_support": "200"},
    "xhigh": {"top_k": "50", "max_support": "300"},
}

CIAODVD_PARAMS = {
    "base": {"min_rating": "4"},
    "high": {"min_rating": "3"},
    "xhigh": {"min_rating": "2"},
}

GITHUB_PARAMS = {
    "base": {"top_k": "15", "max_support": "500"},
    "high": {"top_k": "18", "max_support": "700"},
    "xhigh": {"top_k": "20", "max_support": "1000"},
}

EPINIONS_PARAMS = {
    "base": {"top_k": "30", "max_support": "100", "max_objects": "30"},
    "high": {"top_k": "40", "max_support": "200", "max_objects": "50"},
    "xhigh": {"top_k": "50", "max_support": "500", "max_objects": "80"},
}

YELP_PARAMS = {
    "base": {
        "top_k": "20",
        "min_support": "5",
        "max_support": "2000",
        "max_businesses": "100",
    },
    "high": {
        "top_k": "25",
        "min_support": "5",
        "max_support": "3000",
        "max_businesses": "100",
    },
    "xhigh": {
        "top_k": "30",
        "min_support": "5",
        "max_support": "4000",
        "max_businesses": "120",
    },
}

POKEC_PARAMS = {
    "base": {"top_k": "20", "min_support": "5", "max_support": "2000", "cap": "3"},
    "high": {"top_k": "30", "min_support": "5", "max_support": "3000", "cap": "5"},
    "xhigh": {"top_k": "40", "min_support": "5", "max_support": "5000", "cap": "8"},
}


def split_csv(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def resolve_repo_path(repo_root: Path, path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return repo_root / path


def normalize_dataset(name: str) -> str:
    if name == "all":
        raise ValueError("'all' must be expanded before normalize_dataset")
    try:
        return DATASET_ALIASES[name]
    except KeyError as exc:
        known = ", ".join(DEFAULT_DATASETS)
        raise ValueError(f"unknown dataset: {name}; known datasets: {known}") from exc


def normalize_datasets(text: str) -> List[str]:
    items = split_csv(text)
    if not items or items == ["all"]:
        return list(DEFAULT_DATASETS)
    datasets: List[str] = []
    for item in items:
        if item == "all":
            datasets.extend(DEFAULT_DATASETS)
        else:
            datasets.append(normalize_dataset(item))
    seen = set()
    out = []
    for dataset in datasets:
        if dataset not in seen:
            seen.add(dataset)
            out.append(dataset)
    return out


def normalize_variants(text: str) -> List[str]:
    variants = split_csv(text)
    if not variants:
        raise ValueError("--variants cannot be empty")
    for variant in variants:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant: {variant}; allowed: {sorted(VARIANTS)}")
    return variants


def cmd_to_text(cmd: Sequence[str]) -> str:
    return shlex.join(cmd)


def run_command(cmd: Sequence[str], repo_root: Path, dry_run: bool) -> None:
    print(cmd_to_text(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(list(cmd), cwd=str(repo_root), check=True)


def ensure_edge_link(src: Path, dst: Path, mode: str, dry_run: bool) -> None:
    if mode == "none":
        return
    if not src.exists():
        raise ValueError(f"edge source does not exist: {src}")
    if dst.exists() or dst.is_symlink():
        return
    print(f"[edge-link] {mode}: {dst} -> {src}", flush=True)
    if dry_run:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        rel_src = os.path.relpath(str(src), str(dst.parent))
        os.symlink(rel_src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"unknown edge link mode: {mode}")


def common_hyperedge_args() -> List[str]:
    return ["--min-hyperedge-size", "5", "--max-hyperedge-size", "25"]


def build_preprocess_command(
    python_bin: str,
    data_root: Path,
    dataset: str,
    variant: str,
    variant_dir: Path,
) -> List[str]:
    scripts = SCRIPT_DIR
    dataset_dir = data_root / dataset

    if dataset in ("BlogCatalog", "Flickr"):
        params = BLOG_FLICKR_PARAMS[variant]
        return [
            python_bin,
            str(scripts / "preprocess_blogcatalog.py"),
            "--adj-matrix",
            str(dataset_dir / "adj_matrix.npy"),
            "--attr-matrix",
            str(dataset_dir / "node_attr.npy"),
            "--output-dir",
            str(variant_dir),
            "--skip-edge-output",
            *common_hyperedge_args(),
            "--hyperedge-mode",
            "shared-attr-components",
            "--min-attr-support",
            "3",
            "--max-attr-support",
            params["max_support"],
            "--top-k-attrs-per-node",
            params["top_k"],
            "--shared-attr-combo-size",
            "3",
        ]

    if dataset == "CiaoDVD":
        params = CIAODVD_PARAMS[variant]
        return [
            python_bin,
            str(scripts / "preprocess_ciaodvd.py"),
            "--raw-dir",
            str(dataset_dir),
            "--output-dir",
            str(variant_dir),
            "--skip-edge-output",
            "--min-rating",
            params["min_rating"],
            *common_hyperedge_args(),
            "--progress-every",
            "200000",
        ]

    if dataset == "GitHub":
        params = GITHUB_PARAMS[variant]
        return [
            python_bin,
            str(scripts / "preprocess_github.py"),
            "--edges-csv",
            str(dataset_dir / "musae_git_edges.csv"),
            "--features-json",
            str(dataset_dir / "musae_git_features.json"),
            "--target-csv",
            str(dataset_dir / "musae_git_target.csv"),
            "--output-dir",
            str(variant_dir),
            "--skip-edge-output",
            *common_hyperedge_args(),
            "--min-feature-support",
            "3",
            "--max-feature-support",
            params["max_support"],
            "--top-k-features-per-node",
            params["top_k"],
            "--feature-combo-size",
            "3",
            "--disable-social-components",
            "--progress-every-nodes",
            "5000",
            "--progress-every-edges",
            "200000",
            "--progress-every-buckets",
            "50000",
        ]

    if dataset == "Epinions":
        params = EPINIONS_PARAMS[variant]
        return [
            python_bin,
            str(scripts / "preprocess_epinions.py"),
            "--raw-dir",
            str(dataset_dir / "epinions"),
            "--output-dir",
            str(variant_dir),
            "--skip-edge-output",
            "--min-rating",
            "5",
            "--max-objects-per-user",
            params["max_objects"],
            "--top-k-objects-per-user",
            params["top_k"],
            "--object-combo-size",
            "3",
            "--min-object-support",
            "3",
            "--max-object-support",
            params["max_support"],
            *common_hyperedge_args(),
            "--progress-every",
            "1000000",
        ]

    if dataset == "Yelp":
        params = YELP_PARAMS[variant]
        return [
            python_bin,
            str(scripts / "preprocess_yelp.py"),
            "--user-file",
            str(dataset_dir / "yelp_academic_dataset_user.json"),
            "--review-file",
            str(dataset_dir / "yelp_academic_dataset_review.json"),
            "--output-dir",
            str(variant_dir),
            "--reuse-existing-edges",
            "--hyperedge-mode",
            "business-combo",
            "--business-combo-size",
            "3",
            "--top-k-businesses-per-user",
            params["top_k"],
            "--min-business-support",
            params["min_support"],
            "--max-business-support",
            params["max_support"],
            "--min-stars",
            "4.0",
            "--max-businesses-per-user",
            params["max_businesses"],
            *common_hyperedge_args(),
            "--disable-friend-components",
            "--progress-every-users",
            "200000",
            "--progress-every-reviews",
            "1000000",
            "--progress-every-groups",
            "50000",
        ]

    if dataset == "pokec":
        params = POKEC_PARAMS[variant]
        return [
            python_bin,
            str(scripts / "preprocess_pokec.py"),
            "--raw-dir",
            str(dataset_dir),
            "--output-dir",
            str(variant_dir),
            "--mode",
            "hyperedges",
            "--reuse-node-map",
            "--node-map-file",
            str(dataset_dir / "pokec_node_map.tsv"),
            "--min-feature-support",
            params["min_support"],
            "--max-feature-support",
            params["max_support"],
            "--top-k-features-per-node",
            params["top_k"],
            "--feature-combo-size",
            "3",
            *common_hyperedge_args(),
            "--max-hyperedges-per-node",
            params["cap"],
            "--progress-every-profiles",
            "200000",
            "--progress-every-buckets",
            "50000",
        ]

    raise ValueError(f"unsupported dataset: {dataset}")


def threshold_command(
    python_bin: str,
    hyperedges: Path,
    seed: int,
    default_mode: str,
) -> List[str]:
    return [
        python_bin,
        str(SCRIPT_DIR / "generate_hyperedge_thresholds.py"),
        "--hyperedges",
        str(hyperedges),
        "--seed",
        str(seed),
        "--default-mode",
        default_mode,
    ]


def write_manifest(
    root: Path,
    rows: Sequence[Mapping[str, str]],
    dry_run: bool,
) -> None:
    if dry_run:
        return
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "hyperedge_variant_manifest.tsv"
    with manifest.open("w", encoding="utf-8") as fout:
        fout.write("dataset\tvariant\tvariant_dir\thyperedges_file\tcommand\n")
        for row in rows:
            fout.write(
                f"{row['dataset']}\t{row['variant']}\t{row['variant_dir']}\t"
                f"{row['hyperedges_file']}\t{row['command']}\n"
            )

    paths = [row["hyperedges_file"] for row in rows]
    (root / "hyperedge_variant_list.txt").write_text(
        "\n".join(paths) + "\n", encoding="utf-8"
    )
    (root / "hyperedge_variant_list.csv").write_text(
        ",".join(paths) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate hyperedge-count variants for selected HTC datasets."
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=",".join(DEFAULT_DATASETS),
        help="Comma-separated datasets or 'all'. Default: all supported datasets.",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default=",".join(VARIANTS),
        help="Comma-separated variants among base,high,xhigh.",
    )
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument(
        "--variant-root-name",
        type=str,
        default="hyperedge_variants",
        help="Subdirectory under each dataset directory for variants.",
    )
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--skip-thresholds",
        action="store_true",
        help="Only generate hyperedges, not threshold files.",
    )
    parser.add_argument("--threshold-seed", type=int, default=1)
    parser.add_argument(
        "--default-threshold-mode",
        choices=["uniform", "exponential", "mixed-three"],
        default="mixed-three",
    )
    parser.add_argument(
        "--edge-link-mode",
        choices=["symlink", "hardlink", "copy", "none"],
        default="symlink",
        help="How to provide edges.txt inside Yelp variant dirs.",
    )
    args = parser.parse_args()

    repo_root = SCRIPT_DIR.parent
    data_root = resolve_repo_path(repo_root, args.data_root)
    datasets = normalize_datasets(args.datasets)
    variants = normalize_variants(args.variants)

    manifest_rows: List[Dict[str, str]] = []
    for dataset in datasets:
        dataset_dir = data_root / dataset
        variant_root = dataset_dir / args.variant_root_name
        for variant in variants:
            variant_dir = variant_root / variant
            if not args.dry_run:
                variant_dir.mkdir(parents=True, exist_ok=True)

            if dataset == "Yelp":
                ensure_edge_link(
                    dataset_dir / "edges.txt",
                    variant_dir / "edges.txt",
                    args.edge_link_mode,
                    args.dry_run,
                )

            cmd = build_preprocess_command(
                args.python_bin,
                data_root,
                dataset,
                variant,
                variant_dir,
            )
            run_command(cmd, repo_root, args.dry_run)

            hyperedges = variant_dir / "hyperedges.txt"
            if not args.skip_thresholds:
                run_command(
                    threshold_command(
                        args.python_bin,
                        hyperedges,
                        args.threshold_seed,
                        args.default_threshold_mode,
                    ),
                    repo_root,
                    args.dry_run,
                )

            manifest_rows.append(
                {
                    "dataset": dataset,
                    "variant": variant,
                    "variant_dir": str(variant_dir),
                    "hyperedges_file": str(hyperedges),
                    "command": cmd_to_text(cmd),
                }
            )

    roots = {data_root / dataset / args.variant_root_name for dataset in datasets}
    for root in roots:
        dataset_rows = [
            row
            for row in manifest_rows
            if Path(row["variant_dir"]).parent == root
        ]
        write_manifest(root, dataset_rows, args.dry_run)

    if manifest_rows:
        print("\nGenerated variant CSV lists:", flush=True)
        for dataset in datasets:
            csv_path = data_root / dataset / args.variant_root_name / "hyperedge_variant_list.csv"
            print(f"{dataset}: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
