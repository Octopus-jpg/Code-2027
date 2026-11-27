#!/usr/bin/env python3
"""Generate threshold files for HTC hyperedges.

The script reads one `hyperedges.txt` file and generates three threshold files:
  - hyperedge_thresholds_uniform.txt
  - hyperedge_thresholds_exponential.txt
  - hyperedge_thresholds_mixed_three.txt

It also writes `hyperedge_thresholds.txt` as the default threshold file used by
the C++ loader. By default, that file is the mixed-three variant.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import List, Sequence


def _parse_hyperedge_count(header: str, path: Path) -> int:
    tokens = header.split()
    if len(tokens) != 1:
        raise ValueError(f"{path} header must be '# <hyperedge_number>'")
    try:
        value = int(tokens[0])
    except ValueError as exc:
        raise ValueError(f"invalid hyperedge count in {path}: {tokens[0]}") from exc
    if value < 0:
        raise ValueError(f"negative hyperedge count in {path}: {value}")
    return value


def _read_hyperedge_sizes(path: Path) -> List[int]:
    declared_count = None
    sizes: List[int] = []
    with path.open("r", encoding="utf-8") as fin:
        for lineno, raw in enumerate(fin, start=1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                if declared_count is None:
                    declared_count = _parse_hyperedge_count(line[1:].strip(), path)
                continue
            tokens = line.split()
            if len(tokens) < 2:
                raise ValueError(
                    f"{path}:{lineno} hyperedge must contain at least two nodes"
                )
            sizes.append(len(tokens))

    if declared_count is None:
        raise ValueError(f"{path} must start with '# <hyperedge_number>'")
    if declared_count != len(sizes):
        raise ValueError(
            f"{path} declared {declared_count} hyperedges, but found {len(sizes)} lines"
        )
    return sizes


def _threshold_from_ratio(size: int, rho: float) -> int:
    min_threshold = 2
    if size < 3:
        raise ValueError(f"hyperedge size must be at least 3, got {size}")
    upper = size - 1
    clamped_rho = max(0.0, min(1.0, rho))
    threshold = min_threshold + math.ceil(clamped_rho * (upper - min_threshold))
    return max(min_threshold, min(upper, threshold))


def _uniform_thresholds(sizes: Sequence[int], rng: random.Random) -> List[int]:
    return [rng.randint(2, size - 1) for size in sizes]


def _truncated_exponential_ratio(rng: random.Random, rate: float) -> float:
    if rate <= 0.0:
        raise ValueError("--exp-rate must be positive")
    u = rng.random()
    return -math.log(1.0 - u * (1.0 - math.exp(-rate))) / rate


def _exponential_thresholds(
    sizes: Sequence[int], rng: random.Random, rate: float
) -> List[int]:
    return [
        _threshold_from_ratio(size, 1.0 - _truncated_exponential_ratio(rng, rate))
        for size in sizes
    ]


def _mixed_three_thresholds(
    sizes: Sequence[int], rng: random.Random, ratios: Sequence[float]
) -> List[int]:
    if not ratios:
        raise ValueError("mixed-three ratios cannot be empty")
    return [_threshold_from_ratio(size, rng.choice(ratios)) for size in sizes]


def _write_thresholds(path: Path, thresholds: Sequence[int]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write(f"# {len(thresholds)}\n")
        for threshold in thresholds:
            fout.write(f"{threshold}\n")


def _parse_ratios(text: str) -> List[float]:
    ratios = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = float(token)
        except ValueError as exc:
            raise ValueError(f"invalid ratio: {token}") from exc
        if value <= 0.0 or value > 1.0:
            raise ValueError(f"ratio must be in (0,1], got {value}")
        ratios.append(value)
    if not ratios:
        raise ValueError("at least one ratio is required")
    return ratios


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate uniform, exponential, and mixed-three hyperedge thresholds."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Dataset directory containing hyperedges.txt.",
    )
    parser.add_argument(
        "--hyperedges",
        type=Path,
        default=None,
        help="Explicit hyperedges.txt path. Overrides --data-dir.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Base random seed. Each threshold mode uses a deterministic offset.",
    )
    parser.add_argument(
        "--exp-rate",
        type=float,
        default=3.0,
        help="Rate parameter for the reversed truncated exponential ratio distribution.",
    )
    parser.add_argument(
        "--mixed-ratios",
        type=str,
        default="0.3,0.5,0.7",
        help="Comma-separated ratios for mixed-three thresholds.",
    )
    parser.add_argument(
        "--default-mode",
        choices=["uniform", "exponential", "mixed-three"],
        default="mixed-three",
        help="Which generated variant is also written to hyperedge_thresholds.txt.",
    )
    args = parser.parse_args()

    if args.hyperedges is None and args.data_dir is None:
        parser.error("specify --data-dir or --hyperedges")
    hyperedges_path = args.hyperedges if args.hyperedges is not None else args.data_dir / "hyperedges.txt"
    output_dir = hyperedges_path.parent
    sizes = _read_hyperedge_sizes(hyperedges_path)
    ratios = _parse_ratios(args.mixed_ratios)

    uniform = _uniform_thresholds(sizes, random.Random(args.seed + 101))
    exponential = _exponential_thresholds(sizes, random.Random(args.seed + 202), args.exp_rate)
    mixed_three = _mixed_three_thresholds(sizes, random.Random(args.seed + 303), ratios)

    outputs = {
        "uniform": output_dir / "hyperedge_thresholds_uniform.txt",
        "exponential": output_dir / "hyperedge_thresholds_exponential.txt",
        "mixed-three": output_dir / "hyperedge_thresholds_mixed_three.txt",
    }
    threshold_sets = {
        "uniform": uniform,
        "exponential": exponential,
        "mixed-three": mixed_three,
    }

    for mode, path in outputs.items():
        _write_thresholds(path, threshold_sets[mode])

    default_path = output_dir / "hyperedge_thresholds.txt"
    _write_thresholds(default_path, threshold_sets[args.default_mode])

    print(f"hyperedges={hyperedges_path}")
    print(f"hyperedge_count={len(sizes)}")
    print(f"seed={args.seed}")
    print(f"exp_rate={args.exp_rate}")
    print(f"mixed_ratios={','.join(str(r) for r in ratios)}")
    print(f"uniform_file={outputs['uniform']}")
    print(f"exponential_file={outputs['exponential']}")
    print(f"mixed_three_file={outputs['mixed-three']}")
    print(f"default_mode={args.default_mode}")
    print(f"default_file={default_path}")


if __name__ == "__main__":
    main()
