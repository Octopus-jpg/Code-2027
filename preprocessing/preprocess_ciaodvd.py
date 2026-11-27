#!/usr/bin/env python3
"""Preprocess CiaoDVD into HTC edges/hyperedges.

Construction:
  V: users appearing in trusts.txt or movie-ratings.txt.
  E: positive trust edges, directed trustee -> trustor.
  H: user groups by (movie_id, YYYY-MM) from movie-ratings.txt with rating >= min_rating.
     Keep hyperedges with min_hyperedge_size <= |h| <= max_hyperedge_size and deduplicate
     identical user sets.

Generated files:
  - edges.txt
  - hyperedges.txt
  - ciaodvd_node_map.tsv
  - hyperedge_movie_month_map.tsv
  - preprocess_ciaodvd_summary.txt
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Sequence, Set, Tuple


def _parse_date_month(date_text: str) -> str:
    if len(date_text) >= 7 and date_text[4] == "-":
        return date_text[:7]
    raise ValueError(f"invalid date format (expected YYYY-MM-DD): {date_text}")


def _read_nodes_from_movie_ratings(
    movie_ratings_file: Path,
    row_limit: int,
    progress_every: int,
) -> Tuple[Set[int], int, int]:
    nodes: Set[int] = set()
    rows = 0
    malformed = 0
    with movie_ratings_file.open("r", encoding="utf-8", errors="replace") as fin:
        for raw in fin:
            if row_limit > 0 and rows >= row_limit:
                break
            line = raw.strip()
            if not line:
                continue
            rows += 1
            parts = line.split(",")
            if len(parts) != 6:
                malformed += 1
                continue
            try:
                user_id = int(parts[0])
            except ValueError:
                malformed += 1
                continue
            nodes.add(user_id)
            if progress_every > 0 and rows % progress_every == 0:
                print(f"[movie pass0] rows={rows}, nodes={len(nodes)}")
    return nodes, rows, malformed


def _read_edges_and_trust_nodes(
    trusts_file: Path,
    row_limit: int,
    progress_every: int,
) -> Tuple[Set[int], Set[Tuple[int, int]], Dict[str, int]]:
    trust_nodes: Set[int] = set()
    directed_edges: Set[Tuple[int, int]] = set()
    rows = 0
    malformed = 0
    dropped_self = 0
    dropped_non_positive = 0

    with trusts_file.open("r", encoding="utf-8", errors="replace") as fin:
        for raw in fin:
            if row_limit > 0 and rows >= row_limit:
                break
            line = raw.strip()
            if not line:
                continue
            rows += 1
            parts = line.split(",")
            if len(parts) != 3:
                malformed += 1
                continue
            try:
                trustor = int(parts[0])
                trustee = int(parts[1])
                trust_value = int(parts[2])
            except ValueError:
                malformed += 1
                continue

            trust_nodes.add(trustor)
            trust_nodes.add(trustee)
            if trust_value != 1:
                dropped_non_positive += 1
                continue
            if trustor == trustee:
                dropped_self += 1
                continue
            # Influence direction follows trusted user -> trusting user.
            directed_edges.add((trustee, trustor))
            if progress_every > 0 and rows % progress_every == 0:
                print(
                    f"[trust] rows={rows}, trust_nodes={len(trust_nodes)}, "
                    f"directed_edges={len(directed_edges)}"
                )

    stats = {
        "trust_rows": rows,
        "trust_malformed_rows": malformed,
        "trust_dropped_self_loops": dropped_self,
        "trust_dropped_non_positive": dropped_non_positive,
    }
    return trust_nodes, directed_edges, stats


def _build_node_mapping(nodes: Iterable[int]) -> Tuple[List[int], Dict[int, int]]:
    original_ids = sorted(set(nodes))
    node_to_idx = {uid: idx for idx, uid in enumerate(original_ids)}
    return original_ids, node_to_idx


def _build_hyperedges(
    movie_ratings_file: Path,
    node_to_idx: Dict[int, int],
    min_rating: int,
    min_hyperedge_size: int,
    max_hyperedge_size: int,
    row_limit: int,
    progress_every: int,
) -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], Tuple[int, str]], Dict[str, int]]:
    buckets: DefaultDict[Tuple[int, str], Set[int]] = defaultdict(set)
    rows = 0
    malformed = 0
    dropped_low_rating = 0
    dropped_unknown_user = 0

    with movie_ratings_file.open("r", encoding="utf-8", errors="replace") as fin:
        for raw in fin:
            if row_limit > 0 and rows >= row_limit:
                break
            line = raw.strip()
            if not line:
                continue
            rows += 1
            parts = line.split(",")
            if len(parts) != 6:
                malformed += 1
                continue
            try:
                user_id = int(parts[0])
                movie_id = int(parts[1])
                rating = int(parts[4])
                month = _parse_date_month(parts[5])
            except ValueError:
                malformed += 1
                continue

            if rating < min_rating:
                dropped_low_rating += 1
                continue
            mapped = node_to_idx.get(user_id)
            if mapped is None:
                dropped_unknown_user += 1
                continue

            buckets[(movie_id, month)].add(mapped)
            if progress_every > 0 and rows % progress_every == 0:
                print(
                    f"[movie pass1] rows={rows}, buckets={len(buckets)}"
                )

    candidate_buckets = len(buckets)
    candidate_small = 0
    candidate_large = 0
    kept_before_dedup = 0
    duplicate_hyperedges_dropped = 0
    hyperedge_set: Set[Tuple[int, ...]] = set()
    first_origin: Dict[Tuple[int, ...], Tuple[int, str]] = {}

    for origin, members in buckets.items():
        hyperedge = tuple(sorted(members))
        size = len(hyperedge)
        if size < min_hyperedge_size:
            candidate_small += 1
            continue
        if size > max_hyperedge_size:
            candidate_large += 1
            continue
        kept_before_dedup += 1
        if hyperedge in hyperedge_set:
            duplicate_hyperedges_dropped += 1
            continue
        hyperedge_set.add(hyperedge)
        first_origin[hyperedge] = origin

    hyperedges = sorted(hyperedge_set)
    stats = {
        "movie_rows": rows,
        "movie_malformed_rows": malformed,
        "movie_dropped_low_rating": dropped_low_rating,
        "movie_dropped_unknown_user": dropped_unknown_user,
        "candidate_buckets": candidate_buckets,
        "candidate_buckets_small": candidate_small,
        "candidate_buckets_large": candidate_large,
        "kept_before_dedup": kept_before_dedup,
        "duplicate_hyperedges_dropped": duplicate_hyperedges_dropped,
        "hyperedge_count": len(hyperedges),
    }
    return hyperedges, first_origin, stats


def _summarize_hyperedges(num_nodes: int, hyperedges: Sequence[Tuple[int, ...]]) -> Dict[str, float]:
    if not hyperedges:
        return {
            "covered_nodes": 0,
            "coverage_ratio": 0.0,
            "hyperedge_memberships": 0,
            "avg_hyperedge_size": 0.0,
            "max_hyperedge_size_observed": 0,
            "max_incident_hyperedges_per_node": 0,
            "avg_incident_hyperedges_per_node": 0.0,
            "avg_incident_hyperedges_per_covered_node": 0.0,
        }
    incident = [0] * num_nodes
    sizes: List[int] = []
    for h in hyperedges:
        sizes.append(len(h))
        for u in h:
            incident[u] += 1
    covered = sum(1 for c in incident if c > 0)
    memberships = sum(sizes)
    total_incident = sum(incident)
    return {
        "covered_nodes": covered,
        "coverage_ratio": float(covered) / float(num_nodes) if num_nodes > 0 else 0.0,
        "hyperedge_memberships": memberships,
        "avg_hyperedge_size": float(memberships) / float(len(hyperedges)),
        "max_hyperedge_size_observed": max(sizes),
        "max_incident_hyperedges_per_node": max(incident),
        "avg_incident_hyperedges_per_node": float(total_incident) / float(num_nodes)
        if num_nodes > 0
        else 0.0,
        "avg_incident_hyperedges_per_covered_node": float(total_incident) / float(covered)
        if covered > 0
        else 0.0,
    }


def _write_edges(path: Path, num_nodes: int, edges: Sequence[Tuple[int, int]]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write(f"# {num_nodes} {len(edges)}\n")
        for u, v in edges:
            fout.write(f"{u} {v}\n")


def _write_hyperedges(path: Path, hyperedges: Sequence[Tuple[int, ...]]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write(f"# {len(hyperedges)}\n")
        for h in hyperedges:
            fout.write(" ".join(str(x) for x in h))
            fout.write("\n")


def _write_node_map(path: Path, original_ids: Sequence[int]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write("node_id\toriginal_user_id\n")
        for node_id, uid in enumerate(original_ids):
            fout.write(f"{node_id}\t{uid}\n")


def _write_hyperedge_origin(
    path: Path,
    hyperedges: Sequence[Tuple[int, ...]],
    origin_map: Dict[Tuple[int, ...], Tuple[int, str]],
) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write("hyperedge_index\tmovie_id\tyyyy_mm\thyperedge_size\n")
        for idx, h in enumerate(hyperedges):
            movie_id, month = origin_map[h]
            fout.write(f"{idx}\t{movie_id}\t{month}\t{len(h)}\n")


def _write_summary(path: Path, rows: Sequence[Tuple[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        for k, v in rows:
            fout.write(f"{k}={v}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess CiaoDVD into HTC edges/hyperedges."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/CiaoDVD"),
        help="Directory containing movie-ratings.txt and trusts.txt",
    )
    parser.add_argument(
        "--movie-ratings-file",
        type=Path,
        default=None,
        help="Override path to movie-ratings.txt",
    )
    parser.add_argument(
        "--trusts-file",
        type=Path,
        default=None,
        help="Override path to trusts.txt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/CiaoDVD"),
        help="Output directory",
    )
    parser.add_argument(
        "--skip-edge-output",
        action="store_true",
        help="Do not write edges.txt. Trust edges are still read for node mapping.",
    )
    parser.add_argument(
        "--min-rating",
        type=int,
        default=4,
        help="Keep movie ratings >= min_rating for hyperedge construction",
    )
    parser.add_argument(
        "--min-hyperedge-size",
        type=int,
        default=5,
        help="Minimum kept hyperedge size",
    )
    parser.add_argument(
        "--max-hyperedge-size",
        type=int,
        default=25,
        help="Maximum kept hyperedge size",
    )
    parser.add_argument(
        "--movie-row-limit",
        type=int,
        default=0,
        help="Debug row limit for movie-ratings.txt (0 means no limit)",
    )
    parser.add_argument(
        "--trust-row-limit",
        type=int,
        default=0,
        help="Debug row limit for trusts.txt (0 means no limit)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=200000,
        help="Progress print interval for large scans (0 disables)",
    )
    args = parser.parse_args()

    if args.min_rating < 1:
        raise ValueError("--min-rating must be >= 1")
    if args.min_hyperedge_size < 2:
        raise ValueError("--min-hyperedge-size must be >= 2")
    if args.max_hyperedge_size < args.min_hyperedge_size:
        raise ValueError("--max-hyperedge-size must be >= --min-hyperedge-size")

    movie_ratings_file = (
        args.movie_ratings_file
        if args.movie_ratings_file is not None
        else args.raw_dir / "movie-ratings.txt"
    )
    trusts_file = (
        args.trusts_file if args.trusts_file is not None else args.raw_dir / "trusts.txt"
    )
    if not movie_ratings_file.exists():
        raise ValueError(f"missing file: {movie_ratings_file}")
    if not trusts_file.exists():
        raise ValueError(f"missing file: {trusts_file}")

    movie_nodes, movie_rows0, movie_malformed0 = _read_nodes_from_movie_ratings(
        movie_ratings_file, args.movie_row_limit, args.progress_every
    )
    trust_nodes, directed_edges_raw, trust_stats = _read_edges_and_trust_nodes(
        trusts_file, args.trust_row_limit, args.progress_every
    )

    all_nodes = movie_nodes | trust_nodes
    original_ids, node_to_idx = _build_node_mapping(all_nodes)
    num_nodes = len(original_ids)

    edge_count = len(directed_edges_raw)
    mapped_edges: List[Tuple[int, int]] = []
    if not args.skip_edge_output:
        mapped_edges = sorted((node_to_idx[u], node_to_idx[v]) for (u, v) in directed_edges_raw)
    hyperedges, origin_map, movie_stats = _build_hyperedges(
        movie_ratings_file=movie_ratings_file,
        node_to_idx=node_to_idx,
        min_rating=args.min_rating,
        min_hyperedge_size=args.min_hyperedge_size,
        max_hyperedge_size=args.max_hyperedge_size,
        row_limit=args.movie_row_limit,
        progress_every=args.progress_every,
    )
    hyper_summary = _summarize_hyperedges(num_nodes, hyperedges)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    edges_out = args.output_dir / "edges.txt"
    hyperedges_out = args.output_dir / "hyperedges.txt"
    node_map_out = args.output_dir / "ciaodvd_node_map.tsv"
    hyper_origin_out = args.output_dir / "hyperedge_movie_month_map.tsv"
    summary_out = args.output_dir / "preprocess_ciaodvd_summary.txt"

    if not args.skip_edge_output:
        _write_edges(edges_out, num_nodes, mapped_edges)
    _write_hyperedges(hyperedges_out, hyperedges)
    _write_node_map(node_map_out, original_ids)
    _write_hyperedge_origin(hyper_origin_out, hyperedges, origin_map)

    summary_rows: List[Tuple[str, object]] = [
        ("dataset", "CiaoDVD"),
        ("movie_ratings_file", movie_ratings_file),
        ("trusts_file", trusts_file),
        ("output_edges", edges_out if not args.skip_edge_output else "skipped"),
        ("output_hyperedges", hyperedges_out),
        ("skip_edge_output", int(args.skip_edge_output)),
        ("output_node_map", node_map_out),
        ("output_hyperedge_origin", hyper_origin_out),
        ("num_nodes", num_nodes),
        ("movie_nodes", len(movie_nodes)),
        ("trust_nodes", len(trust_nodes)),
        ("movie_rows_pass0", movie_rows0),
        ("movie_malformed_rows_pass0", movie_malformed0),
        ("trust_rows", trust_stats["trust_rows"]),
        ("trust_malformed_rows", trust_stats["trust_malformed_rows"]),
        ("trust_dropped_self_loops", trust_stats["trust_dropped_self_loops"]),
        ("trust_dropped_non_positive", trust_stats["trust_dropped_non_positive"]),
        ("edge_count", edge_count),
        ("min_rating", args.min_rating),
        ("min_hyperedge_size", args.min_hyperedge_size),
        ("max_hyperedge_size", args.max_hyperedge_size),
        ("movie_rows_pass1", movie_stats["movie_rows"]),
        ("movie_malformed_rows_pass1", movie_stats["movie_malformed_rows"]),
        ("movie_dropped_low_rating", movie_stats["movie_dropped_low_rating"]),
        ("movie_dropped_unknown_user", movie_stats["movie_dropped_unknown_user"]),
        ("candidate_buckets", movie_stats["candidate_buckets"]),
        ("candidate_buckets_small", movie_stats["candidate_buckets_small"]),
        ("candidate_buckets_large", movie_stats["candidate_buckets_large"]),
        ("kept_before_dedup", movie_stats["kept_before_dedup"]),
        ("duplicate_hyperedges_dropped", movie_stats["duplicate_hyperedges_dropped"]),
        ("hyperedge_count", movie_stats["hyperedge_count"]),
        ("hyperedge_memberships", hyper_summary["hyperedge_memberships"]),
        ("avg_hyperedge_size", f"{hyper_summary['avg_hyperedge_size']:.6f}"),
        ("users_in_hyperedges", hyper_summary["covered_nodes"]),
        ("coverage_ratio", f"{hyper_summary['coverage_ratio']:.6f}"),
        (
            "avg_incident_hyperedges_per_node",
            f"{hyper_summary['avg_incident_hyperedges_per_node']:.6f}",
        ),
        (
            "avg_incident_hyperedges_per_covered_node",
            f"{hyper_summary['avg_incident_hyperedges_per_covered_node']:.6f}",
        ),
        ("max_incident_hyperedges_per_node", hyper_summary["max_incident_hyperedges_per_node"]),
        ("max_hyperedge_size_observed", hyper_summary["max_hyperedge_size_observed"]),
    ]
    _write_summary(summary_out, summary_rows)
    for k, v in summary_rows:
        print(f"{k}={v}")


if __name__ == "__main__":
    main()
