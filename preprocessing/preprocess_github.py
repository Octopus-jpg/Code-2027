#!/usr/bin/env python3
"""Preprocess MUSAE GitHub dataset into HTC edge/hyperedge inputs.

Construction:
  V: GitHub developers (node ids from musae_git_target.csv).
  E: mutual follower graph from musae_git_edges.csv, converted to sorted
     bidirected edges (u->v and v->u).
  H: shared anonymous-feature combos among users.
     - Read per-user anonymous feature ids from musae_git_features.json.
     - Keep features with support in [min_feature_support, max_feature_support].
     - Keep each user's top-k features by IDF.
     - Enumerate feature combos (size = feature_combo_size) as buckets.
     - Split each bucket by connected components on the ordinary graph
       (unless disabled), then keep component sizes in
       [min_hyperedge_size, max_hyperedge_size].
     - Deduplicate identical node sets.

Generated files:
  - edges.txt
  - hyperedges.txt
  - hyperedge_combo_map.tsv
  - preprocess_github_summary.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict, deque
from itertools import combinations
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Sequence, Set, Tuple


def _read_target_nodes(target_csv: Path) -> Tuple[List[int], Dict[int, int]]:
    node_ids: List[int] = []
    with target_csv.open("r", encoding="utf-8", newline="") as fin:
        reader = csv.DictReader(fin)
        if "id" not in (reader.fieldnames or []):
            raise ValueError(f"{target_csv} missing 'id' column")
        for row in reader:
            node_id = int(row["id"])
            node_ids.append(node_id)

    if not node_ids:
        raise ValueError(f"no node ids in {target_csv}")
    uniq = sorted(set(node_ids))
    if uniq[0] != 0 or uniq[-1] != len(uniq) - 1:
        raise ValueError(
            "target node ids must be contiguous 0-based range; "
            f"got min={uniq[0]}, max={uniq[-1]}, count={len(uniq)}"
        )
    node_to_idx = {node_id: node_id for node_id in uniq}
    return uniq, node_to_idx


def _read_features(
    features_json: Path,
    num_nodes: int,
    progress_every_nodes: int,
) -> Tuple[List[List[int]], Dict[str, int]]:
    raw = json.loads(features_json.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{features_json} must be a JSON object: node_id -> [feature_id]")

    node_features: List[List[int]] = [[] for _ in range(num_nodes)]
    duplicate_feature_entries = 0
    invalid_node_ids = 0
    invalid_feature_ids = 0
    max_feature_id = -1
    total_feature_entries = 0

    for k, v in raw.items():
        node_id = int(k)
        if node_id < 0 or node_id >= num_nodes:
            invalid_node_ids += 1
            continue
        if not isinstance(v, list):
            raise ValueError(f"feature list for node {node_id} must be list")
        seen: Set[int] = set()
        keep: List[int] = []
        for feat in v:
            feature_id = int(feat)
            if feature_id < 0:
                invalid_feature_ids += 1
                continue
            total_feature_entries += 1
            if feature_id in seen:
                duplicate_feature_entries += 1
                continue
            seen.add(feature_id)
            keep.append(feature_id)
            if feature_id > max_feature_id:
                max_feature_id = feature_id
        node_features[node_id] = keep
        if progress_every_nodes > 0 and (node_id + 1) % progress_every_nodes == 0:
            print(f"[features] parsed_nodes={node_id + 1}/{num_nodes}")

    missing_nodes = sum(1 for feats in node_features if not feats)
    stats = {
        "total_feature_entries": total_feature_entries,
        "duplicate_feature_entries": duplicate_feature_entries,
        "invalid_node_ids_in_features": invalid_node_ids,
        "invalid_feature_ids": invalid_feature_ids,
        "max_feature_id": max_feature_id,
        "nodes_without_features": missing_nodes,
    }
    return node_features, stats


def _read_undirected_edges(
    edges_csv: Path,
    num_nodes: int,
    progress_every_edges: int,
) -> Tuple[List[Tuple[int, int]], Dict[str, int]]:
    undirected: Set[Tuple[int, int]] = set()
    total_rows = 0
    dropped_self_loops = 0
    invalid_node_ids = 0

    with edges_csv.open("r", encoding="utf-8", newline="") as fin:
        reader = csv.DictReader(fin)
        expected = {"id_1", "id_2"}
        if reader.fieldnames is None or not expected.issubset(set(reader.fieldnames)):
            raise ValueError(f"{edges_csv} missing required columns: {sorted(expected)}")
        for row in reader:
            total_rows += 1
            u = int(row["id_1"])
            v = int(row["id_2"])
            if u < 0 or v < 0 or u >= num_nodes or v >= num_nodes:
                invalid_node_ids += 1
                continue
            if u == v:
                dropped_self_loops += 1
                continue
            a, b = (u, v) if u < v else (v, u)
            undirected.add((a, b))
            if progress_every_edges > 0 and total_rows % progress_every_edges == 0:
                print(
                    f"[edges] scanned={total_rows}, undirected_pairs={len(undirected)}"
                )

    undirected_sorted = sorted(undirected)
    stats = {
        "raw_edge_rows": total_rows,
        "undirected_pairs": len(undirected_sorted),
        "invalid_edge_rows": invalid_node_ids,
        "self_loops_dropped": dropped_self_loops,
    }
    return undirected_sorted, stats


def _to_directed_edges(undirected: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    directed: List[Tuple[int, int]] = []
    for u, v in undirected:
        directed.append((u, v))
        directed.append((v, u))
    directed.sort()
    return directed


def _build_undirected_adjacency(
    num_nodes: int, undirected: Iterable[Tuple[int, int]]
) -> List[Set[int]]:
    adjacency: List[Set[int]] = [set() for _ in range(num_nodes)]
    for u, v in undirected:
        adjacency[u].add(v)
        adjacency[v].add(u)
    return adjacency


def _build_combo_hyperedges(
    node_features: Sequence[Sequence[int]],
    adjacency: Sequence[Set[int]],
    min_hyperedge_size: int,
    max_hyperedge_size: int,
    min_feature_support: int,
    max_feature_support: int,
    top_k_features_per_node: int,
    feature_combo_size: int,
    disable_social_components: bool,
    progress_every_buckets: int,
) -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], Tuple[int, ...]], Dict[str, int]]:
    if feature_combo_size <= 0:
        raise ValueError("feature_combo_size must be positive")
    if top_k_features_per_node <= 0:
        raise ValueError("top_k_features_per_node must be positive")
    if feature_combo_size > top_k_features_per_node:
        raise ValueError("feature_combo_size cannot exceed top_k_features_per_node")
    if min_feature_support <= 0:
        raise ValueError("min_feature_support must be positive")
    if max_feature_support < min_feature_support:
        raise ValueError("max_feature_support must be >= min_feature_support")

    feature_support: Dict[int, int] = {}
    total_feature_memberships = 0
    for feats in node_features:
        total_feature_memberships += len(feats)
        for feat in feats:
            feature_support[feat] = feature_support.get(feat, 0) + 1

    valid_feature_count = 0
    for support in feature_support.values():
        if min_feature_support <= support <= max_feature_support:
            valid_feature_count += 1

    num_nodes = len(node_features)
    feature_idf: Dict[int, float] = {}
    for feat, support in feature_support.items():
        feature_idf[feat] = math.log(float(num_nodes + 1) / float(support + 1))

    buckets: DefaultDict[Tuple[int, ...], List[int]] = defaultdict(list)
    nodes_with_enough_top_features = 0
    total_top_features_retained = 0
    candidate_combo_assignments = 0

    for node_id, feats in enumerate(node_features):
        filtered = [
            feat
            for feat in feats
            if min_feature_support <= feature_support[feat] <= max_feature_support
        ]
        if not filtered:
            continue
        filtered.sort(key=lambda feat: (-feature_idf[feat], feat))
        top_features = sorted(filtered[:top_k_features_per_node])
        total_top_features_retained += len(top_features)
        if len(top_features) < feature_combo_size:
            continue
        nodes_with_enough_top_features += 1
        for combo in combinations(top_features, feature_combo_size):
            buckets[combo].append(node_id)
            candidate_combo_assignments += 1

    candidate_buckets = len(buckets)
    candidate_buckets_small = 0
    components_seen = 0
    components_kept_before_dedup = 0
    components_dropped_small = 0
    components_dropped_large = 0
    duplicate_hyperedges_dropped = 0

    hyperedge_set: Set[Tuple[int, ...]] = set()
    hyperedge_first_combo: Dict[Tuple[int, ...], Tuple[int, ...]] = {}

    for idx, (combo, nodes) in enumerate(buckets.items(), start=1):
        bucket_nodes = sorted(set(nodes))
        if len(bucket_nodes) < min_hyperedge_size:
            candidate_buckets_small += 1
            if progress_every_buckets > 0 and idx % progress_every_buckets == 0:
                print(
                    f"[combo] buckets={idx}/{candidate_buckets}, "
                    f"hyperedges={len(hyperedge_set)}"
                )
            continue

        if disable_social_components:
            component_lists = [bucket_nodes]
        else:
            bucket_set = set(bucket_nodes)
            visited: Set[int] = set()
            component_lists: List[List[int]] = []
            for start in bucket_nodes:
                if start in visited:
                    continue
                queue = deque([start])
                visited.add(start)
                component: List[int] = []
                while queue:
                    node = queue.popleft()
                    component.append(node)
                    for nbr in adjacency[node]:
                        if nbr not in bucket_set or nbr in visited:
                            continue
                        visited.add(nbr)
                        queue.append(nbr)
                component_lists.append(component)

        for component in component_lists:
            components_seen += 1
            component_tuple = tuple(sorted(component))
            size = len(component_tuple)
            if size < min_hyperedge_size:
                components_dropped_small += 1
                continue
            if size > max_hyperedge_size:
                components_dropped_large += 1
                continue

            components_kept_before_dedup += 1
            if component_tuple in hyperedge_set:
                duplicate_hyperedges_dropped += 1
                continue
            hyperedge_set.add(component_tuple)
            hyperedge_first_combo[component_tuple] = combo

        if progress_every_buckets > 0 and idx % progress_every_buckets == 0:
            print(
                f"[combo] buckets={idx}/{candidate_buckets}, "
                f"hyperedges={len(hyperedge_set)}"
            )

    hyperedges = sorted(hyperedge_set)
    stats = {
        "feature_count": len(feature_support),
        "valid_feature_count": valid_feature_count,
        "total_feature_memberships": total_feature_memberships,
        "nodes_with_enough_top_features": nodes_with_enough_top_features,
        "total_top_features_retained": total_top_features_retained,
        "candidate_combo_assignments": candidate_combo_assignments,
        "candidate_buckets": candidate_buckets,
        "candidate_buckets_small": candidate_buckets_small,
        "components_seen": components_seen,
        "components_kept_before_dedup": components_kept_before_dedup,
        "components_dropped_small": components_dropped_small,
        "components_dropped_large": components_dropped_large,
        "duplicate_hyperedges_dropped": duplicate_hyperedges_dropped,
        "hyperedges_written": len(hyperedges),
    }
    return hyperedges, hyperedge_first_combo, stats


def _summarize_hyperedges(
    num_nodes: int, hyperedges: Sequence[Tuple[int, ...]]
) -> Dict[str, float]:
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

    incident_counts = [0] * num_nodes
    sizes: List[int] = []
    for h in hyperedges:
        sizes.append(len(h))
        for node in h:
            incident_counts[node] += 1

    covered_nodes = sum(1 for c in incident_counts if c > 0)
    memberships = sum(sizes)
    total_incidents = sum(incident_counts)
    return {
        "covered_nodes": covered_nodes,
        "coverage_ratio": float(covered_nodes) / float(num_nodes) if num_nodes > 0 else 0.0,
        "hyperedge_memberships": memberships,
        "avg_hyperedge_size": float(memberships) / float(len(hyperedges)),
        "max_hyperedge_size_observed": max(sizes),
        "max_incident_hyperedges_per_node": max(incident_counts),
        "avg_incident_hyperedges_per_node": float(total_incidents) / float(num_nodes)
        if num_nodes > 0
        else 0.0,
        "avg_incident_hyperedges_per_covered_node": float(total_incidents) / float(covered_nodes)
        if covered_nodes > 0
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
            fout.write(" ".join(str(v) for v in h))
            fout.write("\n")


def _write_combo_map(
    path: Path,
    hyperedges: Sequence[Tuple[int, ...]],
    hyperedge_first_combo: Dict[Tuple[int, ...], Tuple[int, ...]],
) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write("hyperedge_index\tfeature_combo\thyperedge_size\n")
        for idx, hyperedge in enumerate(hyperedges):
            combo = hyperedge_first_combo.get(hyperedge, ())
            combo_text = ",".join(str(x) for x in combo)
            fout.write(f"{idx}\t{combo_text}\t{len(hyperedge)}\n")


def _write_summary(path: Path, rows: Sequence[Tuple[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        for k, v in rows:
            fout.write(f"{k}={v}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess MUSAE GitHub dataset into HTC inputs."
    )
    parser.add_argument(
        "--edges-csv",
        type=Path,
        default=Path("data/GitHub/musae_git_edges.csv"),
        help="Path to musae_git_edges.csv",
    )
    parser.add_argument(
        "--features-json",
        type=Path,
        default=Path("data/GitHub/musae_git_features.json"),
        help="Path to musae_git_features.json",
    )
    parser.add_argument(
        "--target-csv",
        type=Path,
        default=Path("data/GitHub/musae_git_target.csv"),
        help="Path to musae_git_target.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/GitHub"),
        help="Output directory",
    )
    parser.add_argument(
        "--skip-edge-output",
        action="store_true",
        help="Do not write edges.txt. Edges are only read if social components require them.",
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
        "--min-feature-support",
        type=int,
        default=3,
        help="Minimum feature support to keep feature in combo building",
    )
    parser.add_argument(
        "--max-feature-support",
        type=int,
        default=100,
        help="Maximum feature support to keep feature in combo building",
    )
    parser.add_argument(
        "--top-k-features-per-node",
        type=int,
        default=10,
        help="Top-K features kept by IDF per node before combo enumeration",
    )
    parser.add_argument(
        "--feature-combo-size",
        type=int,
        default=3,
        help="Shared feature combo size",
    )
    parser.add_argument(
        "--disable-social-components",
        action="store_true",
        help="Disable connected-component split inside each combo bucket",
    )
    parser.add_argument(
        "--progress-every-nodes",
        type=int,
        default=5000,
        help="Progress interval while scanning node features (0 disables)",
    )
    parser.add_argument(
        "--progress-every-edges",
        type=int,
        default=200000,
        help="Progress interval while scanning edges (0 disables)",
    )
    parser.add_argument(
        "--progress-every-buckets",
        type=int,
        default=50000,
        help="Progress interval while scanning combo buckets (0 disables)",
    )
    args = parser.parse_args()

    if args.min_hyperedge_size < 2:
        raise ValueError("--min-hyperedge-size must be >= 2")
    if args.max_hyperedge_size < args.min_hyperedge_size:
        raise ValueError("--max-hyperedge-size must be >= --min-hyperedge-size")
    if args.min_feature_support <= 0:
        raise ValueError("--min-feature-support must be positive")
    if args.max_feature_support < args.min_feature_support:
        raise ValueError("--max-feature-support must be >= --min-feature-support")
    if args.top_k_features_per_node <= 0:
        raise ValueError("--top-k-features-per-node must be positive")
    if args.feature_combo_size <= 0:
        raise ValueError("--feature-combo-size must be positive")
    if args.feature_combo_size > args.top_k_features_per_node:
        raise ValueError("--feature-combo-size must be <= --top-k-features-per-node")

    node_ids, _ = _read_target_nodes(args.target_csv)
    num_nodes = len(node_ids)
    node_features, feature_stats = _read_features(
        args.features_json, num_nodes, args.progress_every_nodes
    )
    need_edges = (not args.skip_edge_output) or (not args.disable_social_components)
    directed_edge_count = -1
    edge_stats = {
        "raw_edge_rows": -1,
        "undirected_pairs": -1,
        "invalid_edge_rows": -1,
        "self_loops_dropped": -1,
    }
    adjacency: List[Set[int]] = []
    directed_edges: List[Tuple[int, int]] = []
    if need_edges:
        undirected_edges, edge_stats = _read_undirected_edges(
            args.edges_csv, num_nodes, args.progress_every_edges
        )
        directed_edge_count = len(undirected_edges) * 2
        if not args.skip_edge_output:
            directed_edges = _to_directed_edges(undirected_edges)
        if not args.disable_social_components:
            adjacency = _build_undirected_adjacency(num_nodes, undirected_edges)

    hyperedges, first_combo, combo_stats = _build_combo_hyperedges(
        node_features=node_features,
        adjacency=adjacency,
        min_hyperedge_size=args.min_hyperedge_size,
        max_hyperedge_size=args.max_hyperedge_size,
        min_feature_support=args.min_feature_support,
        max_feature_support=args.max_feature_support,
        top_k_features_per_node=args.top_k_features_per_node,
        feature_combo_size=args.feature_combo_size,
        disable_social_components=args.disable_social_components,
        progress_every_buckets=args.progress_every_buckets,
    )
    hyper_stats = _summarize_hyperedges(num_nodes, hyperedges)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    edges_out = args.output_dir / "edges.txt"
    hyperedges_out = args.output_dir / "hyperedges.txt"
    combo_map_out = args.output_dir / "hyperedge_combo_map.tsv"
    summary_out = args.output_dir / "preprocess_github_summary.txt"

    if not args.skip_edge_output:
        _write_edges(edges_out, num_nodes, directed_edges)
    _write_hyperedges(hyperedges_out, hyperedges)
    _write_combo_map(combo_map_out, hyperedges, first_combo)

    summary_rows: List[Tuple[str, object]] = [
        ("dataset", "GitHub-MUSAE"),
        ("target_csv", args.target_csv),
        ("edges_csv", args.edges_csv),
        ("features_json", args.features_json),
        ("output_edges", edges_out if not args.skip_edge_output else "skipped"),
        ("output_hyperedges", hyperedges_out),
        ("output_hyperedge_combo_map", combo_map_out),
        ("skip_edge_output", int(args.skip_edge_output)),
        ("num_nodes", num_nodes),
        ("directed_edge_count", directed_edge_count),
        ("undirected_pair_count", edge_stats["undirected_pairs"]),
        ("raw_edge_rows", edge_stats["raw_edge_rows"]),
        ("invalid_edge_rows", edge_stats["invalid_edge_rows"]),
        ("self_loops_dropped", edge_stats["self_loops_dropped"]),
        ("min_hyperedge_size", args.min_hyperedge_size),
        ("max_hyperedge_size", args.max_hyperedge_size),
        ("min_feature_support", args.min_feature_support),
        ("max_feature_support", args.max_feature_support),
        ("top_k_features_per_node", args.top_k_features_per_node),
        ("feature_combo_size", args.feature_combo_size),
        ("disable_social_components", int(args.disable_social_components)),
        ("total_feature_entries", feature_stats["total_feature_entries"]),
        ("duplicate_feature_entries", feature_stats["duplicate_feature_entries"]),
        ("invalid_node_ids_in_features", feature_stats["invalid_node_ids_in_features"]),
        ("invalid_feature_ids", feature_stats["invalid_feature_ids"]),
        ("feature_count", combo_stats["feature_count"]),
        ("valid_feature_count", combo_stats["valid_feature_count"]),
        ("nodes_without_features", feature_stats["nodes_without_features"]),
        ("total_feature_memberships", combo_stats["total_feature_memberships"]),
        ("nodes_with_enough_top_features", combo_stats["nodes_with_enough_top_features"]),
        ("total_top_features_retained", combo_stats["total_top_features_retained"]),
        ("candidate_combo_assignments", combo_stats["candidate_combo_assignments"]),
        ("candidate_buckets", combo_stats["candidate_buckets"]),
        ("candidate_buckets_small", combo_stats["candidate_buckets_small"]),
        ("components_seen", combo_stats["components_seen"]),
        ("components_kept_before_dedup", combo_stats["components_kept_before_dedup"]),
        ("components_dropped_small", combo_stats["components_dropped_small"]),
        ("components_dropped_large", combo_stats["components_dropped_large"]),
        ("duplicate_hyperedges_dropped", combo_stats["duplicate_hyperedges_dropped"]),
        ("hyperedge_count", combo_stats["hyperedges_written"]),
        ("hyperedge_memberships", hyper_stats["hyperedge_memberships"]),
        ("avg_hyperedge_size", f"{hyper_stats['avg_hyperedge_size']:.6f}"),
        ("users_in_hyperedges", hyper_stats["covered_nodes"]),
        ("coverage_ratio", f"{hyper_stats['coverage_ratio']:.6f}"),
        (
            "avg_incident_hyperedges_per_node",
            f"{hyper_stats['avg_incident_hyperedges_per_node']:.6f}",
        ),
        (
            "avg_incident_hyperedges_per_covered_node",
            f"{hyper_stats['avg_incident_hyperedges_per_covered_node']:.6f}",
        ),
        ("max_incident_hyperedges_per_node", hyper_stats["max_incident_hyperedges_per_node"]),
        ("max_hyperedge_size_observed", hyper_stats["max_hyperedge_size_observed"]),
    ]
    _write_summary(summary_out, summary_rows)

    for k, v in summary_rows:
        print(f"{k}={v}")


if __name__ == "__main__":
    main()
