#!/usr/bin/env python3
"""Preprocess Epinions trust/rating files into HTC inputs.

Construction:
  V: users appearing in positive trust edges.
  E: positive trust statements, directed from trusted user to trusting user.
     If MY_ID trusts OTHER_ID, output edge OTHER_ID -> MY_ID.
  H: shared-object-combo components among active users.
     - Keep MEMBER_ID that appears in positive trust graph.
     - Keep rows with RATING >= min_rating (ratings > 5 are treated as 5).
     - Drop users with too many distinct objects.
     - Compute object support + IDF on active users.
     - Keep each user's top-k objects by IDF.
     - Enumerate object combos (size = combo_size) per user.
     - For each combo bucket, split by connected components on trust graph
       (treated as undirected for locality).
     - Keep components in [min_hyperedge_size, max_hyperedge_size], dedupe
       identical node sets.

Generated files:
  - edges.txt
  - hyperedges.txt
  - epinions_node_map.tsv
  - hyperedge_combo_map.tsv
  - preprocess_epinions_summary.txt
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict, deque
from itertools import combinations
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Optional, Sequence, Set, Tuple


OVER_CAP = object()


def _parse_int(token: str, context: str) -> int:
    try:
        return int(token)
    except ValueError as exc:
        raise ValueError(f"invalid integer in {context}: {token}") from exc


def _parse_rating(token: str) -> Optional[int]:
    try:
        rating = int(token)
    except ValueError:
        return None
    if rating > 5:
        rating = 5
    return rating


def _read_positive_trust(
    trust_file: Path,
    trust_limit: int,
    progress_every: int,
) -> Tuple[Set[int], Set[Tuple[int, int]], int, int, int, int]:
    nodes: Set[int] = set()
    edges: Set[Tuple[int, int]] = set()
    raw_positive = 0
    raw_negative = 0
    dropped_self_loops = 0
    malformed = 0

    with trust_file.open("r", encoding="utf-8", errors="replace") as fin:
        for lineno, raw in enumerate(fin, start=1):
            if trust_limit > 0 and lineno > trust_limit:
                break
            line = raw.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                malformed += 1
                continue
            try:
                my_id = _parse_int(parts[0], f"{trust_file}:{lineno}:MY_ID")
                other_id = _parse_int(parts[1], f"{trust_file}:{lineno}:OTHER_ID")
                value = _parse_int(parts[2], f"{trust_file}:{lineno}:VALUE")
            except ValueError:
                malformed += 1
                continue
            if value == -1:
                raw_negative += 1
                continue
            if value != 1:
                malformed += 1
                continue
            raw_positive += 1
            if my_id == other_id:
                dropped_self_loops += 1
                continue
            # Influence follows trust: trusted user -> trusting user.
            edges.add((other_id, my_id))
            nodes.add(other_id)
            nodes.add(my_id)
            if progress_every > 0 and raw_positive % progress_every == 0:
                print(
                    f"[trust] raw_positive={raw_positive}, "
                    f"unique_edges={len(edges)}, nodes={len(nodes)}"
                )

    if not nodes or not edges:
        raise ValueError(f"no positive trust edges found in {trust_file}")
    return nodes, edges, raw_positive, raw_negative, dropped_self_loops, malformed


def _write_node_map(path: Path, original_ids: Sequence[int]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write("node_id\toriginal_user_id\n")
        for node_id, original_id in enumerate(original_ids):
            fout.write(f"{node_id}\t{original_id}\n")


def _write_edges(
    path: Path,
    original_edges: Iterable[Tuple[int, int]],
    user_to_idx: Dict[int, int],
) -> int:
    indexed_edges = [(user_to_idx[src], user_to_idx[dst]) for src, dst in original_edges]
    indexed_edges.sort()
    with path.open("w", encoding="utf-8") as fout:
        fout.write(f"# {len(user_to_idx)} {len(indexed_edges)}\n")
        for src, dst in indexed_edges:
            fout.write(f"{src} {dst}\n")
    return len(indexed_edges)


def _build_undirected_adjacency(
    num_nodes: int,
    indexed_edges: Iterable[Tuple[int, int]],
) -> List[Set[int]]:
    adjacency = [set() for _ in range(num_nodes)]
    for u, v in indexed_edges:
        if u == v:
            continue
        adjacency[u].add(v)
        adjacency[v].add(u)
    return adjacency


def _passes_rating_filter(parts: List[str], min_rating: int) -> Optional[Tuple[int, int]]:
    if len(parts) < 3:
        return None
    obj_id = _parse_int(parts[0], "rating OBJECT_ID")
    member_id = _parse_int(parts[1], "rating MEMBER_ID")
    rating = _parse_rating(parts[2])
    if rating is None or rating < min_rating:
        return None
    return obj_id, member_id


def _collect_active_user_objects(
    rating_file: Path,
    positive_trust_nodes: Set[int],
    min_rating: int,
    max_objects_per_user: int,
    rating_limit: int,
    progress_every: int,
) -> Tuple[Dict[int, Set[int]], int, int, int, int, int, int]:
    user_objects: Dict[int, object] = {}
    total_rows = 0
    rows_with_trust_user = 0
    rows_after_rating_filter = 0
    malformed = 0
    duplicate_memberships = 0

    with rating_file.open("r", encoding="utf-8", errors="replace") as fin:
        for raw in fin:
            if rating_limit > 0 and total_rows >= rating_limit:
                break
            total_rows += 1
            line = raw.strip()
            if not line:
                continue
            parts = line.split("\t")
            try:
                parsed = _passes_rating_filter(parts, min_rating)
            except ValueError:
                malformed += 1
                continue
            if parsed is None:
                continue
            obj_id, member_id = parsed
            if member_id not in positive_trust_nodes:
                continue
            rows_with_trust_user += 1
            rows_after_rating_filter += 1

            state = user_objects.get(member_id)
            if state is OVER_CAP:
                continue
            if state is None:
                user_objects[member_id] = {obj_id}
            else:
                objects = state
                before = len(objects)
                objects.add(obj_id)
                if len(objects) == before:
                    duplicate_memberships += 1
                elif len(objects) > max_objects_per_user:
                    user_objects[member_id] = OVER_CAP

            if progress_every > 0 and total_rows % progress_every == 0:
                print(
                    f"[rating pass1] rows={total_rows}, "
                    f"candidate_users={len(user_objects)}"
                )

    active_user_objects: Dict[int, Set[int]] = {}
    dropped_by_cap = 0
    for user, state in user_objects.items():
        if state is OVER_CAP:
            dropped_by_cap += 1
            continue
        active_user_objects[user] = state

    return (
        active_user_objects,
        dropped_by_cap,
        total_rows,
        rows_with_trust_user,
        rows_after_rating_filter,
        malformed,
        duplicate_memberships,
    )


def _build_combo_component_hyperedges(
    active_user_objects: Dict[int, Set[int]],
    user_to_idx: Dict[int, int],
    adjacency: Sequence[Set[int]],
    min_hyperedge_size: int,
    max_hyperedge_size: int,
    min_object_support: int,
    max_object_support: int,
    top_k_objects_per_user: int,
    object_combo_size: int,
) -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], Tuple[int, ...]], Dict[str, int]]:
    if top_k_objects_per_user <= 0:
        raise ValueError("top_k_objects_per_user must be positive")
    if object_combo_size <= 0:
        raise ValueError("object_combo_size must be positive")
    if object_combo_size > top_k_objects_per_user:
        raise ValueError("object_combo_size cannot exceed top_k_objects_per_user")
    if min_object_support <= 0:
        raise ValueError("min_object_support must be positive")
    if max_object_support < min_object_support:
        raise ValueError("max_object_support must be >= min_object_support")

    object_support: Dict[int, int] = {}
    total_object_memberships = 0
    for objects in active_user_objects.values():
        total_object_memberships += len(objects)
        for obj_id in objects:
            object_support[obj_id] = object_support.get(obj_id, 0) + 1

    valid_object_count = 0
    for support in object_support.values():
        if min_object_support <= support <= max_object_support:
            valid_object_count += 1

    num_active_users = len(active_user_objects)
    object_idf: Dict[int, float] = {}
    for obj_id, support in object_support.items():
        object_idf[obj_id] = math.log(float(num_active_users + 1) / float(support + 1))

    buckets: DefaultDict[Tuple[int, ...], List[int]] = defaultdict(list)
    nodes_with_enough_top_objects = 0
    total_top_objects_retained = 0
    candidate_combo_assignments = 0

    for user, objects in active_user_objects.items():
        node_id = user_to_idx.get(user)
        if node_id is None:
            continue
        filtered = [
            obj_id
            for obj_id in objects
            if min_object_support <= object_support[obj_id] <= max_object_support
        ]
        if not filtered:
            continue
        filtered.sort(key=lambda obj_id: (-object_idf[obj_id], obj_id))
        top_objects = sorted(filtered[:top_k_objects_per_user])
        total_top_objects_retained += len(top_objects)
        if len(top_objects) < object_combo_size:
            continue
        nodes_with_enough_top_objects += 1
        for combo in combinations(top_objects, object_combo_size):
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

    for combo, nodes in buckets.items():
        bucket_nodes = sorted(set(nodes))
        if len(bucket_nodes) < min_hyperedge_size:
            candidate_buckets_small += 1
            continue

        bucket_set = set(bucket_nodes)
        visited: Set[int] = set()
        for start in bucket_nodes:
            if start in visited:
                continue
            component: List[int] = []
            queue = deque([start])
            visited.add(start)
            while queue:
                node = queue.popleft()
                component.append(node)
                for nbr in adjacency[node]:
                    if nbr not in bucket_set or nbr in visited:
                        continue
                    visited.add(nbr)
                    queue.append(nbr)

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

    hyperedges = sorted(hyperedge_set)
    stats = {
        "active_users": len(active_user_objects),
        "objects_seen_after_filters": len(object_support),
        "valid_object_count": valid_object_count,
        "total_object_memberships": total_object_memberships,
        "nodes_with_enough_top_objects": nodes_with_enough_top_objects,
        "total_top_objects_retained": total_top_objects_retained,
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
    num_nodes: int,
    hyperedges: Sequence[Tuple[int, ...]],
) -> Dict[str, float]:
    if not hyperedges:
        return {
            "covered_nodes": 0,
            "coverage_ratio": 0.0,
            "avg_incident_hyperedges_per_node": 0.0,
            "avg_incident_hyperedges_per_covered_node": 0.0,
            "max_incident_hyperedges_per_node": 0,
            "hyperedge_memberships": 0,
            "avg_hyperedge_size": 0.0,
            "p50_hyperedge_size": 0,
            "p90_hyperedge_size": 0,
            "max_hyperedge_size_observed": 0,
        }

    incident_counts = [0] * num_nodes
    sizes: List[int] = []
    for hyperedge in hyperedges:
        sizes.append(len(hyperedge))
        for node in hyperedge:
            incident_counts[node] += 1

    covered_nodes = sum(1 for c in incident_counts if c > 0)
    memberships = sum(sizes)
    sorted_sizes = sorted(sizes)
    p50_idx = max(0, int(0.50 * (len(sorted_sizes) - 1)))
    p90_idx = max(0, int(0.90 * (len(sorted_sizes) - 1)))

    return {
        "covered_nodes": covered_nodes,
        "coverage_ratio": float(covered_nodes) / float(num_nodes) if num_nodes > 0 else 0.0,
        "avg_incident_hyperedges_per_node": float(sum(incident_counts)) / float(num_nodes)
        if num_nodes > 0
        else 0.0,
        "avg_incident_hyperedges_per_covered_node": float(sum(incident_counts))
        / float(covered_nodes)
        if covered_nodes > 0
        else 0.0,
        "max_incident_hyperedges_per_node": max(incident_counts),
        "hyperedge_memberships": memberships,
        "avg_hyperedge_size": float(memberships) / float(len(hyperedges)),
        "p50_hyperedge_size": sorted_sizes[p50_idx],
        "p90_hyperedge_size": sorted_sizes[p90_idx],
        "max_hyperedge_size_observed": max(sizes),
    }


def _write_hyperedges(
    hyperedges_path: Path,
    combo_map_path: Path,
    hyperedges: Sequence[Tuple[int, ...]],
    first_combo: Dict[Tuple[int, ...], Tuple[int, ...]],
) -> None:
    with hyperedges_path.open("w", encoding="utf-8") as fout:
        fout.write(f"# {len(hyperedges)}\n")
        for hyperedge in hyperedges:
            fout.write(" ".join(str(v) for v in hyperedge))
            fout.write("\n")

    with combo_map_path.open("w", encoding="utf-8") as fout:
        fout.write("hyperedge_index\tobject_combo\thyperedge_size\n")
        for idx, hyperedge in enumerate(hyperedges):
            combo = first_combo.get(hyperedge, ())
            combo_text = ",".join(str(x) for x in combo)
            fout.write(f"{idx}\t{combo_text}\t{len(hyperedge)}\n")


def _write_summary(path: Path, rows: Sequence[Tuple[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        for key, value in rows:
            fout.write(f"{key}={value}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess Epinions trust/rating files into HTC inputs."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/Epinions/epinions"),
        help="Directory containing user_rating.txt and rating.txt.",
    )
    parser.add_argument(
        "--trust-file",
        type=Path,
        default=None,
        help="Explicit user_rating.txt path. Overrides --raw-dir.",
    )
    parser.add_argument(
        "--rating-file",
        type=Path,
        default=None,
        help="Explicit rating.txt path. Overrides --raw-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/Epinions"),
        help="Output directory for HTC files.",
    )
    parser.add_argument(
        "--skip-edge-output",
        action="store_true",
        help="Do not write edges.txt. Positive trust edges are still read for node mapping and components.",
    )
    parser.add_argument(
        "--min-rating",
        type=int,
        default=5,
        help="Keep rating rows with rating >= this value. Values above 5 are treated as 5.",
    )
    parser.add_argument(
        "--max-objects-per-user",
        type=int,
        default=30,
        help="Drop users who rated more than this many distinct objects after filters.",
    )
    parser.add_argument(
        "--top-k-objects-per-user",
        type=int,
        default=30,
        help="Top-K objects kept by IDF per user for combo construction.",
    )
    parser.add_argument(
        "--object-combo-size",
        type=int,
        default=3,
        help="Number of shared objects per combo bucket.",
    )
    parser.add_argument(
        "--min-object-support",
        type=int,
        default=3,
        help="Minimum object support among active users to keep the object.",
    )
    parser.add_argument(
        "--max-object-support",
        type=int,
        default=100,
        help="Maximum object support among active users to keep the object.",
    )
    parser.add_argument(
        "--min-hyperedge-size",
        type=int,
        default=5,
        help="Minimum kept hyperedge size.",
    )
    parser.add_argument(
        "--max-hyperedge-size",
        type=int,
        default=25,
        help="Maximum kept hyperedge size.",
    )
    parser.add_argument(
        "--trust-limit",
        type=int,
        default=0,
        help="Debug limit for trust rows (0 means no limit).",
    )
    parser.add_argument(
        "--rating-limit",
        type=int,
        default=0,
        help="Debug limit for rating rows (0 means no limit).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000000,
        help="Progress print interval for large scans (0 disables).",
    )
    args = parser.parse_args()

    if args.min_rating < 1:
        raise ValueError("--min-rating must be >= 1")
    if args.max_objects_per_user < 1:
        raise ValueError("--max-objects-per-user must be >= 1")
    if args.top_k_objects_per_user < 1:
        raise ValueError("--top-k-objects-per-user must be >= 1")
    if args.object_combo_size < 1:
        raise ValueError("--object-combo-size must be >= 1")
    if args.object_combo_size > args.top_k_objects_per_user:
        raise ValueError("--object-combo-size must be <= --top-k-objects-per-user")
    if args.min_object_support <= 0:
        raise ValueError("--min-object-support must be positive")
    if args.max_object_support < args.min_object_support:
        raise ValueError("--max-object-support must be >= --min-object-support")
    if args.min_hyperedge_size < 2:
        raise ValueError("--min-hyperedge-size must be >= 2")
    if args.max_hyperedge_size < args.min_hyperedge_size:
        raise ValueError("--max-hyperedge-size must be >= --min-hyperedge-size")

    trust_file = args.trust_file if args.trust_file is not None else args.raw_dir / "user_rating.txt"
    rating_file = args.rating_file if args.rating_file is not None else args.raw_dir / "rating.txt"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    (
        positive_nodes,
        positive_edges,
        raw_positive_trust,
        raw_negative_trust,
        dropped_self_loops,
        malformed_trust_rows,
    ) = _read_positive_trust(trust_file, args.trust_limit, args.progress_every)

    original_ids = sorted(positive_nodes)
    user_to_idx = {original_id: idx for idx, original_id in enumerate(original_ids)}
    edges_path = args.output_dir / "edges.txt"
    node_map_path = args.output_dir / "epinions_node_map.tsv"
    edge_count = len(positive_edges)
    if not args.skip_edge_output:
        edge_count = _write_edges(edges_path, positive_edges, user_to_idx)

    indexed_edges = [(user_to_idx[src], user_to_idx[dst]) for src, dst in positive_edges]
    adjacency = _build_undirected_adjacency(len(user_to_idx), indexed_edges)
    _write_node_map(node_map_path, original_ids)

    (
        active_user_objects,
        users_dropped_by_activity_cap,
        rating_rows_pass1,
        rating_rows_with_trust_user,
        rating_rows_after_rating_filter,
        malformed_rating_pass1,
        duplicate_user_object_memberships,
    ) = _collect_active_user_objects(
        rating_file,
        positive_nodes,
        args.min_rating,
        args.max_objects_per_user,
        args.rating_limit,
        args.progress_every,
    )

    hyperedges, first_combo, combo_stats = _build_combo_component_hyperedges(
        active_user_objects=active_user_objects,
        user_to_idx=user_to_idx,
        adjacency=adjacency,
        min_hyperedge_size=args.min_hyperedge_size,
        max_hyperedge_size=args.max_hyperedge_size,
        min_object_support=args.min_object_support,
        max_object_support=args.max_object_support,
        top_k_objects_per_user=args.top_k_objects_per_user,
        object_combo_size=args.object_combo_size,
    )

    hyper_stats = _summarize_hyperedges(len(user_to_idx), hyperedges)
    hyperedges_path = args.output_dir / "hyperedges.txt"
    hyperedge_combo_map_path = args.output_dir / "hyperedge_combo_map.tsv"
    _write_hyperedges(hyperedges_path, hyperedge_combo_map_path, hyperedges, first_combo)

    summary_rows: List[Tuple[str, object]] = [
        ("trust_file", trust_file),
        ("rating_file", rating_file),
        ("output_dir", args.output_dir),
        ("edge_semantics", "positive trust, OTHER_ID -> MY_ID"),
        ("hyperedge_semantics", "shared object-combo components on trust graph"),
        ("min_rating", args.min_rating),
        ("max_objects_per_user", args.max_objects_per_user),
        ("top_k_objects_per_user", args.top_k_objects_per_user),
        ("object_combo_size", args.object_combo_size),
        ("min_object_support", args.min_object_support),
        ("max_object_support", args.max_object_support),
        ("min_hyperedge_size", args.min_hyperedge_size),
        ("max_hyperedge_size", args.max_hyperedge_size),
        ("skip_edge_output", int(args.skip_edge_output)),
        ("num_nodes", len(user_to_idx)),
        ("raw_positive_trust_rows", raw_positive_trust),
        ("raw_negative_trust_rows", raw_negative_trust),
        ("dropped_positive_self_loops", dropped_self_loops),
        ("malformed_trust_rows", malformed_trust_rows),
        ("edge_count", edge_count),
        ("rating_rows_pass1", rating_rows_pass1),
        ("rating_rows_with_positive_trust_user", rating_rows_with_trust_user),
        ("rating_rows_after_rating_filter", rating_rows_after_rating_filter),
        ("active_rating_users_after_activity_cap", len(active_user_objects)),
        ("users_dropped_by_activity_cap", users_dropped_by_activity_cap),
        ("duplicate_user_object_memberships", duplicate_user_object_memberships),
        ("malformed_rating_rows_pass1", malformed_rating_pass1),
        ("objects_seen_after_filters", combo_stats["objects_seen_after_filters"]),
        ("valid_object_count", combo_stats["valid_object_count"]),
        ("total_object_memberships", combo_stats["total_object_memberships"]),
        ("nodes_with_enough_top_objects", combo_stats["nodes_with_enough_top_objects"]),
        ("total_top_objects_retained", combo_stats["total_top_objects_retained"]),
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
        ("coverage_ratio", hyper_stats["coverage_ratio"]),
        ("avg_incident_hyperedges_per_node", hyper_stats["avg_incident_hyperedges_per_node"]),
        (
            "avg_incident_hyperedges_per_covered_node",
            hyper_stats["avg_incident_hyperedges_per_covered_node"],
        ),
        ("max_incident_hyperedges_per_node", hyper_stats["max_incident_hyperedges_per_node"]),
        ("p50_hyperedge_size", hyper_stats["p50_hyperedge_size"]),
        ("p90_hyperedge_size", hyper_stats["p90_hyperedge_size"]),
        ("max_hyperedge_size_observed", hyper_stats["max_hyperedge_size_observed"]),
        ("edges_file", edges_path if not args.skip_edge_output else "skipped"),
        ("hyperedges_file", hyperedges_path),
        ("node_map_file", node_map_path),
        ("hyperedge_map_file", hyperedge_combo_map_path),
    ]
    summary_path = args.output_dir / "preprocess_epinions_summary.txt"
    _write_summary(summary_path, summary_rows)

    for key, value in summary_rows:
        print(f"{key}={value}")
    print(f"summary_file={summary_path}")


if __name__ == "__main__":
    main()
