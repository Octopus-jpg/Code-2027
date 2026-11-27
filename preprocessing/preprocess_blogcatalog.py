#!/usr/bin/env python3
"""Preprocess attributed social-network data into HTC edges/hyperedges.

Inputs:
  - adj_matrix.npy: object npy that pickles scipy.sparse.csr_matrix (user graph)
  - node_attr.npy: object npy that pickles scipy.sparse.csr_matrix (user-attribute)

Outputs:
  - edges.txt: '# <node_number> <edge_number>' + sorted directed edges
  - hyperedges.txt: '# <hyperedge_number>' + sorted hyperedges
  - preprocess_blogcatalog_summary.txt: run summary

Default design choices:
  - Ordinary edges are built by symmetrizing adjacency (treat as social graph):
      for each undirected pair {u,v}, write both u->v and v->u.
  - Hyperedges are built from shared important-attribute combinations:
      each node keeps top-K attributes ranked by IDF; nodes sharing the same
      combo form a bucket; the bucket is split into ordinary-edge connected
      components; components with target size are kept.
"""

from __future__ import annotations

import argparse
import ast
import math
import pickletools
import struct
from collections import defaultdict, deque
from itertools import combinations
from pathlib import Path
from typing import DefaultDict, Dict, List, Sequence, Set, Tuple


BYTES_OPS = {"BINBYTES", "SHORT_BINBYTES", "BINBYTES8"}
UNICODE_OPS = {"BINUNICODE", "SHORT_BINUNICODE", "UNICODE"}
INT_OPS = {"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"}


def _read_npy_payload(path: Path) -> bytes:
    data = path.read_bytes()
    if len(data) < 10 or data[:6] != b"\x93NUMPY":
        raise ValueError(f"{path} is not a valid .npy file")
    major = data[6]
    offset = 8
    if major == 1:
        if len(data) < offset + 2:
            raise ValueError(f"{path} has invalid v1 header")
        header_len = struct.unpack("<H", data[offset : offset + 2])[0]
        offset += 2
    elif major in (2, 3):
        if len(data) < offset + 4:
            raise ValueError(f"{path} has invalid v{major} header")
        header_len = struct.unpack("<I", data[offset : offset + 4])[0]
        offset += 4
    else:
        raise ValueError(f"{path} uses unsupported npy version {major}")

    if len(data) < offset + header_len:
        raise ValueError(f"{path} has truncated npy header")
    header_text = data[offset : offset + header_len].decode("latin1").strip()
    header = ast.literal_eval(header_text)
    if header.get("descr") != "|O" or tuple(header.get("shape", ())) != ():
        raise ValueError(
            f"{path} is expected to contain object scalar with pickled csr_matrix"
        )
    return data[offset + header_len :]


def _find_key_index(ops: Sequence[Tuple[object, object, int]], key: str) -> int:
    for idx, (op, arg, _) in enumerate(ops):
        if op.name in UNICODE_OPS and arg == key:
            return idx
    raise ValueError(f"pickle key not found: {key}")


def _extract_shape(ops: Sequence[Tuple[object, object, int]]) -> Tuple[int, int]:
    idx = _find_key_index(ops, "_shape")
    ints: List[int] = []
    for j in range(idx + 1, min(idx + 64, len(ops))):
        op, arg, _ = ops[j]
        if op.name in INT_OPS:
            ints.append(int(arg))
        if op.name == "TUPLE2" and len(ints) >= 2:
            n_rows, n_cols = ints[-2], ints[-1]
            if n_rows < 0 or n_cols < 0:
                raise ValueError("negative csr shape parsed from pickle")
            return n_rows, n_cols
    raise ValueError("failed to parse csr _shape from pickle")


def _extract_bytes_after_key(
    ops: Sequence[Tuple[object, object, int]], key: str
) -> bytes:
    idx = _find_key_index(ops, key)
    for j in range(idx + 1, len(ops)):
        op, arg, _ = ops[j]
        if op.name in BYTES_OPS:
            return bytes(arg)
    raise ValueError(f"failed to parse bytes payload for key: {key}")


def _bytes_to_i32_list(blob: bytes, context: str) -> List[int]:
    if len(blob) % 4 != 0:
        raise ValueError(f"{context} bytes length is not multiple of 4")
    if not blob:
        return []
    count = len(blob) // 4
    return list(struct.unpack("<" + "i" * count, blob))


def load_csr_from_object_npy(path: Path) -> Tuple[int, int, List[int], List[int]]:
    payload = _read_npy_payload(path)
    ops = list(pickletools.genops(payload))
    n_rows, n_cols = _extract_shape(ops)
    indices = _bytes_to_i32_list(_extract_bytes_after_key(ops, "indices"), "indices")
    indptr = _bytes_to_i32_list(_extract_bytes_after_key(ops, "indptr"), "indptr")
    _ = _extract_bytes_after_key(ops, "data")

    if len(indptr) != n_rows + 1:
        raise ValueError(
            f"csr indptr length mismatch in {path}: {len(indptr)} vs {n_rows + 1}"
        )
    if indptr and indptr[0] != 0:
        raise ValueError(f"csr indptr[0] must be 0 in {path}")
    if indptr and indptr[-1] != len(indices):
        raise ValueError(
            f"csr indptr end mismatch in {path}: indptr[-1]={indptr[-1]}, nnz={len(indices)}"
        )
    prev = -1
    for value in indptr:
        if value < prev:
            raise ValueError(f"csr indptr must be non-decreasing in {path}")
        prev = value

    return n_rows, n_cols, indptr, indices


def build_symmetrized_directed_edges(
    num_nodes: int, indptr: Sequence[int], indices: Sequence[int]
) -> Tuple[List[Tuple[int, int]], Dict[str, int]]:
    undirected = set()
    dropped_self_loops = 0
    invalid_neighbors = 0
    raw_directed_entries = 0

    for u in range(num_nodes):
        start = indptr[u]
        end = indptr[u + 1]
        for pos in range(start, end):
            raw_directed_entries += 1
            v = indices[pos]
            if v < 0 or v >= num_nodes:
                invalid_neighbors += 1
                continue
            if u == v:
                dropped_self_loops += 1
                continue
            a, b = (u, v) if u < v else (v, u)
            undirected.add((a, b))

    directed = []
    for u, v in sorted(undirected):
        directed.append((u, v))
        directed.append((v, u))
    directed.sort()

    stats = {
        "raw_directed_entries": raw_directed_entries,
        "dropped_self_loops": dropped_self_loops,
        "invalid_neighbors": invalid_neighbors,
        "undirected_pairs": len(undirected),
        "directed_edges_written": len(directed),
    }
    return directed, stats


def build_undirected_adjacency(
    num_nodes: int, directed_edges: Sequence[Tuple[int, int]]
) -> List[Set[int]]:
    adjacency: List[Set[int]] = [set() for _ in range(num_nodes)]
    for u, v in directed_edges:
        if u == v:
            continue
        adjacency[u].add(v)
        adjacency[v].add(u)
    return adjacency


def _percentile(sorted_values: Sequence[int], q: float) -> int:
    if not sorted_values:
        return 0
    if q <= 0.0:
        return sorted_values[0]
    if q >= 1.0:
        return sorted_values[-1]
    idx = int(math.ceil(q * len(sorted_values))) - 1
    idx = max(0, min(idx, len(sorted_values) - 1))
    return sorted_values[idx]


def _summarize_hyperedges(
    num_nodes: int, hyperedges: Sequence[Tuple[int, ...]]
) -> Dict[str, float]:
    incident_counts = [0] * num_nodes
    sizes = []
    for h in hyperedges:
        sizes.append(len(h))
        for node in h:
            incident_counts[node] += 1

    covered_nodes = sum(1 for count in incident_counts if count > 0)
    total_incidents = sum(incident_counts)
    sorted_incidents = sorted(incident_counts)
    sorted_sizes = sorted(sizes)

    return {
        "covered_nodes": covered_nodes,
        "coverage_ratio": float(covered_nodes) / float(num_nodes) if num_nodes > 0 else 0.0,
        "avg_incident_hyperedges_per_node": (
            float(total_incidents) / float(num_nodes) if num_nodes > 0 else 0.0
        ),
        "avg_incident_hyperedges_per_covered_node": (
            float(total_incidents) / float(covered_nodes) if covered_nodes > 0 else 0.0
        ),
        "p90_incident_hyperedges_per_node": _percentile(sorted_incidents, 0.90),
        "max_incident_hyperedges_per_node": max(incident_counts) if incident_counts else 0,
        "avg_hyperedge_size": (
            float(sum(sizes)) / float(len(sizes)) if sizes else 0.0
        ),
        "p50_hyperedge_size": _percentile(sorted_sizes, 0.50),
        "p90_hyperedge_size": _percentile(sorted_sizes, 0.90),
        "max_hyperedge_size_observed": max(sizes) if sizes else 0,
    }


def build_single_attribute_hyperedges(
    num_nodes: int,
    num_attrs: int,
    indptr: Sequence[int],
    indices: Sequence[int],
    min_size: int,
    max_size: int,
    max_attrs_per_node: int,
) -> Tuple[List[Tuple[int, ...]], Dict[str, int]]:
    attr_to_nodes: List[List[int]] = [[] for _ in range(num_attrs)]
    invalid_attr_ids = 0
    raw_attr_assignments = 0
    duplicate_attr_entries = 0
    node_unique_attrs: List[List[int]] = []
    attr_frequency = [0] * num_attrs

    for node in range(num_nodes):
        start = indptr[node]
        end = indptr[node + 1]
        seen_attrs = set()
        attrs_for_node: List[int] = []
        for pos in range(start, end):
            attr = indices[pos]
            if attr < 0 or attr >= num_attrs:
                invalid_attr_ids += 1
                continue
            raw_attr_assignments += 1
            if attr in seen_attrs:
                duplicate_attr_entries += 1
                continue
            seen_attrs.add(attr)
            attrs_for_node.append(attr)
        node_unique_attrs.append(attrs_for_node)
        for attr in attrs_for_node:
            attr_frequency[attr] += 1

    capped_nodes = 0
    dropped_by_attr_cap = 0
    for node, attrs_for_node in enumerate(node_unique_attrs):
        if max_attrs_per_node > 0 and len(attrs_for_node) > max_attrs_per_node:
            capped_nodes += 1
            # Keep the rarest attributes to reduce high-overlap hyperedge coverage.
            attrs_for_node = sorted(
                attrs_for_node, key=lambda attr: (attr_frequency[attr], attr)
            )[:max_attrs_per_node]
            dropped_by_attr_cap += len(node_unique_attrs[node]) - len(attrs_for_node)
        for attr in attrs_for_node:
            attr_to_nodes[attr].append(node)

    candidate_count = 0
    kept_before_dedup = 0
    dropped_small = 0
    dropped_large = 0
    hyperedge_set = set()

    for nodes in attr_to_nodes:
        if not nodes:
            continue
        candidate_count += 1
        uniq_nodes = tuple(sorted(set(nodes)))
        size = len(uniq_nodes)
        if size < min_size:
            dropped_small += 1
            continue
        if size > max_size:
            dropped_large += 1
            continue
        kept_before_dedup += 1
        hyperedge_set.add(uniq_nodes)

    hyperedges = sorted(hyperedge_set)
    stats = {
        "hyperedge_mode": "single-attr",
        "max_attrs_per_node": max_attrs_per_node,
        "raw_attr_assignments": raw_attr_assignments,
        "duplicate_attr_entries": duplicate_attr_entries,
        "capped_nodes": capped_nodes,
        "dropped_by_attr_cap": dropped_by_attr_cap,
        "candidate_attribute_hyperedges": candidate_count,
        "kept_before_dedup": kept_before_dedup,
        "dropped_small": dropped_small,
        "dropped_large": dropped_large,
        "invalid_attr_ids": invalid_attr_ids,
        "hyperedges_written": len(hyperedges),
    }
    stats.update(_summarize_hyperedges(num_nodes, hyperedges))
    return hyperedges, stats


def build_shared_attribute_component_hyperedges(
    num_nodes: int,
    num_attrs: int,
    indptr: Sequence[int],
    indices: Sequence[int],
    adjacency: Sequence[Set[int]],
    min_size: int,
    max_size: int,
    min_attr_support: int,
    max_attr_support: int,
    top_k_attrs_per_node: int,
    combo_size: int,
) -> Tuple[List[Tuple[int, ...]], Dict[str, float]]:
    if top_k_attrs_per_node <= 0:
        raise ValueError("top_k_attrs_per_node must be positive")
    if combo_size <= 0:
        raise ValueError("shared_attr_combo_size must be positive")
    if combo_size > top_k_attrs_per_node:
        raise ValueError("shared_attr_combo_size cannot exceed top_k_attrs_per_node")
    if min_attr_support <= 0:
        raise ValueError("min_attr_support must be positive")
    if max_attr_support < min_attr_support:
        raise ValueError("max_attr_support must be >= min_attr_support")

    raw_attr_assignments = 0
    duplicate_attr_entries = 0
    invalid_attr_ids = 0
    node_unique_attrs: List[List[int]] = []
    attr_support = [0] * num_attrs

    for node in range(num_nodes):
        seen_attrs = set()
        attrs_for_node: List[int] = []
        for pos in range(indptr[node], indptr[node + 1]):
            attr = indices[pos]
            if attr < 0 or attr >= num_attrs:
                invalid_attr_ids += 1
                continue
            raw_attr_assignments += 1
            if attr in seen_attrs:
                duplicate_attr_entries += 1
                continue
            seen_attrs.add(attr)
            attrs_for_node.append(attr)
        node_unique_attrs.append(attrs_for_node)
        for attr in attrs_for_node:
            attr_support[attr] += 1

    valid_attr_count = sum(
        1 for support in attr_support if min_attr_support <= support <= max_attr_support
    )
    idf = [
        math.log(float(num_nodes + 1) / float(support + 1)) if support > 0 else 0.0
        for support in attr_support
    ]

    buckets: DefaultDict[Tuple[int, ...], List[int]] = defaultdict(list)
    candidate_combo_assignments = 0
    nodes_with_enough_top_attrs = 0
    total_top_attrs_retained = 0

    for node, attrs_for_node in enumerate(node_unique_attrs):
        filtered_attrs = [
            attr
            for attr in attrs_for_node
            if min_attr_support <= attr_support[attr] <= max_attr_support
        ]
        if not filtered_attrs:
            continue
        filtered_attrs.sort(key=lambda attr: (-idf[attr], attr))
        top_attrs = sorted(filtered_attrs[:top_k_attrs_per_node])
        total_top_attrs_retained += len(top_attrs)
        if len(top_attrs) < combo_size:
            continue
        nodes_with_enough_top_attrs += 1
        for combo in combinations(top_attrs, combo_size):
            buckets[combo].append(node)
            candidate_combo_assignments += 1

    candidate_buckets = len(buckets)
    candidate_buckets_small = 0
    components_seen = 0
    components_kept_before_dedup = 0
    components_dropped_small = 0
    components_dropped_large = 0
    hyperedge_set = set()
    duplicate_hyperedges_dropped = 0

    for nodes in buckets.values():
        bucket_nodes = sorted(set(nodes))
        if len(bucket_nodes) < min_size:
            candidate_buckets_small += 1
            continue

        bucket_set = set(bucket_nodes)
        visited = set()
        for start in bucket_nodes:
            if start in visited:
                continue
            component = []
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
            if size < min_size:
                components_dropped_small += 1
                continue
            if size > max_size:
                components_dropped_large += 1
                continue
            components_kept_before_dedup += 1
            previous_size = len(hyperedge_set)
            hyperedge_set.add(component_tuple)
            if len(hyperedge_set) == previous_size:
                duplicate_hyperedges_dropped += 1

    hyperedges = sorted(hyperedge_set)
    stats: Dict[str, float] = {
        "hyperedge_mode": "shared-attr-components",
        "min_attr_support": min_attr_support,
        "max_attr_support": max_attr_support,
        "top_k_attrs_per_node": top_k_attrs_per_node,
        "shared_attr_combo_size": combo_size,
        "raw_attr_assignments": raw_attr_assignments,
        "duplicate_attr_entries": duplicate_attr_entries,
        "invalid_attr_ids": invalid_attr_ids,
        "valid_attr_count": valid_attr_count,
        "nodes_with_enough_top_attrs": nodes_with_enough_top_attrs,
        "total_top_attrs_retained": total_top_attrs_retained,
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
    stats.update(_summarize_hyperedges(num_nodes, hyperedges))
    return hyperedges, stats


def write_edges(path: Path, num_nodes: int, edges: Sequence[Tuple[int, int]]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write(f"# {num_nodes} {len(edges)}\n")
        for u, v in edges:
            fout.write(f"{u} {v}\n")


def write_hyperedges(path: Path, hyperedges: Sequence[Tuple[int, ...]]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write(f"# {len(hyperedges)}\n")
        for h in hyperedges:
            fout.write(" ".join(str(v) for v in h))
            fout.write("\n")


def write_summary(path: Path, lines: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        for line in lines:
            fout.write(line)
            fout.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess BlogCatalog into HTC format using adjacency for edges "
            "and node attributes for hyperedges."
        )
    )
    parser.add_argument(
        "--adj-matrix",
        type=Path,
        default=Path("data/BlogCatalog/adj_matrix.npy"),
        help="Path to adj_matrix.npy.",
    )
    parser.add_argument(
        "--attr-matrix",
        type=Path,
        default=Path("data/BlogCatalog/node_attr.npy"),
        help="Path to node_attr.npy.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/BlogCatalog"),
        help="Output directory.",
    )
    parser.add_argument(
        "--min-hyperedge-size",
        type=int,
        default=3,
        help="Minimum hyperedge size to keep.",
    )
    parser.add_argument(
        "--max-hyperedge-size",
        type=int,
        default=15,
        help="Maximum hyperedge size to keep.",
    )
    parser.add_argument(
        "--hyperedge-mode",
        choices=["single-attr", "shared-attr-components"],
        default="shared-attr-components",
        help="Hyperedge construction mode.",
    )
    parser.add_argument(
        "--max-attrs-per-node",
        type=int,
        default=0,
        help="Only for single-attr mode: max attributes retained per node (0 means no cap).",
    )
    parser.add_argument(
        "--min-attr-support",
        type=int,
        default=3,
        help="Only for shared-attr-components mode: minimum global attribute support.",
    )
    parser.add_argument(
        "--max-attr-support",
        type=int,
        default=100,
        help="Only for shared-attr-components mode: maximum global attribute support.",
    )
    parser.add_argument(
        "--top-k-attrs-per-node",
        type=int,
        default=5,
        help="Only for shared-attr-components mode: top-K attributes kept by IDF per node.",
    )
    parser.add_argument(
        "--shared-attr-combo-size",
        type=int,
        default=3,
        help="Only for shared-attr-components mode: number of shared attributes per combo.",
    )
    parser.add_argument(
        "--edges-file-name",
        type=str,
        default="edges.txt",
        help="Output edge file name.",
    )
    parser.add_argument(
        "--skip-edge-output",
        action="store_true",
        help="Do not write edges.txt. Ordinary edges may still be built in memory for hyperedge construction.",
    )
    parser.add_argument(
        "--hyperedges-file-name",
        type=str,
        default="hyperedges.txt",
        help="Output hyperedge file name.",
    )
    parser.add_argument(
        "--summary-file-name",
        type=str,
        default="preprocess_blogcatalog_summary.txt",
        help="Output summary file name.",
    )
    args = parser.parse_args()

    if args.min_hyperedge_size < 2:
        raise ValueError("min_hyperedge_size must be >= 2")
    if args.max_hyperedge_size < args.min_hyperedge_size:
        raise ValueError("max_hyperedge_size must be >= min_hyperedge_size")
    if args.max_attrs_per_node < 0:
        raise ValueError("max_attrs_per_node must be >= 0")
    if args.min_attr_support <= 0:
        raise ValueError("min_attr_support must be positive")
    if args.max_attr_support < args.min_attr_support:
        raise ValueError("max_attr_support must be >= min_attr_support")
    if args.top_k_attrs_per_node <= 0:
        raise ValueError("top_k_attrs_per_node must be positive")
    if args.shared_attr_combo_size <= 0:
        raise ValueError("shared_attr_combo_size must be positive")

    n_adj_rows, n_adj_cols, adj_indptr, adj_indices = load_csr_from_object_npy(args.adj_matrix)
    n_attr_rows, n_attrs, attr_indptr, attr_indices = load_csr_from_object_npy(args.attr_matrix)

    if n_adj_rows != n_adj_cols:
        raise ValueError(f"adjacency matrix is not square: {(n_adj_rows, n_adj_cols)}")
    if n_attr_rows != n_adj_rows:
        raise ValueError(
            f"node count mismatch between adjacency and attributes: {n_adj_rows} vs {n_attr_rows}"
        )
    num_nodes = n_adj_rows

    directed_edges, edge_stats = build_symmetrized_directed_edges(
        num_nodes, adj_indptr, adj_indices
    )
    if args.hyperedge_mode == "single-attr":
        hyperedges, hyper_stats = build_single_attribute_hyperedges(
            num_nodes=num_nodes,
            num_attrs=n_attrs,
            indptr=attr_indptr,
            indices=attr_indices,
            min_size=args.min_hyperedge_size,
            max_size=args.max_hyperedge_size,
            max_attrs_per_node=args.max_attrs_per_node,
        )
    else:
        adjacency = build_undirected_adjacency(num_nodes, directed_edges)
        hyperedges, hyper_stats = build_shared_attribute_component_hyperedges(
            num_nodes=num_nodes,
            num_attrs=n_attrs,
            indptr=attr_indptr,
            indices=attr_indices,
            adjacency=adjacency,
            min_size=args.min_hyperedge_size,
            max_size=args.max_hyperedge_size,
            min_attr_support=args.min_attr_support,
            max_attr_support=args.max_attr_support,
            top_k_attrs_per_node=args.top_k_attrs_per_node,
            combo_size=args.shared_attr_combo_size,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    edges_out = args.output_dir / args.edges_file_name
    hyperedges_out = args.output_dir / args.hyperedges_file_name
    summary_out = args.output_dir / args.summary_file_name

    if not args.skip_edge_output:
        write_edges(edges_out, num_nodes, directed_edges)
    write_hyperedges(hyperedges_out, hyperedges)

    summary_lines = [
        f"adj_matrix={args.adj_matrix}",
        f"attr_matrix={args.attr_matrix}",
        f"output_edges={edges_out if not args.skip_edge_output else 'skipped'}",
        f"output_hyperedges={hyperedges_out}",
        f"skip_edge_output={int(args.skip_edge_output)}",
        f"num_nodes={num_nodes}",
        f"adj_shape={n_adj_rows}x{n_adj_cols}",
        f"attr_shape={n_attr_rows}x{n_attrs}",
        f"min_hyperedge_size={args.min_hyperedge_size}",
        f"max_hyperedge_size={args.max_hyperedge_size}",
        f"hyperedge_mode={hyper_stats['hyperedge_mode']}",
        f"raw_directed_entries={edge_stats['raw_directed_entries']}",
        f"dropped_self_loops={edge_stats['dropped_self_loops']}",
        f"invalid_neighbors={edge_stats['invalid_neighbors']}",
        f"undirected_pairs={edge_stats['undirected_pairs']}",
        f"directed_edges_written={edge_stats['directed_edges_written']}",
        f"raw_attr_assignments={hyper_stats['raw_attr_assignments']}",
        f"duplicate_attr_entries={hyper_stats['duplicate_attr_entries']}",
        f"invalid_attr_ids={hyper_stats['invalid_attr_ids']}",
        f"hyperedges_written={hyper_stats['hyperedges_written']}",
        f"covered_nodes={hyper_stats['covered_nodes']}",
        f"coverage_ratio={hyper_stats['coverage_ratio']}",
        f"avg_incident_hyperedges_per_node={hyper_stats['avg_incident_hyperedges_per_node']}",
        f"avg_incident_hyperedges_per_covered_node={hyper_stats['avg_incident_hyperedges_per_covered_node']}",
        f"p90_incident_hyperedges_per_node={hyper_stats['p90_incident_hyperedges_per_node']}",
        f"max_incident_hyperedges_per_node={hyper_stats['max_incident_hyperedges_per_node']}",
        f"avg_hyperedge_size={hyper_stats['avg_hyperedge_size']}",
        f"p50_hyperedge_size={hyper_stats['p50_hyperedge_size']}",
        f"p90_hyperedge_size={hyper_stats['p90_hyperedge_size']}",
        f"max_hyperedge_size_observed={hyper_stats['max_hyperedge_size_observed']}",
    ]
    if args.hyperedge_mode == "single-attr":
        summary_lines.extend(
            [
                f"max_attrs_per_node={hyper_stats['max_attrs_per_node']}",
                f"capped_nodes={hyper_stats['capped_nodes']}",
                f"dropped_by_attr_cap={hyper_stats['dropped_by_attr_cap']}",
                f"candidate_attribute_hyperedges={hyper_stats['candidate_attribute_hyperedges']}",
                f"kept_before_dedup={hyper_stats['kept_before_dedup']}",
                f"dropped_small={hyper_stats['dropped_small']}",
                f"dropped_large={hyper_stats['dropped_large']}",
            ]
        )
    else:
        summary_lines.extend(
            [
                f"min_attr_support={hyper_stats['min_attr_support']}",
                f"max_attr_support={hyper_stats['max_attr_support']}",
                f"top_k_attrs_per_node={hyper_stats['top_k_attrs_per_node']}",
                f"shared_attr_combo_size={hyper_stats['shared_attr_combo_size']}",
                f"valid_attr_count={hyper_stats['valid_attr_count']}",
                f"nodes_with_enough_top_attrs={hyper_stats['nodes_with_enough_top_attrs']}",
                f"total_top_attrs_retained={hyper_stats['total_top_attrs_retained']}",
                f"candidate_combo_assignments={hyper_stats['candidate_combo_assignments']}",
                f"candidate_buckets={hyper_stats['candidate_buckets']}",
                f"candidate_buckets_small={hyper_stats['candidate_buckets_small']}",
                f"components_seen={hyper_stats['components_seen']}",
                f"components_kept_before_dedup={hyper_stats['components_kept_before_dedup']}",
                f"components_dropped_small={hyper_stats['components_dropped_small']}",
                f"components_dropped_large={hyper_stats['components_dropped_large']}",
                f"duplicate_hyperedges_dropped={hyper_stats['duplicate_hyperedges_dropped']}",
            ]
        )
    write_summary(summary_out, summary_lines)

    for line in summary_lines:
        print(line)


if __name__ == "__main__":
    main()
