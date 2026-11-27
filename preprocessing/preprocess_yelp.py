#!/usr/bin/env python3
"""Preprocess Yelp JSON into HTC edges/hyperedges inputs.

Construction:
  V: Yelp users (from yelp_academic_dataset_user.json)
  E: Symmetric friend graph from user friend links, written as two directed edges
     per undirected pair (u -> v and v -> u)
  H:
     - business-time mode: users who reviewed the same business in the same
       time window (business+month by default), optionally split by connected
       components on the friend graph.
     - business-combo mode: users with shared top-K business combos
       (default combo_size=3, IDF-ranked), optionally split by connected
       components on the friend graph.
     Then keep component sizes in [min_hyperedge_size, max_hyperedge_size]
     and dedupe identical node sets.

Generated files:
  - edges.txt
  - hyperedges.txt
  - hyperedge_business_time.txt

This script intentionally does not generate hyperedge_thresholds.txt.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
from array import array
from collections import defaultdict, deque
from itertools import combinations
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Optional, Sequence, Set, Tuple


OVER_LIMIT = object()


def _parse_edge_header(path: Path, header: str) -> Tuple[int, int]:
    if not header.startswith("#"):
        raise ValueError(f"{path} must start with '# <num_nodes> <num_edges>'")
    tokens = header[1:].strip().split()
    if len(tokens) != 2:
        raise ValueError(f"{path} header must be '# <num_nodes> <num_edges>'")
    try:
        num_nodes = int(tokens[0])
        num_edges = int(tokens[1])
    except ValueError as exc:
        raise ValueError(f"invalid edge header in {path}: {header.strip()}") from exc
    if num_nodes < 0 or num_edges < 0:
        raise ValueError(f"negative values in edge header for {path}: {header.strip()}")
    return num_nodes, num_edges


def _extract_friend_ids(raw_friends: object) -> List[str]:
    if not isinstance(raw_friends, str):
        return []
    text = raw_friends.strip()
    if not text or text == "None":
        return []
    return [token.strip() for token in text.split(",") if token.strip()]


def _parse_time_bucket(date_text: object, window: str) -> Optional[int]:
    if not isinstance(date_text, str) or len(date_text) < 7:
        return None
    try:
        year = int(date_text[0:4])
        month = int(date_text[5:7])
    except ValueError:
        return None
    if year <= 0 or month < 1 or month > 12:
        return None
    if window == "month":
        return year * 100 + month
    return year


def _format_time_bucket(bucket: int, window: str) -> str:
    if window == "month":
        year = bucket // 100
        month = bucket % 100
        return f"{year:04d}-{month:02d}"
    return str(bucket)


def _passes_star_filter(record: Dict[str, object], min_stars: float) -> bool:
    raw_stars = record.get("stars")
    try:
        stars = float(raw_stars)
    except (TypeError, ValueError):
        return False
    return stars >= min_stars


def _build_user_index(
    user_path: Path,
    user_limit: int,
    progress_every_users: int,
) -> Dict[str, int]:
    user_to_idx: Dict[str, int] = {}
    total_lines = 0
    parsed_users = 0
    duplicate_user_ids = 0

    with user_path.open("r", encoding="utf-8") as fin:
        for raw in fin:
            total_lines += 1
            line = raw.strip()
            if not line:
                continue
            record = json.loads(line)
            user_id = record.get("user_id")
            if not isinstance(user_id, str) or not user_id:
                continue
            if user_id in user_to_idx:
                duplicate_user_ids += 1
                continue
            user_to_idx[user_id] = len(user_to_idx)
            parsed_users += 1
            if progress_every_users > 0 and parsed_users % progress_every_users == 0:
                print(
                    f"[user-index] parsed_users={parsed_users}, "
                    f"total_lines={total_lines}"
                )
            if user_limit > 0 and parsed_users >= user_limit:
                break

    if not user_to_idx:
        raise ValueError(f"no user_id parsed from {user_path}")

    print(f"user_file={user_path}")
    print(f"user_index_size={len(user_to_idx)}")
    print(f"user_total_lines_scanned={total_lines}")
    print(f"user_duplicate_ids_skipped={duplicate_user_ids}")
    return user_to_idx


def _build_symmetric_friend_pairs_db(
    user_path: Path,
    user_to_idx: Dict[str, int],
    user_limit: int,
    keep_self_loops: bool,
    progress_every_users: int,
    db_path: Path,
) -> Tuple[int, int, int, int, int, int]:
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=OFF")
    cur.execute("PRAGMA synchronous=OFF")
    cur.execute("PRAGMA temp_store=FILE")
    cur.execute(
        "CREATE TABLE pairs (a INTEGER NOT NULL, b INTEGER NOT NULL, "
        "PRIMARY KEY(a, b)) WITHOUT ROWID"
    )

    users_scanned = 0
    unknown_friend_refs = 0
    duplicate_friend_refs = 0
    self_loops_dropped = 0
    relation_rows = 0

    batch: List[Tuple[int, int]] = []
    batch_cap = 50000

    with user_path.open("r", encoding="utf-8") as fin:
        for raw in fin:
            line = raw.strip()
            if not line:
                continue
            record = json.loads(line)
            user_id = record.get("user_id")
            if not isinstance(user_id, str):
                continue
            source_idx = user_to_idx.get(user_id)
            if source_idx is None:
                continue
            users_scanned += 1
            if user_limit > 0 and users_scanned > user_limit:
                break

            unique_dsts = set()
            for friend_id in _extract_friend_ids(record.get("friends")):
                friend_idx = user_to_idx.get(friend_id)
                if friend_idx is None:
                    unknown_friend_refs += 1
                    continue
                if not keep_self_loops and friend_idx == source_idx:
                    self_loops_dropped += 1
                    continue
                if friend_idx in unique_dsts:
                    duplicate_friend_refs += 1
                    continue
                unique_dsts.add(friend_idx)

            for friend_idx in unique_dsts:
                if source_idx <= friend_idx:
                    batch.append((source_idx, friend_idx))
                else:
                    batch.append((friend_idx, source_idx))
                relation_rows += 1

            if len(batch) >= batch_cap:
                cur.executemany("INSERT OR IGNORE INTO pairs(a, b) VALUES(?, ?)", batch)
                conn.commit()
                batch.clear()

            if progress_every_users > 0 and users_scanned % progress_every_users == 0:
                print(
                    f"[edge-db] users_scanned={users_scanned}, "
                    f"relation_rows={relation_rows}"
                )

    if batch:
        cur.executemany("INSERT OR IGNORE INTO pairs(a, b) VALUES(?, ?)", batch)
        conn.commit()
        batch.clear()

    pair_count = int(cur.execute("SELECT COUNT(*) FROM pairs").fetchone()[0])
    self_pair_count = int(
        cur.execute("SELECT COUNT(*) FROM pairs WHERE a = b").fetchone()[0]
    )
    directed_edge_count = (pair_count - self_pair_count) * 2 + self_pair_count
    conn.close()

    return (
        directed_edge_count,
        pair_count,
        users_scanned,
        unknown_friend_refs,
        duplicate_friend_refs,
        self_loops_dropped,
    )


def _write_edges_from_symmetric_db(
    db_path: Path,
    output_edges: Path,
    num_nodes: int,
    directed_edge_count: int,
) -> None:
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    query = (
        "SELECT src, dst FROM ("
        "  SELECT a AS src, b AS dst FROM pairs"
        "  UNION ALL "
        "  SELECT b AS src, a AS dst FROM pairs WHERE a != b"
        ") ORDER BY src, dst"
    )

    written = 0
    with output_edges.open("w", encoding="utf-8") as fout:
        fout.write(f"# {num_nodes} {directed_edge_count}\n")
        for src, dst in cur.execute(query):
            fout.write(f"{src} {dst}\n")
            written += 1
            if written % 2000000 == 0:
                print(f"[edge-write] written_edges={written}/{directed_edge_count}")

    conn.close()
    if written != directed_edge_count:
        raise RuntimeError(
            f"edge count mismatch: expected={directed_edge_count}, written={written}"
        )


def _build_undirected_csr_from_pairs_db(
    db_path: Path,
    num_nodes: int,
    progress_every_pairs: int,
) -> Tuple[array, array]:
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    degrees = array("I", [0]) * num_nodes
    scanned_pairs = 0
    for a, b in cur.execute("SELECT a, b FROM pairs"):
        scanned_pairs += 1
        degrees[a] += 1
        if a != b:
            degrees[b] += 1
        if progress_every_pairs > 0 and scanned_pairs % progress_every_pairs == 0:
            print(f"[csr-degree] scanned_pairs={scanned_pairs}")

    offsets = array("I", [0]) * (num_nodes + 1)
    running = 0
    for node in range(num_nodes):
        offsets[node] = running
        running += degrees[node]
    offsets[num_nodes] = running

    neighbors = array("I", [0]) * running
    write_ptr = array("I", offsets)
    scanned_pairs = 0
    for a, b in cur.execute("SELECT a, b FROM pairs"):
        scanned_pairs += 1
        pos_a = write_ptr[a]
        neighbors[pos_a] = b
        write_ptr[a] = pos_a + 1
        if a != b:
            pos_b = write_ptr[b]
            neighbors[pos_b] = a
            write_ptr[b] = pos_b + 1
        if progress_every_pairs > 0 and scanned_pairs % progress_every_pairs == 0:
            print(f"[csr-fill] scanned_pairs={scanned_pairs}")

    conn.close()
    print(f"[csr] undirected_pairs={scanned_pairs}, adjacency_entries={running}")
    return offsets, neighbors


def _build_undirected_csr_from_existing_edges(
    edges_path: Path,
    expected_num_nodes: int,
    progress_every_edges: int,
) -> Tuple[array, array, int]:
    with edges_path.open("r", encoding="utf-8") as fin:
        header = fin.readline()
        if not header:
            raise ValueError(f"empty edges file: {edges_path}")
        num_nodes, declared_edges = _parse_edge_header(edges_path, header)
        if num_nodes != expected_num_nodes:
            raise ValueError(
                f"{edges_path} node count {num_nodes} != user index size {expected_num_nodes}"
            )

        degrees = array("I", [0]) * num_nodes
        scanned_edges = 0
        for lineno, raw in enumerate(fin, start=2):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"{edges_path}:{lineno} invalid edge line: {line}")
            src = int(parts[0])
            dst = int(parts[1])
            if src < 0 or src >= num_nodes or dst < 0 or dst >= num_nodes:
                raise ValueError(f"{edges_path}:{lineno} node id out of range: {line}")
            degrees[src] += 1
            scanned_edges += 1
            if progress_every_edges > 0 and scanned_edges % progress_every_edges == 0:
                print(f"[csr-degree-reuse] scanned_edges={scanned_edges}")

    if scanned_edges != declared_edges:
        raise ValueError(
            f"{edges_path} header edge count={declared_edges}, actual lines={scanned_edges}"
        )

    offsets = array("I", [0]) * (num_nodes + 1)
    running = 0
    for node in range(num_nodes):
        offsets[node] = running
        running += degrees[node]
    offsets[num_nodes] = running

    neighbors = array("I", [0]) * running
    write_ptr = array("I", offsets)
    with edges_path.open("r", encoding="utf-8") as fin:
        _ = fin.readline()
        filled_edges = 0
        for raw in fin:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            src = int(parts[0])
            dst = int(parts[1])
            pos = write_ptr[src]
            neighbors[pos] = dst
            write_ptr[src] = pos + 1
            filled_edges += 1
            if progress_every_edges > 0 and filled_edges % progress_every_edges == 0:
                print(f"[csr-fill-reuse] filled_edges={filled_edges}")

    print(f"[csr-reuse] directed_edges={declared_edges}, adjacency_entries={running}")
    return offsets, neighbors, declared_edges


def _read_existing_edge_count(
    edges_path: Path,
    expected_num_nodes: int,
) -> int:
    with edges_path.open("r", encoding="utf-8") as fin:
        header = fin.readline()
        if not header:
            raise ValueError(f"empty edges file: {edges_path}")
    num_nodes, declared_edges = _parse_edge_header(edges_path, header)
    if num_nodes != expected_num_nodes:
        raise ValueError(
            f"{edges_path} node count {num_nodes} != user index size {expected_num_nodes}"
        )
    return declared_edges


def _collect_active_review_users(
    review_path: Path,
    user_to_idx: Dict[str, int],
    time_window: str,
    min_stars: float,
    max_windows_per_user: int,
    review_limit: int,
    progress_every_reviews: int,
) -> Tuple[Optional[Set[int]], int, int, int, int, int, int, int, int]:
    if max_windows_per_user <= 0:
        return None, 0, 0, 0, 0, 0, 0, 0, 0

    user_windows: Dict[int, object] = {}
    business_to_idx: Dict[str, int] = {}
    scanned_reviews = 0
    quality_reviews = 0
    unknown_users = 0
    invalid_dates = 0
    duplicate_window_hits = 0
    overflow_user_hits = 0
    missing_or_low_stars = 0

    with review_path.open("r", encoding="utf-8") as fin:
        for raw in fin:
            if review_limit > 0 and scanned_reviews >= review_limit:
                break
            line = raw.strip()
            if not line:
                continue
            scanned_reviews += 1
            record = json.loads(line)

            if not _passes_star_filter(record, min_stars):
                missing_or_low_stars += 1
                continue

            user_id = record.get("user_id")
            business_id = record.get("business_id")
            if not isinstance(user_id, str) or not isinstance(business_id, str):
                continue

            user_idx = user_to_idx.get(user_id)
            if user_idx is None:
                unknown_users += 1
                continue

            bucket = _parse_time_bucket(record.get("date"), time_window)
            if bucket is None:
                invalid_dates += 1
                continue

            business_idx = business_to_idx.get(business_id)
            if business_idx is None:
                business_idx = len(business_to_idx)
                business_to_idx[business_id] = business_idx

            quality_reviews += 1
            state = user_windows.get(user_idx)
            if state is OVER_LIMIT:
                overflow_user_hits += 1
            elif state is None:
                user_windows[user_idx] = {(business_idx, bucket)}
            else:
                windows = state
                key = (business_idx, bucket)
                if key in windows:
                    duplicate_window_hits += 1
                elif len(windows) < max_windows_per_user:
                    windows.add(key)
                else:
                    user_windows[user_idx] = OVER_LIMIT
                    overflow_user_hits += 1

            if progress_every_reviews > 0 and scanned_reviews % progress_every_reviews == 0:
                print(
                    f"[review-activity] scanned_reviews={scanned_reviews}, "
                    f"quality_reviews={quality_reviews}, tracked_users={len(user_windows)}"
                )

    active_users = {user_idx for user_idx, state in user_windows.items() if state is not OVER_LIMIT}
    overflow_users = sum(1 for state in user_windows.values() if state is OVER_LIMIT)
    return (
        active_users,
        scanned_reviews,
        quality_reviews,
        unknown_users,
        invalid_dates,
        duplicate_window_hits,
        overflow_user_hits,
        overflow_users,
        missing_or_low_stars,
    )


def _collect_hyperedge_groups(
    review_path: Path,
    user_to_idx: Dict[str, int],
    time_window: str,
    min_stars: float,
    active_review_users: Optional[Set[int]],
    review_limit: int,
    progress_every_reviews: int,
) -> Tuple[
    Dict[Tuple[int, int], Set[int]],
    List[str],
    int,
    int,
    int,
    int,
    int,
    int,
    int,
]:
    groups: Dict[Tuple[int, int], Set[int]] = {}
    business_to_idx: Dict[str, int] = {}
    business_ids: List[str] = []
    scanned_reviews = 0
    valid_reviews = 0
    unknown_users = 0
    invalid_dates = 0
    inactive_users = 0
    missing_or_low_stars = 0
    duplicate_membership_hits = 0

    with review_path.open("r", encoding="utf-8") as fin:
        for raw in fin:
            if review_limit > 0 and scanned_reviews >= review_limit:
                break
            line = raw.strip()
            if not line:
                continue
            scanned_reviews += 1

            record = json.loads(line)
            if not _passes_star_filter(record, min_stars):
                missing_or_low_stars += 1
                continue

            user_id = record.get("user_id")
            business_id = record.get("business_id")
            if not isinstance(user_id, str) or not isinstance(business_id, str):
                continue

            user_idx = user_to_idx.get(user_id)
            if user_idx is None:
                unknown_users += 1
                continue
            if active_review_users is not None and user_idx not in active_review_users:
                inactive_users += 1
                continue

            bucket = _parse_time_bucket(record.get("date"), time_window)
            if bucket is None:
                invalid_dates += 1
                continue

            business_idx = business_to_idx.get(business_id)
            if business_idx is None:
                business_idx = len(business_ids)
                business_to_idx[business_id] = business_idx
                business_ids.append(business_id)

            key = (business_idx, bucket)
            members = groups.get(key)
            if members is None:
                groups[key] = {user_idx}
            else:
                before = len(members)
                members.add(user_idx)
                if len(members) == before:
                    duplicate_membership_hits += 1

            valid_reviews += 1
            if progress_every_reviews > 0 and valid_reviews % progress_every_reviews == 0:
                print(
                    f"[review-group] valid_reviews={valid_reviews}, "
                    f"groups={len(groups)}, businesses={len(business_ids)}"
                )

    return (
        groups,
        business_ids,
        scanned_reviews,
        valid_reviews,
        unknown_users,
        invalid_dates,
        duplicate_membership_hits,
        inactive_users,
        missing_or_low_stars,
    )


def _collect_active_user_businesses(
    review_path: Path,
    user_to_idx: Dict[str, int],
    min_stars: float,
    max_businesses_per_user: int,
    review_limit: int,
    progress_every_reviews: int,
) -> Tuple[Dict[int, Set[int]], List[str], Dict[str, int]]:
    if max_businesses_per_user < 0:
        raise ValueError("max_businesses_per_user must be >= 0")

    user_businesses: Dict[int, object] = {}
    business_to_idx: Dict[str, int] = {}
    business_ids: List[str] = []
    scanned_reviews = 0
    quality_reviews = 0
    unknown_users = 0
    missing_or_low_stars = 0
    duplicate_user_business_hits = 0
    overflow_user_hits = 0

    with review_path.open("r", encoding="utf-8") as fin:
        for raw in fin:
            if review_limit > 0 and scanned_reviews >= review_limit:
                break
            line = raw.strip()
            if not line:
                continue
            scanned_reviews += 1
            record = json.loads(line)

            if not _passes_star_filter(record, min_stars):
                missing_or_low_stars += 1
                continue

            user_id = record.get("user_id")
            business_id = record.get("business_id")
            if not isinstance(user_id, str) or not isinstance(business_id, str):
                continue

            user_idx = user_to_idx.get(user_id)
            if user_idx is None:
                unknown_users += 1
                continue

            business_idx = business_to_idx.get(business_id)
            if business_idx is None:
                business_idx = len(business_ids)
                business_to_idx[business_id] = business_idx
                business_ids.append(business_id)

            quality_reviews += 1
            state = user_businesses.get(user_idx)
            if state is OVER_LIMIT:
                overflow_user_hits += 1
            elif state is None:
                user_businesses[user_idx] = {business_idx}
            else:
                businesses = state
                before = len(businesses)
                businesses.add(business_idx)
                if len(businesses) == before:
                    duplicate_user_business_hits += 1
                elif max_businesses_per_user > 0 and len(businesses) > max_businesses_per_user:
                    user_businesses[user_idx] = OVER_LIMIT
                    overflow_user_hits += 1

            if progress_every_reviews > 0 and scanned_reviews % progress_every_reviews == 0:
                print(
                    f"[review-user-business] scanned_reviews={scanned_reviews}, "
                    f"quality_reviews={quality_reviews}, tracked_users={len(user_businesses)}, "
                    f"business_count={len(business_ids)}"
                )

    active_user_businesses: Dict[int, Set[int]] = {}
    overflow_review_users = 0
    for user_idx, state in user_businesses.items():
        if state is OVER_LIMIT:
            overflow_review_users += 1
            continue
        active_user_businesses[user_idx] = state

    stats = {
        "scanned_reviews": scanned_reviews,
        "quality_reviews": quality_reviews,
        "unknown_users": unknown_users,
        "missing_or_low_stars": missing_or_low_stars,
        "duplicate_user_business_hits": duplicate_user_business_hits,
        "overflow_user_hits": overflow_user_hits,
        "overflow_review_users": overflow_review_users,
    }
    return active_user_businesses, business_ids, stats


def _build_shared_business_combo_hyperedges(
    active_user_businesses: Dict[int, Set[int]],
    business_ids: Sequence[str],
    offsets: Optional[array],
    neighbors: Optional[array],
    use_friend_components: bool,
    min_hyperedge_size: int,
    max_hyperedge_size: int,
    min_business_support: int,
    max_business_support: int,
    top_k_businesses_per_user: int,
    business_combo_size: int,
    progress_every_groups: int,
) -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], Tuple[int, ...]], Dict[str, int]]:
    if top_k_businesses_per_user <= 0:
        raise ValueError("top_k_businesses_per_user must be positive")
    if business_combo_size <= 0:
        raise ValueError("business_combo_size must be positive")
    if business_combo_size > top_k_businesses_per_user:
        raise ValueError("business_combo_size cannot exceed top_k_businesses_per_user")
    if min_business_support <= 0:
        raise ValueError("min_business_support must be positive")
    if max_business_support < min_business_support:
        raise ValueError("max_business_support must be >= min_business_support")
    if use_friend_components and (offsets is None or neighbors is None):
        raise RuntimeError("friend components requested but adjacency is unavailable")

    business_support: Dict[int, int] = {}
    total_business_memberships = 0
    for businesses in active_user_businesses.values():
        total_business_memberships += len(businesses)
        for bid in businesses:
            business_support[bid] = business_support.get(bid, 0) + 1

    valid_business_count = 0
    for support in business_support.values():
        if min_business_support <= support <= max_business_support:
            valid_business_count += 1

    num_active_users = len(active_user_businesses)
    business_idf: Dict[int, float] = {}
    for bid, support in business_support.items():
        business_idf[bid] = math.log(float(num_active_users + 1) / float(support + 1))

    buckets: DefaultDict[Tuple[int, ...], List[int]] = defaultdict(list)
    nodes_with_enough_top_businesses = 0
    total_top_businesses_retained = 0
    candidate_combo_assignments = 0
    users_scanned_for_combo = 0

    for user_idx, businesses in active_user_businesses.items():
        users_scanned_for_combo += 1
        filtered = [
            bid
            for bid in businesses
            if min_business_support <= business_support[bid] <= max_business_support
        ]
        if not filtered:
            continue
        filtered.sort(key=lambda bid: (-business_idf[bid], bid))
        top_businesses = sorted(filtered[:top_k_businesses_per_user])
        total_top_businesses_retained += len(top_businesses)
        if len(top_businesses) < business_combo_size:
            continue
        nodes_with_enough_top_businesses += 1
        for combo in combinations(top_businesses, business_combo_size):
            buckets[combo].append(user_idx)
            candidate_combo_assignments += 1

        if progress_every_groups > 0 and users_scanned_for_combo % progress_every_groups == 0:
            print(
                f"[combo-build] users_scanned={users_scanned_for_combo}/{len(active_user_businesses)}, "
                f"candidate_buckets={len(buckets)}"
            )

    candidate_buckets = len(buckets)
    candidate_buckets_small = 0
    components_seen = 0
    components_dropped_small = 0
    components_dropped_large = 0
    duplicate_hyperedges_dropped = 0
    groups_scanned = 0
    groups_small_prefilter = 0

    dedup_hyperedge_set: Set[Tuple[int, ...]] = set()
    hyperedge_origin_combo: Dict[Tuple[int, ...], Tuple[int, ...]] = {}

    for combo, nodes in buckets.items():
        groups_scanned += 1
        bucket_nodes = sorted(set(nodes))
        if len(bucket_nodes) < min_hyperedge_size:
            candidate_buckets_small += 1
            groups_small_prefilter += 1
            if progress_every_groups > 0 and groups_scanned % progress_every_groups == 0:
                print(
                    f"[combo-split] groups_scanned={groups_scanned}/{candidate_buckets}, "
                    f"hyperedges_so_far={len(dedup_hyperedge_set)}"
                )
            continue

        component_lists: List[List[int]]
        if use_friend_components:
            bucket_set = set(bucket_nodes)
            visited: Set[int] = set()
            component_lists = []
            for start in bucket_nodes:
                if start in visited:
                    continue
                queue = deque([start])
                visited.add(start)
                component: List[int] = []
                while queue:
                    node = queue.popleft()
                    component.append(node)
                    begin = offsets[node]
                    end = offsets[node + 1]
                    for idx in range(begin, end):
                        nbr = neighbors[idx]
                        if nbr not in bucket_set or nbr in visited:
                            continue
                        visited.add(nbr)
                        queue.append(nbr)
                component_lists.append(component)
        else:
            component_lists = [bucket_nodes]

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

            if component_tuple in dedup_hyperedge_set:
                duplicate_hyperedges_dropped += 1
                continue
            dedup_hyperedge_set.add(component_tuple)
            hyperedge_origin_combo[component_tuple] = combo

        if progress_every_groups > 0 and groups_scanned % progress_every_groups == 0:
            print(
                f"[combo-split] groups_scanned={groups_scanned}/{candidate_buckets}, "
                f"hyperedges_so_far={len(dedup_hyperedge_set)}"
            )

    hyperedges = sorted(dedup_hyperedge_set)
    stats = {
        "groups_scanned": groups_scanned,
        "groups_small_prefilter": groups_small_prefilter,
        "components_seen": components_seen,
        "components_dropped_small": components_dropped_small,
        "components_dropped_large": components_dropped_large,
        "duplicate_hyperedges_dropped": duplicate_hyperedges_dropped,
        "candidate_buckets": candidate_buckets,
        "candidate_buckets_small": candidate_buckets_small,
        "active_users": len(active_user_businesses),
        "business_count": len(business_ids),
        "valid_business_count": valid_business_count,
        "total_business_memberships": total_business_memberships,
        "nodes_with_enough_top_businesses": nodes_with_enough_top_businesses,
        "total_top_businesses_retained": total_top_businesses_retained,
        "candidate_combo_assignments": candidate_combo_assignments,
    }
    return hyperedges, hyperedge_origin_combo, stats


def _split_groups_by_friend_components(
    groups: Dict[Tuple[int, int], Set[int]],
    offsets: array,
    neighbors: array,
    min_hyperedge_size: int,
    max_hyperedge_size: int,
    progress_every_groups: int,
) -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], Tuple[int, int]], Dict[str, int]]:
    dedup_hyperedge_set: Set[Tuple[int, ...]] = set()
    hyperedge_origin: Dict[Tuple[int, ...], Tuple[int, int]] = {}

    groups_small_prefilter = 0
    components_seen = 0
    components_dropped_small = 0
    components_dropped_large = 0
    duplicate_hyperedges_dropped = 0
    groups_scanned = 0

    for group_key, members in groups.items():
        groups_scanned += 1
        bucket_nodes = sorted(members)
        if len(bucket_nodes) < min_hyperedge_size:
            groups_small_prefilter += 1
            if progress_every_groups > 0 and groups_scanned % progress_every_groups == 0:
                print(
                    f"[component-split] groups_scanned={groups_scanned}/{len(groups)}, "
                    f"hyperedges_so_far={len(dedup_hyperedge_set)}"
                )
            continue

        bucket_set = set(bucket_nodes)
        visited: Set[int] = set()

        for start in bucket_nodes:
            if start in visited:
                continue

            queue = deque([start])
            visited.add(start)
            component: List[int] = []
            while queue:
                node = queue.popleft()
                component.append(node)
                begin = offsets[node]
                end = offsets[node + 1]
                for idx in range(begin, end):
                    nbr = neighbors[idx]
                    if nbr not in bucket_set or nbr in visited:
                        continue
                    visited.add(nbr)
                    queue.append(nbr)

            components_seen += 1
            component_tuple = tuple(sorted(component))
            comp_size = len(component_tuple)
            if comp_size < min_hyperedge_size:
                components_dropped_small += 1
                continue
            if comp_size > max_hyperedge_size:
                components_dropped_large += 1
                continue

            if component_tuple in dedup_hyperedge_set:
                duplicate_hyperedges_dropped += 1
                continue
            dedup_hyperedge_set.add(component_tuple)
            hyperedge_origin[component_tuple] = group_key

        if progress_every_groups > 0 and groups_scanned % progress_every_groups == 0:
            print(
                f"[component-split] groups_scanned={groups_scanned}/{len(groups)}, "
                f"hyperedges_so_far={len(dedup_hyperedge_set)}"
            )

    hyperedges = sorted(dedup_hyperedge_set)
    stats = {
        "groups_scanned": groups_scanned,
        "groups_small_prefilter": groups_small_prefilter,
        "components_seen": components_seen,
        "components_dropped_small": components_dropped_small,
        "components_dropped_large": components_dropped_large,
        "duplicate_hyperedges_dropped": duplicate_hyperedges_dropped,
    }
    return hyperedges, hyperedge_origin, stats


def _build_hyperedges_without_friend_components(
    groups: Dict[Tuple[int, int], Set[int]],
    min_hyperedge_size: int,
    max_hyperedge_size: int,
    progress_every_groups: int,
) -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], Tuple[int, int]], Dict[str, int]]:
    dedup_hyperedge_set: Set[Tuple[int, ...]] = set()
    hyperedge_origin: Dict[Tuple[int, ...], Tuple[int, int]] = {}

    groups_scanned = 0
    groups_small_prefilter = 0
    groups_dropped_large = 0
    duplicate_hyperedges_dropped = 0

    for group_key, members in groups.items():
        groups_scanned += 1
        size = len(members)
        if size < min_hyperedge_size:
            groups_small_prefilter += 1
            if progress_every_groups > 0 and groups_scanned % progress_every_groups == 0:
                print(
                    f"[group-filter] groups_scanned={groups_scanned}/{len(groups)}, "
                    f"hyperedges_so_far={len(dedup_hyperedge_set)}"
                )
            continue
        if size > max_hyperedge_size:
            groups_dropped_large += 1
            if progress_every_groups > 0 and groups_scanned % progress_every_groups == 0:
                print(
                    f"[group-filter] groups_scanned={groups_scanned}/{len(groups)}, "
                    f"hyperedges_so_far={len(dedup_hyperedge_set)}"
                )
            continue

        hyperedge = tuple(sorted(members))
        if hyperedge in dedup_hyperedge_set:
            duplicate_hyperedges_dropped += 1
        else:
            dedup_hyperedge_set.add(hyperedge)
            hyperedge_origin[hyperedge] = group_key

        if progress_every_groups > 0 and groups_scanned % progress_every_groups == 0:
            print(
                f"[group-filter] groups_scanned={groups_scanned}/{len(groups)}, "
                f"hyperedges_so_far={len(dedup_hyperedge_set)}"
            )

    hyperedges = sorted(dedup_hyperedge_set)
    stats = {
        "groups_scanned": groups_scanned,
        "groups_small_prefilter": groups_small_prefilter,
        "components_seen": groups_scanned - groups_small_prefilter,
        "components_dropped_small": 0,
        "components_dropped_large": groups_dropped_large,
        "duplicate_hyperedges_dropped": duplicate_hyperedges_dropped,
    }
    return hyperedges, hyperedge_origin, stats


def _write_hyperedges(
    output_hyperedges: Path,
    output_hyperedge_map: Path,
    hyperedges: Sequence[Tuple[int, ...]],
    map_header: str,
    map_rows: Sequence[str],
) -> None:
    if len(map_rows) != len(hyperedges):
        raise ValueError(
            f"map row count mismatch: map_rows={len(map_rows)}, hyperedges={len(hyperedges)}"
        )
    tmp_hyper_body = output_hyperedges.with_suffix(output_hyperedges.suffix + ".tmp_body")
    tmp_map_body = output_hyperedge_map.with_suffix(output_hyperedge_map.suffix + ".tmp_body")

    with tmp_hyper_body.open("w", encoding="utf-8") as f_hyper:
        with tmp_map_body.open("w", encoding="utf-8") as f_map:
            for idx, nodes in enumerate(hyperedges):
                f_hyper.write(" ".join(str(v) for v in nodes))
                f_hyper.write("\n")
                f_map.write(f"{map_rows[idx]}\n")

    with output_hyperedges.open("w", encoding="utf-8") as f_out:
        f_out.write(f"# {len(hyperedges)}\n")
        with tmp_hyper_body.open("r", encoding="utf-8") as f_in:
            for line in f_in:
                f_out.write(line)

    with output_hyperedge_map.open("w", encoding="utf-8") as f_out:
        f_out.write(f"{map_header}\n")
        with tmp_map_body.open("r", encoding="utf-8") as f_in:
            for line in f_in:
                f_out.write(line)

    tmp_hyper_body.unlink(missing_ok=True)
    tmp_map_body.unlink(missing_ok=True)


def _hyperedge_size_stats(hyperedges: Sequence[Tuple[int, ...]]) -> Tuple[int, int, float]:
    if not hyperedges:
        return 0, 0, 0.0
    memberships = 0
    max_size = 0
    for h in hyperedges:
        memberships += len(h)
        if len(h) > max_size:
            max_size = len(h)
    return memberships, max_size, float(memberships) / float(len(hyperedges))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess Yelp dataset into HTC edges/hyperedges. "
            "Ordinary edges use forced-symmetric friend graph. "
            "Hyperedges support either business-time groups or shared-business-combo groups."
        )
    )
    parser.add_argument(
        "--user-file",
        type=Path,
        default=Path("data/Yelp/yelp_academic_dataset_user.json"),
        help="Path to yelp_academic_dataset_user.json.",
    )
    parser.add_argument(
        "--review-file",
        type=Path,
        default=Path("data/Yelp/yelp_academic_dataset_review.json"),
        help="Path to yelp_academic_dataset_review.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/Yelp"),
        help="Output directory for edges.txt/hyperedges.txt.",
    )
    parser.add_argument(
        "--hyperedge-mode",
        type=str,
        choices=("business-time", "business-combo"),
        default="business-combo",
        help=(
            "Hyperedge construction mode: "
            "'business-time' (legacy) or 'business-combo' (long-term shared interests)."
        ),
    )
    parser.add_argument(
        "--time-window",
        type=str,
        choices=("month", "year"),
        default="month",
        help="Only for business-time mode: time window granularity. Default: month.",
    )
    parser.add_argument(
        "--min-hyperedge-size",
        type=int,
        default=5,
        help="Minimum component size kept in a hyperedge.",
    )
    parser.add_argument(
        "--max-hyperedge-size",
        type=int,
        default=25,
        help="Maximum component size kept in a hyperedge.",
    )
    parser.add_argument(
        "--min-stars",
        type=float,
        default=5.0,
        help="Keep review rows with stars >= this value when building hyperedges.",
    )
    parser.add_argument(
        "--max-windows-per-user",
        type=int,
        default=30,
        help=(
            "Only for business-time mode: drop users from hyperedge construction if they appear in more than "
            "this many distinct business-time windows after the star filter. "
            "Use 0 to disable."
        ),
    )
    parser.add_argument(
        "--max-businesses-per-user",
        type=int,
        default=30,
        help=(
            "Only for business-combo mode: drop users if they have more than this many distinct "
            "businesses after star filter. Use 0 to disable."
        ),
    )
    parser.add_argument(
        "--top-k-businesses-per-user",
        type=int,
        default=30,
        help="Only for business-combo mode: keep top-K businesses by IDF per user.",
    )
    parser.add_argument(
        "--business-combo-size",
        type=int,
        default=3,
        help="Only for business-combo mode: combo size for shared-business buckets.",
    )
    parser.add_argument(
        "--min-business-support",
        type=int,
        default=3,
        help="Only for business-combo mode: minimum global business support.",
    )
    parser.add_argument(
        "--max-business-support",
        type=int,
        default=100,
        help="Only for business-combo mode: maximum global business support.",
    )
    parser.add_argument(
        "--keep-self-loops",
        action="store_true",
        help="Keep self-loop friend edges u->u. Default drops self-loops.",
    )
    parser.add_argument(
        "--reuse-existing-edges",
        action="store_true",
        help=(
            "Reuse output-dir/edges.txt to build friend adjacency and skip "
            "rebuilding edges from user.json."
        ),
    )
    parser.add_argument(
        "--disable-friend-components",
        action="store_true",
        help=(
            "Disable friend-component split. Hyperedges are built directly "
            "from candidate groups with size filtering and dedup."
        ),
    )
    parser.add_argument(
        "--user-limit",
        type=int,
        default=0,
        help="Debug limit for parsed users (0 means no limit).",
    )
    parser.add_argument(
        "--review-limit",
        type=int,
        default=0,
        help="Debug limit for parsed reviews (0 means no limit).",
    )
    parser.add_argument(
        "--progress-every-users",
        type=int,
        default=100000,
        help="Progress print interval for user-file scans (0 disables).",
    )
    parser.add_argument(
        "--progress-every-reviews",
        type=int,
        default=1000000,
        help="Progress print interval for review-file scan (0 disables).",
    )
    parser.add_argument(
        "--progress-every-pairs",
        type=int,
        default=2000000,
        help="Progress print interval while building friend CSR from pairs DB.",
    )
    parser.add_argument(
        "--progress-every-groups",
        type=int,
        default=50000,
        help="Progress print interval while splitting candidate groups.",
    )
    args = parser.parse_args()

    if args.min_hyperedge_size < 3:
        raise ValueError("--min-hyperedge-size must be >= 3")
    if args.max_hyperedge_size < args.min_hyperedge_size:
        raise ValueError("--max-hyperedge-size must be >= --min-hyperedge-size")
    if args.min_stars < 0.0:
        raise ValueError("--min-stars must be non-negative")
    if args.max_windows_per_user < 0:
        raise ValueError("--max-windows-per-user must be >= 0")
    if args.max_businesses_per_user < 0:
        raise ValueError("--max-businesses-per-user must be >= 0")
    if args.top_k_businesses_per_user <= 0:
        raise ValueError("--top-k-businesses-per-user must be positive")
    if args.business_combo_size <= 0:
        raise ValueError("--business-combo-size must be positive")
    if args.business_combo_size > args.top_k_businesses_per_user:
        raise ValueError("--business-combo-size must be <= --top-k-businesses-per-user")
    if args.min_business_support <= 0:
        raise ValueError("--min-business-support must be positive")
    if args.max_business_support < args.min_business_support:
        raise ValueError("--max-business-support must be >= --min-business-support")

    user_to_idx = _build_user_index(
        args.user_file,
        args.user_limit,
        args.progress_every_users,
    )
    num_nodes = len(user_to_idx)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    edges_out = args.output_dir / "edges.txt"
    hyperedges_out = args.output_dir / "hyperedges.txt"
    hyperedge_map_out = args.output_dir / "hyperedge_business_time.txt"
    edge_db_path: Optional[Path] = None
    need_friend_components = not args.disable_friend_components
    offsets: Optional[array] = None
    neighbors: Optional[array] = None

    if args.reuse_existing_edges:
        if not edges_out.exists():
            raise ValueError(
                f"--reuse-existing-edges is set but {edges_out} does not exist"
            )
        if need_friend_components:
            offsets, neighbors, edge_count = _build_undirected_csr_from_existing_edges(
                edges_out,
                num_nodes,
                args.progress_every_pairs,
            )
        else:
            edge_count = _read_existing_edge_count(edges_out, num_nodes)
        undirected_pair_count = edge_count // 2
        edge_users_scanned = -1
        unknown_friend_refs = -1
        duplicate_friend_refs = -1
        self_loops_dropped = -1
    else:
        edge_db_path = args.output_dir / f"_tmp_yelp_friend_pairs_{os.getpid()}.sqlite3"
        (
            edge_count,
            undirected_pair_count,
            edge_users_scanned,
            unknown_friend_refs,
            duplicate_friend_refs,
            self_loops_dropped,
        ) = _build_symmetric_friend_pairs_db(
            args.user_file,
            user_to_idx,
            args.user_limit,
            args.keep_self_loops,
            args.progress_every_users,
            edge_db_path,
        )

        _write_edges_from_symmetric_db(
            edge_db_path,
            edges_out,
            num_nodes,
            edge_count,
        )

        if need_friend_components:
            offsets, neighbors = _build_undirected_csr_from_pairs_db(
                edge_db_path,
                num_nodes,
                args.progress_every_pairs,
            )

    activity_scanned_reviews = -1
    activity_quality_reviews = -1
    activity_unknown_users = -1
    activity_invalid_dates = -1
    duplicate_window_hits = -1
    overflow_user_hits = -1
    overflow_review_users = -1
    activity_missing_or_low_stars = -1
    active_review_users: Optional[Set[int]] = None

    scanned_reviews = -1
    valid_reviews = -1
    unknown_users = -1
    invalid_dates = -1
    duplicate_membership_hits = -1
    inactive_users = -1
    missing_or_low_stars = -1
    business_ids: List[str] = []
    groups_count_total = 0
    map_header = "#"
    map_rows: List[str] = []

    if args.hyperedge_mode == "business-time":
        (
            active_review_users,
            activity_scanned_reviews,
            activity_quality_reviews,
            activity_unknown_users,
            activity_invalid_dates,
            duplicate_window_hits,
            overflow_user_hits,
            overflow_review_users,
            activity_missing_or_low_stars,
        ) = _collect_active_review_users(
            args.review_file,
            user_to_idx,
            args.time_window,
            args.min_stars,
            args.max_windows_per_user,
            args.review_limit,
            args.progress_every_reviews,
        )

        (
            groups,
            business_ids,
            scanned_reviews,
            valid_reviews,
            unknown_users,
            invalid_dates,
            duplicate_membership_hits,
            inactive_users,
            missing_or_low_stars,
        ) = _collect_hyperedge_groups(
            args.review_file,
            user_to_idx,
            args.time_window,
            args.min_stars,
            active_review_users,
            args.review_limit,
            args.progress_every_reviews,
        )

        if need_friend_components:
            if offsets is None or neighbors is None:
                raise RuntimeError("friend components requested but adjacency is unavailable")
            hyperedges, hyperedge_origin, comp_stats = _split_groups_by_friend_components(
                groups,
                offsets,
                neighbors,
                args.min_hyperedge_size,
                args.max_hyperedge_size,
                args.progress_every_groups,
            )
            hyperedge_mode = "business-time + friend-components + dedup"
        else:
            hyperedges, hyperedge_origin, comp_stats = _build_hyperedges_without_friend_components(
                groups,
                args.min_hyperedge_size,
                args.max_hyperedge_size,
                args.progress_every_groups,
            )
            hyperedge_mode = "business-time (no friend-components) + dedup"

        groups_count_total = len(groups)
        map_header = "# hyperedge_index business_id time_bucket hyperedge_size"
        for idx, nodes in enumerate(hyperedges):
            business_idx, bucket = hyperedge_origin[nodes]
            map_rows.append(
                f"{idx} {business_ids[business_idx]} "
                f"{_format_time_bucket(bucket, args.time_window)} {len(nodes)}"
            )
    else:
        (
            active_user_businesses,
            business_ids,
            business_activity_stats,
        ) = _collect_active_user_businesses(
            args.review_file,
            user_to_idx,
            args.min_stars,
            args.max_businesses_per_user,
            args.review_limit,
            args.progress_every_reviews,
        )
        scanned_reviews = business_activity_stats["scanned_reviews"]
        valid_reviews = business_activity_stats["quality_reviews"]
        unknown_users = business_activity_stats["unknown_users"]
        missing_or_low_stars = business_activity_stats["missing_or_low_stars"]
        duplicate_membership_hits = business_activity_stats["duplicate_user_business_hits"]
        overflow_user_hits = business_activity_stats["overflow_user_hits"]
        overflow_review_users = business_activity_stats["overflow_review_users"]
        activity_scanned_reviews = scanned_reviews
        activity_quality_reviews = valid_reviews
        activity_unknown_users = unknown_users
        activity_missing_or_low_stars = missing_or_low_stars

        hyperedges, hyperedge_origin_combo, comp_stats = _build_shared_business_combo_hyperedges(
            active_user_businesses=active_user_businesses,
            business_ids=business_ids,
            offsets=offsets,
            neighbors=neighbors,
            use_friend_components=need_friend_components,
            min_hyperedge_size=args.min_hyperedge_size,
            max_hyperedge_size=args.max_hyperedge_size,
            min_business_support=args.min_business_support,
            max_business_support=args.max_business_support,
            top_k_businesses_per_user=args.top_k_businesses_per_user,
            business_combo_size=args.business_combo_size,
            progress_every_groups=args.progress_every_groups,
        )
        groups_count_total = comp_stats["candidate_buckets"]
        if need_friend_components:
            hyperedge_mode = "business-combo + friend-components + dedup"
        else:
            hyperedge_mode = "business-combo (no friend-components) + dedup"
        map_header = "# hyperedge_index business_combo_business_ids hyperedge_size"
        for idx, nodes in enumerate(hyperedges):
            combo = hyperedge_origin_combo[nodes]
            combo_text = ",".join(business_ids[bid] for bid in combo)
            map_rows.append(f"{idx} {combo_text} {len(nodes)}")

    _write_hyperedges(
        hyperedges_out,
        hyperedge_map_out,
        hyperedges,
        map_header,
        map_rows,
    )

    memberships, max_observed_size, avg_size = _hyperedge_size_stats(hyperedges)
    print(f"review_file={args.review_file}")
    print(f"output_dir={args.output_dir}")
    print(f"hyperedge_mode_cli={args.hyperedge_mode}")
    print(f"time_window={args.time_window}")
    print(f"min_stars={args.min_stars}")
    print(f"max_windows_per_user={args.max_windows_per_user}")
    print(f"max_businesses_per_user={args.max_businesses_per_user}")
    print(f"top_k_businesses_per_user={args.top_k_businesses_per_user}")
    print(f"business_combo_size={args.business_combo_size}")
    print(f"min_business_support={args.min_business_support}")
    print(f"max_business_support={args.max_business_support}")
    print(f"min_hyperedge_size={args.min_hyperedge_size}")
    print(f"max_hyperedge_size={args.max_hyperedge_size}")
    print(f"num_nodes={num_nodes}")
    print("friend_graph_mode=forced_symmetric")
    print(f"hyperedge_mode={hyperedge_mode}")
    print(f"reuse_existing_edges={int(args.reuse_existing_edges)}")
    print(f"disable_friend_components={int(args.disable_friend_components)}")
    print(f"friend_users_scanned={edge_users_scanned}")
    print(f"friend_undirected_pair_count={undirected_pair_count}")
    print(f"edge_count={edge_count}")
    print(f"unknown_friend_refs={unknown_friend_refs}")
    print(f"duplicate_friend_refs={duplicate_friend_refs}")
    print(f"self_loops_dropped={self_loops_dropped}")
    print(f"activity_scanned_reviews={activity_scanned_reviews}")
    print(f"activity_quality_reviews={activity_quality_reviews}")
    print(f"activity_unknown_users={activity_unknown_users}")
    print(f"activity_invalid_dates={activity_invalid_dates}")
    print(f"activity_missing_or_low_stars={activity_missing_or_low_stars}")
    print(f"duplicate_window_hits={duplicate_window_hits}")
    print(f"overflow_user_hits={overflow_user_hits}")
    print(f"overflow_review_users={overflow_review_users}")
    if active_review_users is not None:
        print(f"active_review_users={len(active_review_users)}")
    print(f"scanned_reviews={scanned_reviews}")
    print(f"valid_reviews_used={valid_reviews}")
    print(f"unknown_users_in_reviews={unknown_users}")
    print(f"invalid_review_dates={invalid_dates}")
    print(f"inactive_user_reviews={inactive_users}")
    print(f"missing_or_low_star_reviews={missing_or_low_stars}")
    print(f"duplicate_membership_hits={duplicate_membership_hits}")
    print(f"group_count_total={groups_count_total}")
    print(f"business_count={len(business_ids)}")
    if "valid_business_count" in comp_stats:
        print(f"valid_business_count={comp_stats['valid_business_count']}")
    if "active_users" in comp_stats:
        print(f"active_users={comp_stats['active_users']}")
    if "total_business_memberships" in comp_stats:
        print(f"total_business_memberships={comp_stats['total_business_memberships']}")
    if "nodes_with_enough_top_businesses" in comp_stats:
        print(
            f"nodes_with_enough_top_businesses={comp_stats['nodes_with_enough_top_businesses']}"
        )
    if "total_top_businesses_retained" in comp_stats:
        print(f"total_top_businesses_retained={comp_stats['total_top_businesses_retained']}")
    if "candidate_combo_assignments" in comp_stats:
        print(f"candidate_combo_assignments={comp_stats['candidate_combo_assignments']}")
    if "candidate_buckets" in comp_stats:
        print(f"candidate_buckets={comp_stats['candidate_buckets']}")
    if "candidate_buckets_small" in comp_stats:
        print(f"candidate_buckets_small={comp_stats['candidate_buckets_small']}")
    print(f"groups_small_prefilter={comp_stats['groups_small_prefilter']}")
    print(f"components_seen={comp_stats['components_seen']}")
    print(f"components_dropped_small={comp_stats['components_dropped_small']}")
    print(f"components_dropped_large={comp_stats['components_dropped_large']}")
    print(f"duplicate_hyperedges_dropped={comp_stats['duplicate_hyperedges_dropped']}")
    print(f"hyperedge_count={len(hyperedges)}")
    print(f"hyperedge_memberships={memberships}")
    print(f"avg_hyperedge_size={avg_size:.6f}")
    print(f"max_hyperedge_size_observed={max_observed_size}")
    print(f"edges_file={edges_out}")
    print(f"hyperedges_file={hyperedges_out}")
    print(f"hyperedge_map_file={hyperedge_map_out}")
    if edge_db_path is not None:
        edge_db_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
