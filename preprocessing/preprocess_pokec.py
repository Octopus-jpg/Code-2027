#!/usr/bin/env python3
"""Preprocess SNAP Pokec into HTC edge/hyperedge inputs.

Construction:
  V: users from soc-pokec-profiles.txt, remapped to contiguous 0-based ids.
  E: directed friendship edges from soc-pokec-relationships.txt.
     By default, a row "u v" (u has friend v) is converted to v -> u,
     matching the influence direction "friend influences user".
  H: shared structured-profile feature combos.
     - Extract structured profile features.
     - Keep features with support in [min_feature_support, max_feature_support].
     - Keep each user's top-k valid features by IDF.
     - Enumerate feature combos and keep buckets with size in
       [min_hyperedge_size, max_hyperedge_size].
     - Deduplicate identical node sets.
     - Optionally cap incident hyperedges per node.

The script separates edge and hyperedge generation through --mode:
  all | edges | hyperedges
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Sequence, Set, Tuple


PROFILE_COLUMNS = [
    "user_id",
    "public",
    "completion_percentage",
    "gender",
    "region",
    "last_login",
    "registration",
    "age",
    "body",
    "I_am_working_in_field",
    "spoken_languages",
    "hobbies",
    "I_most_enjoy_good_food",
    "pets",
    "body_type",
    "my_eyesight",
    "eye_color",
    "hair_color",
    "hair_type",
    "completed_level_of_education",
    "favourite_color",
    "relation_to_smoking",
    "relation_to_alcohol",
    "sign_in_zodiac",
    "on_pokec_i_am_looking_for",
    "love_is_for_me",
    "relation_to_casual_sex",
    "my_partner_should_be",
    "marital_status",
    "children",
    "relation_to_children",
    "I_like_movies",
    "I_like_watching_movie",
    "I_like_music",
    "I_mostly_like_listening_to_music",
    "the_idea_of_good_evening",
    "I_like_specialties_from_kitchen",
    "fun",
    "I_am_going_to_concerts",
    "my_active_sports",
    "my_passive_sports",
    "profession",
    "I_like_books",
    "life_style",
    "music",
    "cars",
    "politics",
    "relationships",
    "art_culture",
    "hobbies_interests",
    "science_technologies",
    "computers_internet",
    "education",
    "sport",
    "movies",
    "travelling",
    "health",
    "companies_brands",
    "more",
]


EXACT_FEATURE_COLUMNS = [
    "gender",
    "body_type",
    "eye_color",
    "hair_color",
    "hair_type",
    "completed_level_of_education",
    "favourite_color",
    "relation_to_smoking",
    "relation_to_alcohol",
    "sign_in_zodiac",
    "marital_status",
    "children",
    "relation_to_children",
]


def _clean_value(value: str) -> str:
    cleaned = " ".join(value.strip().lower().split())
    if cleaned in ("", "null"):
        return ""
    return cleaned


def _parse_age_bucket(value: str) -> str:
    cleaned = _clean_value(value)
    if not cleaned:
        return ""
    try:
        age = int(cleaned)
    except ValueError:
        return ""
    if age <= 0 or age > 100:
        return ""
    if age <= 17:
        return "age_bucket=13-17"
    if age <= 24:
        return "age_bucket=18-24"
    if age <= 34:
        return "age_bucket=25-34"
    if age <= 44:
        return "age_bucket=35-44"
    if age <= 54:
        return "age_bucket=45-54"
    return "age_bucket=55+"


def _extract_features(parts: Sequence[str]) -> List[str]:
    if len(parts) < len(PROFILE_COLUMNS):
        return []

    by_name = {name: parts[idx] for idx, name in enumerate(PROFILE_COLUMNS)}
    features: Set[str] = set()

    region = _clean_value(by_name["region"])
    if region:
        region_parts = [_clean_value(x) for x in region.split(",")]
        region_parts = [x for x in region_parts if x]
        if region_parts:
            features.add(f"region_primary={region_parts[0]}")
        if len(region_parts) >= 2 and region_parts[1] != region_parts[0]:
            features.add(f"region_detail={region_parts[1]}")

    age_feature = _parse_age_bucket(by_name["age"])
    if age_feature:
        features.add(age_feature)

    for name in EXACT_FEATURE_COLUMNS:
        value = _clean_value(by_name[name])
        if value:
            features.add(f"{name}={value}")

    return sorted(features)


def _build_node_mapping_from_profiles(
    profiles_file: Path,
    row_limit: int,
    progress_every_profiles: int,
) -> Tuple[List[int], Dict[int, int], Dict[str, int]]:
    original_ids: Set[int] = set()
    rows = 0
    malformed = 0
    duplicate_user_rows = 0

    with profiles_file.open("r", encoding="utf-8", errors="replace") as fin:
        for raw in fin:
            if row_limit > 0 and rows >= row_limit:
                break
            line = raw.rstrip("\n")
            if not line:
                continue
            rows += 1
            parts = line.split("\t")
            if len(parts) < len(PROFILE_COLUMNS):
                malformed += 1
                continue
            try:
                user_id = int(parts[0])
            except ValueError:
                malformed += 1
                continue
            if user_id in original_ids:
                duplicate_user_rows += 1
            original_ids.add(user_id)
            if progress_every_profiles > 0 and rows % progress_every_profiles == 0:
                print(f"[node-map] profile_rows={rows}, nodes={len(original_ids)}")

    sorted_ids = sorted(original_ids)
    node_to_idx = {uid: idx for idx, uid in enumerate(sorted_ids)}
    stats = {
        "profile_rows_for_node_map": rows,
        "profile_malformed_rows_for_node_map": malformed,
        "duplicate_user_rows_for_node_map": duplicate_user_rows,
        "num_nodes": len(sorted_ids),
    }
    return sorted_ids, node_to_idx, stats


def _write_node_map(path: Path, original_ids: Sequence[int]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write("node_id\toriginal_user_id\n")
        for node_id, original_id in enumerate(original_ids):
            fout.write(f"{node_id}\t{original_id}\n")


def _read_node_map(path: Path) -> Tuple[List[int], Dict[int, int]]:
    original_ids: List[int] = []
    node_to_idx: Dict[int, int] = {}
    with path.open("r", encoding="utf-8") as fin:
        header = fin.readline().strip().split("\t")
        if header != ["node_id", "original_user_id"]:
            raise ValueError(f"{path} header must be: node_id<TAB>original_user_id")
        for lineno, raw in enumerate(fin, start=2):
            line = raw.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(f"{path}:{lineno} must have two tab-separated columns")
            node_id = int(parts[0])
            original_id = int(parts[1])
            if node_id != len(original_ids):
                raise ValueError(f"{path}:{lineno} node ids must be contiguous from 0")
            original_ids.append(original_id)
            node_to_idx[original_id] = node_id
    return original_ids, node_to_idx


def _generate_edges(
    relationships_file: Path,
    output_dir: Path,
    num_nodes: int,
    node_to_idx: Dict[int, int],
    edge_direction: str,
    edge_row_limit: int,
    progress_every_edges: int,
    no_external_sort: bool,
    sort_temp_dir: Optional[Path],
    sort_buffer_size: str,
    keep_temp_edge_files: bool,
) -> Tuple[Path, Dict[str, int]]:
    edges_out = output_dir / "edges.txt"
    tmp_unsorted = output_dir / "edges.unsorted.tmp"
    tmp_sorted = output_dir / "edges.sorted.tmp"

    rows = 0
    malformed = 0
    missing_endpoint = 0
    self_loops = 0
    written_unsorted = 0

    with relationships_file.open("r", encoding="utf-8", errors="replace") as fin, tmp_unsorted.open(
        "w", encoding="utf-8"
    ) as fout:
        for raw in fin:
            if edge_row_limit > 0 and rows >= edge_row_limit:
                break
            line = raw.strip()
            if not line:
                continue
            rows += 1
            parts = line.split()
            if len(parts) != 2:
                malformed += 1
                continue
            try:
                user = int(parts[0])
                friend = int(parts[1])
            except ValueError:
                malformed += 1
                continue
            mapped_user = node_to_idx.get(user)
            mapped_friend = node_to_idx.get(friend)
            if mapped_user is None or mapped_friend is None:
                missing_endpoint += 1
                continue
            if edge_direction == "friend-to-user":
                u, v = mapped_friend, mapped_user
            else:
                u, v = mapped_user, mapped_friend
            if u == v:
                self_loops += 1
                continue
            fout.write(f"{u} {v}\n")
            written_unsorted += 1
            if progress_every_edges > 0 and rows % progress_every_edges == 0:
                print(
                    f"[edges] rows={rows}, written_unsorted={written_unsorted}, "
                    f"missing_endpoint={missing_endpoint}"
                )

    if no_external_sort:
        print("[edges] external sort disabled; output body will keep scan order")
        sorted_body = tmp_unsorted
    else:
        if shutil.which("sort") is None:
            raise RuntimeError("GNU sort not found; rerun with --no-external-sort if needed")
        sort_cmd = ["sort"]
        if sort_temp_dir is not None:
            sort_temp_dir.mkdir(parents=True, exist_ok=True)
            sort_cmd.extend(["-T", str(sort_temp_dir)])
        if sort_buffer_size:
            sort_cmd.extend(["-S", sort_buffer_size])
        sort_cmd.extend(
            ["-n", "-k1,1", "-k2,2", "-u", str(tmp_unsorted), "-o", str(tmp_sorted)]
        )
        subprocess.run(
            sort_cmd,
            check=True,
        )
        sorted_body = tmp_sorted

    edge_count = 0
    with sorted_body.open("r", encoding="utf-8") as fin:
        for _ in fin:
            edge_count += 1

    with edges_out.open("w", encoding="utf-8") as fout:
        fout.write(f"# {num_nodes} {edge_count}\n")
        with sorted_body.open("r", encoding="utf-8") as fin:
            shutil.copyfileobj(fin, fout)

    if not keep_temp_edge_files:
        tmp_unsorted.unlink(missing_ok=True)
        tmp_sorted.unlink(missing_ok=True)

    stats = {
        "relationship_rows": rows,
        "relationship_malformed_rows": malformed,
        "relationship_missing_endpoint_rows": missing_endpoint,
        "relationship_self_loops_dropped": self_loops,
        "edge_unsorted_rows_written": written_unsorted,
        "edge_count": edge_count,
    }
    return edges_out, stats


def _first_profile_feature_pass(
    profiles_file: Path,
    node_to_idx: Dict[int, int],
    row_limit: int,
    progress_every_profiles: int,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    feature_support: Dict[str, int] = defaultdict(int)
    rows = 0
    malformed = 0
    users_missing_from_node_map = 0
    users_with_any_feature = 0
    total_feature_memberships = 0

    with profiles_file.open("r", encoding="utf-8", errors="replace") as fin:
        for raw in fin:
            if row_limit > 0 and rows >= row_limit:
                break
            line = raw.rstrip("\n")
            if not line:
                continue
            rows += 1
            parts = line.split("\t")
            if len(parts) < len(PROFILE_COLUMNS):
                malformed += 1
                continue
            try:
                user_id = int(parts[0])
            except ValueError:
                malformed += 1
                continue
            if user_id not in node_to_idx:
                users_missing_from_node_map += 1
                continue
            features = _extract_features(parts)
            if features:
                users_with_any_feature += 1
                total_feature_memberships += len(features)
            for feature in features:
                feature_support[feature] += 1
            if progress_every_profiles > 0 and rows % progress_every_profiles == 0:
                print(
                    f"[features pass1] rows={rows}, features={len(feature_support)}, "
                    f"users_with_features={users_with_any_feature}"
                )

    stats = {
        "profile_rows_pass1": rows,
        "profile_malformed_rows_pass1": malformed,
        "profile_users_missing_from_node_map_pass1": users_missing_from_node_map,
        "users_with_any_feature": users_with_any_feature,
        "total_feature_memberships": total_feature_memberships,
        "feature_count": len(feature_support),
    }
    return dict(feature_support), stats


def _write_feature_support(
    path: Path,
    feature_support: Dict[str, int],
    min_support: int,
    max_support: int,
) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write("feature_id\tfeature\tsupport\tvalid\n")
        for feature_id, feature in enumerate(sorted(feature_support)):
            support = feature_support[feature]
            valid = int(min_support <= support <= max_support)
            fout.write(f"{feature_id}\t{feature}\t{support}\t{valid}\n")


def _build_hyperedges(
    profiles_file: Path,
    node_to_idx: Dict[int, int],
    feature_support: Dict[str, int],
    min_feature_support: int,
    max_feature_support: int,
    top_k_features_per_node: int,
    feature_combo_size: int,
    min_hyperedge_size: int,
    max_hyperedge_size: int,
    max_hyperedges_per_node: int,
    row_limit: int,
    progress_every_profiles: int,
    progress_every_buckets: int,
) -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], Tuple[str, ...]], Dict[str, int]]:
    if feature_combo_size > top_k_features_per_node:
        raise ValueError("--feature-combo-size must be <= --top-k-features-per-node")

    num_nodes = len(node_to_idx)
    feature_idf = {
        feature: math.log(float(num_nodes + 1) / float(support + 1))
        for feature, support in feature_support.items()
    }
    valid_features = {
        feature
        for feature, support in feature_support.items()
        if min_feature_support <= support <= max_feature_support
    }

    buckets: DefaultDict[Tuple[str, ...], List[int]] = defaultdict(list)
    bucket_overflow: Set[Tuple[str, ...]] = set()
    rows = 0
    malformed = 0
    users_missing_from_node_map = 0
    users_with_valid_features = 0
    users_with_enough_top_features = 0
    total_top_features_retained = 0
    candidate_combo_assignments = 0
    max_stored_per_bucket = max_hyperedge_size + 1

    with profiles_file.open("r", encoding="utf-8", errors="replace") as fin:
        for raw in fin:
            if row_limit > 0 and rows >= row_limit:
                break
            line = raw.rstrip("\n")
            if not line:
                continue
            rows += 1
            parts = line.split("\t")
            if len(parts) < len(PROFILE_COLUMNS):
                malformed += 1
                continue
            try:
                user_id = int(parts[0])
            except ValueError:
                malformed += 1
                continue
            node = node_to_idx.get(user_id)
            if node is None:
                users_missing_from_node_map += 1
                continue

            features = [feature for feature in _extract_features(parts) if feature in valid_features]
            if not features:
                continue
            users_with_valid_features += 1
            features.sort(key=lambda feature: (-feature_idf[feature], feature))
            top_features = sorted(features[:top_k_features_per_node])
            total_top_features_retained += len(top_features)
            if len(top_features) < feature_combo_size:
                continue
            users_with_enough_top_features += 1

            for combo in combinations(top_features, feature_combo_size):
                candidate_combo_assignments += 1
                bucket = buckets[combo]
                if len(bucket) < max_stored_per_bucket:
                    bucket.append(node)
                else:
                    bucket_overflow.add(combo)

            if progress_every_profiles > 0 and rows % progress_every_profiles == 0:
                print(
                    f"[features pass2] rows={rows}, buckets={len(buckets)}, "
                    f"overflow_buckets={len(bucket_overflow)}"
                )

    hyperedge_set: Set[Tuple[int, ...]] = set()
    combo_by_hyperedge: Dict[Tuple[int, ...], Tuple[str, ...]] = {}
    score_by_hyperedge: Dict[Tuple[int, ...], float] = {}
    candidate_buckets = len(buckets)
    candidate_buckets_small = 0
    candidate_buckets_large = 0
    kept_before_dedup = 0
    duplicate_hyperedges_dropped = 0

    for idx, (combo, nodes) in enumerate(buckets.items(), start=1):
        if combo in bucket_overflow or len(nodes) > max_hyperedge_size:
            candidate_buckets_large += 1
            continue
        if len(nodes) < min_hyperedge_size:
            candidate_buckets_small += 1
            continue
        hyperedge = tuple(sorted(nodes))
        if len(hyperedge) < min_hyperedge_size:
            candidate_buckets_small += 1
            continue
        if len(hyperedge) > max_hyperedge_size:
            candidate_buckets_large += 1
            continue
        kept_before_dedup += 1
        score = sum(feature_idf[feature] for feature in combo)
        if hyperedge in hyperedge_set:
            duplicate_hyperedges_dropped += 1
            if score > score_by_hyperedge.get(hyperedge, -1.0):
                combo_by_hyperedge[hyperedge] = combo
                score_by_hyperedge[hyperedge] = score
            continue
        hyperedge_set.add(hyperedge)
        combo_by_hyperedge[hyperedge] = combo
        score_by_hyperedge[hyperedge] = score
        if progress_every_buckets > 0 and idx % progress_every_buckets == 0:
            print(
                f"[combo] buckets={idx}/{candidate_buckets}, "
                f"candidate_hyperedges={len(hyperedge_set)}"
            )

    incident_cap_dropped = 0
    if max_hyperedges_per_node > 0:
        incident = [0] * num_nodes
        ordered = sorted(
            hyperedge_set,
            key=lambda h: (-score_by_hyperedge[h], len(h), h),
        )
        capped: Set[Tuple[int, ...]] = set()
        for hyperedge in ordered:
            if any(incident[node] >= max_hyperedges_per_node for node in hyperedge):
                incident_cap_dropped += 1
                continue
            capped.add(hyperedge)
            for node in hyperedge:
                incident[node] += 1
        hyperedge_set = capped

    hyperedges = sorted(hyperedge_set)
    combo_by_hyperedge = {h: combo_by_hyperedge[h] for h in hyperedges}
    stats = {
        "profile_rows_pass2": rows,
        "profile_malformed_rows_pass2": malformed,
        "profile_users_missing_from_node_map_pass2": users_missing_from_node_map,
        "valid_feature_count": len(valid_features),
        "users_with_valid_features": users_with_valid_features,
        "users_with_enough_top_features": users_with_enough_top_features,
        "total_top_features_retained": total_top_features_retained,
        "candidate_combo_assignments": candidate_combo_assignments,
        "candidate_buckets": candidate_buckets,
        "candidate_buckets_overflow": len(bucket_overflow),
        "candidate_buckets_small": candidate_buckets_small,
        "candidate_buckets_large": candidate_buckets_large,
        "kept_before_dedup": kept_before_dedup,
        "duplicate_hyperedges_dropped": duplicate_hyperedges_dropped,
        "incident_cap_dropped": incident_cap_dropped,
        "hyperedge_count": len(hyperedges),
    }
    return hyperedges, combo_by_hyperedge, stats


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
    for hyperedge in hyperedges:
        sizes.append(len(hyperedge))
        for node in hyperedge:
            incident[node] += 1
    covered = sum(1 for count in incident if count > 0)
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


def _write_hyperedges(path: Path, hyperedges: Sequence[Tuple[int, ...]]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write(f"# {len(hyperedges)}\n")
        for hyperedge in hyperedges:
            fout.write(" ".join(str(node) for node in hyperedge))
            fout.write("\n")


def _write_combo_map(
    path: Path,
    hyperedges: Sequence[Tuple[int, ...]],
    combo_by_hyperedge: Dict[Tuple[int, ...], Tuple[str, ...]],
) -> None:
    with path.open("w", encoding="utf-8") as fout:
        fout.write("hyperedge_index\tfeature_combo\thyperedge_size\n")
        for idx, hyperedge in enumerate(hyperedges):
            combo = combo_by_hyperedge.get(hyperedge, ())
            combo_text = "|".join(combo)
            fout.write(f"{idx}\t{combo_text}\t{len(hyperedge)}\n")


def _write_summary(path: Path, rows: Sequence[Tuple[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        for key, value in rows:
            fout.write(f"{key}={value}\n")


def _prepare_node_map(
    profiles_file: Path,
    node_map_file: Path,
    output_dir: Path,
    reuse_node_map: bool,
    profile_row_limit: int,
    progress_every_profiles: int,
) -> Tuple[List[int], Dict[int, int], Dict[str, int]]:
    if reuse_node_map:
        original_ids, node_to_idx = _read_node_map(node_map_file)
        return original_ids, node_to_idx, {
            "node_map_reused": 1,
            "num_nodes": len(original_ids),
        }

    original_ids, node_to_idx, stats = _build_node_mapping_from_profiles(
        profiles_file, profile_row_limit, progress_every_profiles
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_node_map(node_map_file, original_ids)
    stats["node_map_reused"] = 0
    stats["output_node_map"] = str(node_map_file)
    return original_ids, node_to_idx, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess SNAP Pokec into HTC edges/hyperedges."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/pokec"))
    parser.add_argument("--profiles-file", type=Path, default=None)
    parser.add_argument("--relationships-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("data/pokec"))
    parser.add_argument(
        "--mode",
        choices=["all", "edges", "hyperedges"],
        default="all",
        help="Generate all outputs, only edges.txt, or only hyperedges.txt.",
    )
    parser.add_argument(
        "--reuse-node-map",
        action="store_true",
        help="Reuse <output-dir>/pokec_node_map.tsv instead of rebuilding it.",
    )
    parser.add_argument("--node-map-file", type=Path, default=None)
    parser.add_argument(
        "--edge-direction",
        choices=["friend-to-user", "user-to-friend"],
        default="friend-to-user",
        help="For row 'u v', friend-to-user writes v->u; user-to-friend writes u->v.",
    )
    parser.add_argument(
        "--no-external-sort",
        action="store_true",
        help="Disable GNU sort for edge body. Output edge order follows input scan order.",
    )
    parser.add_argument(
        "--sort-temp-dir",
        type=Path,
        default=None,
        help="Temporary directory used by GNU sort for large edge files.",
    )
    parser.add_argument(
        "--sort-buffer-size",
        type=str,
        default="",
        help="GNU sort buffer size, for example '8G'. Empty means sort default.",
    )
    parser.add_argument(
        "--keep-temp-edge-files",
        action="store_true",
        help="Keep temporary edge body files for debugging.",
    )
    parser.add_argument("--min-feature-support", type=int, default=5)
    parser.add_argument("--max-feature-support", type=int, default=5000)
    parser.add_argument("--top-k-features-per-node", type=int, default=15)
    parser.add_argument("--feature-combo-size", type=int, default=3)
    parser.add_argument("--min-hyperedge-size", type=int, default=5)
    parser.add_argument("--max-hyperedge-size", type=int, default=25)
    parser.add_argument(
        "--max-hyperedges-per-node",
        type=int,
        default=3,
        help="Cap incident hyperedges per node after dedup. Use 0 to disable.",
    )
    parser.add_argument("--profile-row-limit", type=int, default=0)
    parser.add_argument("--edge-row-limit", type=int, default=0)
    parser.add_argument("--progress-every-profiles", type=int, default=200000)
    parser.add_argument("--progress-every-edges", type=int, default=1000000)
    parser.add_argument("--progress-every-buckets", type=int, default=50000)
    args = parser.parse_args()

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
    if args.min_hyperedge_size < 2:
        raise ValueError("--min-hyperedge-size must be >= 2")
    if args.max_hyperedge_size < args.min_hyperedge_size:
        raise ValueError("--max-hyperedge-size must be >= --min-hyperedge-size")
    if args.max_hyperedges_per_node < 0:
        raise ValueError("--max-hyperedges-per-node must be >= 0")

    profiles_file = args.profiles_file or args.raw_dir / "soc-pokec-profiles.txt"
    relationships_file = args.relationships_file or args.raw_dir / "soc-pokec-relationships.txt"
    node_map_file = args.node_map_file or args.output_dir / "pokec_node_map.tsv"

    if not profiles_file.exists():
        raise ValueError(f"missing profiles file: {profiles_file}")
    if args.mode in ("all", "edges") and not relationships_file.exists():
        raise ValueError(f"missing relationships file: {relationships_file}")
    if args.reuse_node_map and not node_map_file.exists():
        raise ValueError(f"--reuse-node-map is set but node map does not exist: {node_map_file}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    original_ids, node_to_idx, node_map_stats = _prepare_node_map(
        profiles_file=profiles_file,
        node_map_file=node_map_file,
        output_dir=args.output_dir,
        reuse_node_map=args.reuse_node_map,
        profile_row_limit=args.profile_row_limit,
        progress_every_profiles=args.progress_every_profiles,
    )
    num_nodes = len(original_ids)

    summary_rows: List[Tuple[str, object]] = [
        ("dataset", "Pokec"),
        ("profiles_file", profiles_file),
        ("relationships_file", relationships_file),
        ("output_dir", args.output_dir),
        ("mode", args.mode),
        ("num_nodes", num_nodes),
        ("node_map_file", node_map_file),
        ("node_map_reused", node_map_stats.get("node_map_reused", 0)),
    ]
    for key, value in node_map_stats.items():
        if key not in ("node_map_reused", "num_nodes"):
            summary_rows.append((key, value))

    if args.mode in ("all", "edges"):
        edges_out, edge_stats = _generate_edges(
            relationships_file=relationships_file,
            output_dir=args.output_dir,
            num_nodes=num_nodes,
            node_to_idx=node_to_idx,
            edge_direction=args.edge_direction,
            edge_row_limit=args.edge_row_limit,
            progress_every_edges=args.progress_every_edges,
            no_external_sort=args.no_external_sort,
            sort_temp_dir=args.sort_temp_dir,
            sort_buffer_size=args.sort_buffer_size,
            keep_temp_edge_files=args.keep_temp_edge_files,
        )
        summary_rows.extend(
            [
                ("output_edges", edges_out),
                ("edge_direction", args.edge_direction),
                ("no_external_sort", int(args.no_external_sort)),
                ("sort_temp_dir", args.sort_temp_dir or ""),
                ("sort_buffer_size", args.sort_buffer_size),
            ]
        )
        summary_rows.extend(sorted(edge_stats.items()))

    if args.mode in ("all", "hyperedges"):
        feature_support, feature_pass1_stats = _first_profile_feature_pass(
            profiles_file=profiles_file,
            node_to_idx=node_to_idx,
            row_limit=args.profile_row_limit,
            progress_every_profiles=args.progress_every_profiles,
        )
        feature_support_out = args.output_dir / "pokec_feature_support.tsv"
        _write_feature_support(
            feature_support_out,
            feature_support,
            args.min_feature_support,
            args.max_feature_support,
        )
        hyperedges, combo_by_hyperedge, hyper_stats_raw = _build_hyperedges(
            profiles_file=profiles_file,
            node_to_idx=node_to_idx,
            feature_support=feature_support,
            min_feature_support=args.min_feature_support,
            max_feature_support=args.max_feature_support,
            top_k_features_per_node=args.top_k_features_per_node,
            feature_combo_size=args.feature_combo_size,
            min_hyperedge_size=args.min_hyperedge_size,
            max_hyperedge_size=args.max_hyperedge_size,
            max_hyperedges_per_node=args.max_hyperedges_per_node,
            row_limit=args.profile_row_limit,
            progress_every_profiles=args.progress_every_profiles,
            progress_every_buckets=args.progress_every_buckets,
        )
        hyperedges_out = args.output_dir / "hyperedges.txt"
        combo_map_out = args.output_dir / "hyperedge_combo_map.tsv"
        _write_hyperedges(hyperedges_out, hyperedges)
        _write_combo_map(combo_map_out, hyperedges, combo_by_hyperedge)
        hyper_summary = _summarize_hyperedges(num_nodes, hyperedges)

        summary_rows.extend(
            [
                ("output_hyperedges", hyperedges_out),
                ("output_hyperedge_combo_map", combo_map_out),
                ("output_feature_support", feature_support_out),
                ("min_feature_support", args.min_feature_support),
                ("max_feature_support", args.max_feature_support),
                ("top_k_features_per_node", args.top_k_features_per_node),
                ("feature_combo_size", args.feature_combo_size),
                ("min_hyperedge_size", args.min_hyperedge_size),
                ("max_hyperedge_size", args.max_hyperedge_size),
                ("max_hyperedges_per_node", args.max_hyperedges_per_node),
            ]
        )
        summary_rows.extend(sorted(feature_pass1_stats.items()))
        summary_rows.extend(sorted(hyper_stats_raw.items()))
        summary_rows.extend(
            [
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
                (
                    "max_incident_hyperedges_per_node",
                    hyper_summary["max_incident_hyperedges_per_node"],
                ),
                ("max_hyperedge_size_observed", hyper_summary["max_hyperedge_size_observed"]),
            ]
        )

    summary_out = args.output_dir / "preprocess_pokec_summary.txt"
    _write_summary(summary_out, summary_rows)
    for key, value in summary_rows:
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
