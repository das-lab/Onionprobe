import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import os
import json
import pandas as pd
from tqdm import tqdm
from collections import defaultdict
from joblib import Parallel, delayed
from sklearn.cluster import OPTICS
from functools import partial
import argparse


def parse_line_time_seq(line):

    line = line.strip()
    if not line or line.startswith('#'):
        return None
    parts = line.split('\t')
    if len(parts) != 2:
        return None
    relay_id, seq_str = parts
    try:
        seq = eval(seq_str)
        if len(seq) == 720:
            return relay_id
    except:
        return None


def parse_time_sequences_all(file_path, n_jobs=-1):

    print("Reading all valid relay IDs...")
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()

    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(parse_line_time_seq)(line) for line in lines
    )

    relay_ids = [rid for rid in results if rid is not None]
    return np.array(relay_ids)


def process_distance_chunk(chunk, group_ids, group_id_to_idx):

    csv_gid1 = chunk['group_id1'].astype(int).values
    csv_gid2 = chunk['group_id2'].astype(int).values
    dist = chunk['distance'].values

    valid_mask = np.isin(csv_gid1, group_ids) & np.isin(csv_gid2, group_ids)
    current_valid = np.sum(valid_mask)

    if not np.any(valid_mask):
        return None, current_valid

    i = np.array([group_id_to_idx[gid] for gid in csv_gid1[valid_mask]])
    j = np.array([group_id_to_idx[gid] for gid in csv_gid2[valid_mask]])
    valid_dist = dist[valid_mask]

    return (i, j, valid_dist), current_valid


def load_precomputed_data(group_info_path, distance_path, n_jobs=-1):


    with open(group_info_path, 'r', encoding='utf-8') as f:
        group_info = json.load(f)

    group_ids = [int(gid) for gid in group_info.keys()]
    group_ids_sorted = sorted(group_ids)
    n_groups = len(group_ids_sorted)
    group_id_to_idx = {gid: idx for idx, gid in enumerate(group_ids_sorted)}


    groups = {}
    group_sizes = []
    unique_sequences = []
    group_block_mapping = defaultdict(list)
    relay_group_mapping = defaultdict(list)

    for idx, gid in enumerate(group_ids_sorted):
        gid_str = str(gid)
        group_data = group_info[gid_str]


        groups[gid] = {
            'size': group_data['size'],
            'representative': np.array(group_data['representative']),
            'members': group_data['members']
        }
        group_sizes.append(group_data['size'])
        unique_sequences.append(np.array(group_data['representative']))


        for member in group_data['members']:
            relay_id = member['relay_id']
            block_idx = member['block_idx']
            group_block_mapping[gid].append((relay_id, block_idx))
            relay_group_mapping[relay_id].append((gid, block_idx))


    print("Loading precomputed distance data (from CSV)...")
    distance_matrix = np.zeros((n_groups, n_groups), dtype=np.float64)
    chunk_size = 1_000_000
    total_valid = 0

    chunks = list(tqdm(
        pd.read_csv(distance_path, chunksize=chunk_size),
        desc="Loading CSV distance chunks",
        unit="chunk"
    ))

    print("Processing distance chunks in parallel...")
    partial_processor = partial(
        process_distance_chunk,
        group_ids=group_ids,
        group_id_to_idx=group_id_to_idx
    )

    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(partial_processor)(chunk) for chunk in chunks
    )

    pbar = tqdm(total=len(chunks), desc="Building distance matrix", unit="chunk")
    for result, current_valid in results:
        total_valid += current_valid
        if result is not None:
            i, j, valid_dist = result
            distance_matrix[i, j] = valid_dist
            distance_matrix[j, i] = valid_dist
        pbar.update(1)
    pbar.close()

    np.fill_diagonal(distance_matrix, 0.0)
    print(f"Total valid distance pairs loaded: {total_valid:,}\n")


    valid_matrix = distance_matrix[:n_groups, :n_groups]
    upper_tri_mask = np.triu(np.ones_like(valid_matrix, dtype=bool), k=1)
    indices = np.where(upper_tri_mask)
    total_pairs = len(indices[0])

    return {
        'groups': groups,
        'group_sizes': np.array(group_sizes),
        'unique_sequences': np.array(unique_sequences),
        'distance_matrix': distance_matrix,
        'n_groups': n_groups,
        'group_ids': group_ids_sorted,
        'group_id_to_idx': group_id_to_idx,
        'group_block_mapping': group_block_mapping,
        'relay_group_mapping': relay_group_mapping,
        'upper_tri_mask': upper_tri_mask
    }


def cluster_unique_sequences(data, eps=0.5, min_samples=5, xi=0.1, n_jobs=-1):
    n_unique = data["n_groups"]
    distance_matrix = data["distance_matrix"][:n_unique, :n_unique]

    if n_unique < min_samples:
        return {
            "labels": np.full(n_unique, -1),
            "cluster_stats": {},
            "is_core": np.zeros(n_unique, dtype=bool),
            "reachability": np.full(n_unique, np.inf),
            "order": np.arange(n_unique),
        }

    model = OPTICS(
        min_samples=min_samples, max_eps=eps, metric="precomputed",
        cluster_method="xi", xi=xi, n_jobs=n_jobs,
    ).fit(distance_matrix)
    core_distances = model.core_distances_
    is_core = np.isfinite(core_distances)
    labels = model.labels_
    reachability = model.reachability_
    order = model.ordering_


    cluster_stats = defaultdict(lambda: {
        'group_count': 0,
        'sample_count': 0,
        'block_dist': {0:0, 1:0, 2:0}
    })
    group_block_mapping = data['group_block_mapping']
    group_ids = data['group_ids']
    group_sizes = data['group_sizes']

    for group_idx, label in enumerate(labels):
        if label == -1:
            continue
        gid = group_ids[group_idx]

        cluster_stats[label]['group_count'] += 1
        cluster_stats[label]['sample_count'] += group_sizes[group_idx]

        for _, block_idx in group_block_mapping[gid]:
            cluster_stats[label]['block_dist'][block_idx] += 1

    return {
        'labels': labels,
        'cluster_stats': cluster_stats,
        'is_core': is_core,
        'reachability': reachability,
        'order': order,
        'core_distances': core_distances
    }


def compute_cluster_features(data, clustering_result):


    group_ids = data['group_ids']
    group_id_to_idx = data['group_id_to_idx']
    n_groups = data['n_groups']
    distance_matrix = data['distance_matrix']
    unique_sequences = data['unique_sequences']
    group_sizes = data['group_sizes']
    cluster_labels = clustering_result['labels']
    cluster_stats = clustering_result['cluster_stats']


    features = np.full((n_groups, 6), -1.0)
    clusters = [cid for cid in cluster_stats.keys() if cid != -1]


    for cluster_id in clusters:

        if cluster_stats[cluster_id]['sample_count'] <= 1:
            continue


        cluster_group_indices = np.where(cluster_labels == cluster_id)[0]
        if len(cluster_group_indices) == 0:
            continue


        sizes = group_sizes[cluster_group_indices]
        sample_count = sizes.sum()
        subset = distance_matrix[np.ix_(cluster_group_indices, cluster_group_indices)]
        pair_count = sample_count * (sample_count - 1)
        mean = (sizes @ subset @ sizes) / pair_count
        second_moment = (sizes @ np.square(subset) @ sizes) / pair_count
        features[cluster_group_indices, 0] = sample_count
        features[cluster_group_indices, 1] = subset.max()
        features[cluster_group_indices, 2] = max(0.0, second_moment - mean ** 2)
        features[cluster_group_indices, 5] = 1.0

        sequences = unique_sequences[cluster_group_indices]
        center = np.average(sequences, axis=0, weights=sizes)
        center -= center.mean()
        centered = sequences - sequences.mean(axis=1, keepdims=True)
        scale = np.linalg.norm(centered, axis=1) * np.linalg.norm(center)
        similarity = np.divide(centered @ center, scale, out=np.zeros(len(sequences)), where=scale > 0)
        features[cluster_group_indices, 3] = 1 - np.clip(similarity, -1, 1)


        other_clusters = [cid for cid in clusters if cid != cluster_id]
        if other_clusters:
            for idx in cluster_group_indices:
                min_dist = np.inf

                for other_cid in other_clusters:
                    other_group_indices = np.where(cluster_labels == other_cid)[0]
                    if len(other_group_indices) == 0:
                        continue

                    dists_to_other = distance_matrix[idx, other_group_indices]
                    current_min = np.min(dists_to_other)
                    if current_min < min_dist:
                        min_dist = current_min
                features[idx, 4] = min_dist if np.isfinite(min_dist) else -1.0


    noise_group_indices = np.where(cluster_labels == -1)[0]
    for idx in noise_group_indices:
        min_dist = np.inf
        for cluster_id in clusters:
            cluster_group_indices = np.where(cluster_labels == cluster_id)[0]
            if len(cluster_group_indices) == 0:
                continue
            dists_to_cluster = distance_matrix[idx, cluster_group_indices]
            current_min = np.min(dists_to_cluster)
            if current_min < min_dist:
                min_dist = current_min
        features[idx, 4] = min_dist if np.isfinite(min_dist) else -1.0
        features[idx, 5] = 0.0


    group_feature_mapping = {}
    for group_idx, gid in enumerate(group_ids):
        group_feature_mapping[gid] = features[group_idx].tolist()

    return group_feature_mapping


def map_features_to_relays(data, clustering_result, group_feature_mapping, all_relay_ids):


    relay_group_mapping = data['relay_group_mapping']


    relay_features = {
        rid: {"time_feature": [[-2.0 for _ in range(6)] for _ in range(3)]}
        for rid in all_relay_ids
    }


    for relay_id in tqdm(all_relay_ids, desc="Mapping features to relays"):

        if relay_id not in relay_group_mapping:
            continue


        for (gid, block_idx) in relay_group_mapping[relay_id]:
            relay_features[relay_id]["time_feature"][block_idx] = group_feature_mapping[gid]

    return relay_features


def main(input_time_seq_file, group_info_path, distance_path, output_feature_file):


    all_relay_ids = parse_time_sequences_all(input_time_seq_file, n_jobs=-1)
    print(f"Total valid relays: {len(all_relay_ids):,}\n")


    precomputed_data = load_precomputed_data(group_info_path, distance_path, n_jobs=-1)
    print(f"Loaded {precomputed_data['n_groups']:,} unique groups\n")


    eps = 0.5
    min_samples = 5
    xi = 0.1
    n_jobs = -1

    clustering_result = cluster_unique_sequences(
        data=precomputed_data,
        eps=eps,
        min_samples=min_samples,
        xi=xi,
        n_jobs=n_jobs
    )


    print("\nComputing cluster features...")
    group_feature_mapping = compute_cluster_features(precomputed_data, clustering_result)


    print("\nMapping features to each relay's blocks...")
    relay_features = map_features_to_relays(
        data=precomputed_data,
        clustering_result=clustering_result,
        group_feature_mapping=group_feature_mapping,
        all_relay_ids=all_relay_ids
    )


    with open(output_feature_file, 'w', encoding='utf-8') as f:
        json.dump(relay_features, f, ensure_ascii=False, indent=2)


    print(f"\n===== Feature Extraction Summary =====")
    print(f"Output file: {output_feature_file}")


    feature_stats = defaultdict(int)
    for rid in all_relay_ids:
        for block_idx in range(3):
            feat_first_val = relay_features[rid]["time_feature"][block_idx][0]
            if feat_first_val == -2.0:
                feature_stats["未参与聚类（全0/全1）"] += 1
            elif feat_first_val == -1.0:
                feature_stats["噪声/单样本簇"] += 1
            else:
                feature_stats["有效簇（计算特征）"] += 1

    print(f"\nFeature status distribution (total {len(all_relay_ids)*3} block-feature pairs):")
    for status, count in feature_stats.items():
        print(f"- {status}: {count} ({count/(len(all_relay_ids)*3)*100:.2f}%)")

    print("\n===== All Tasks Completed (Reused CSV+JSON Distance Logic) =====")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='提取时间序列聚类特征')
    parser.add_argument('--input_time_seq_file', type=str, required=True,
                        help='输入的720长度时间序列文件路径')
    parser.add_argument('--group_info_file', type=str, required=True,
                        help='分组信息JSON文件路径')
    parser.add_argument('--distance_file', type=str, required=True,
                        help='距离CSV文件路径')
    parser.add_argument('--output_feature_file', type=str, required=True,
                        help='输出特征JSON文件路径')

    args = parser.parse_args()

    main(args.input_time_seq_file, args.group_info_file, args.distance_file, args.output_feature_file)
