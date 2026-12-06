import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import os
import json
from tqdm import tqdm
from collections import defaultdict
import numba
import argparse


@numba.njit(parallel=True, fastmath=True)
def batch_corr_distance(batch_seqs, all_seqs, batch_start):

    batch_size = batch_seqs.shape[0]
    n_unique = all_seqs.shape[0]
    seq_len = batch_seqs.shape[1]
    distances = np.zeros((batch_size, n_unique), dtype=np.float64)


    for i in numba.prange(batch_size):
        u = batch_seqs[i]
        u_mean = np.mean(u)
        u_std = np.std(u)

        for j in range(n_unique):

            global_id_i = batch_start + i
            if global_id_i >= j:
                continue

            v = all_seqs[j]
            v_mean = np.mean(v)
            v_std = np.std(v)


            cov = np.mean((u - u_mean) * (v - v_mean))


            if u_std * v_std < 1e-10:
                distances[i, j] = 1.0
            else:
                corr = cov / (u_std * v_std)
                distances[i, j] = max(0.0, 1.0 - corr)

    return distances

def parse_time_sequences(file_path):

    relay_ids = []
    sequences = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="读取720长度时间序列"):
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            parts = line.split('\t')
            if len(parts) != 2:
                continue

            relay_id, seq_str = parts
            try:

                seq = np.array([int(x.strip()) for x in seq_str.strip('[]').split(',')], dtype=int)

                if len(seq) == 720:
                    relay_ids.append(relay_id)
                    sequences.append(seq)
                else:
                    print(f"跳过异常行（relay_id={relay_id}）：序列长度={len(seq)}，需为720")
            except (ValueError, IndexError) as e:
                print(f"跳过异常行（relay_id={relay_id}）：{e}")
                continue

    return np.array(relay_ids), np.array(sequences, dtype=int)

def split_720_into_3blocks(sequences):

    block1 = sequences[:, 0:240]
    block2 = sequences[:, 240:480]
    block3 = sequences[:, 480:720]

    assert block1.shape[1] == 240 and block2.shape[1] == 240 and block3.shape[1] == 240, \
        "720序列拆分后子块长度不为240！"
    return block1, block2, block3

def separate_constant_blocks(blocks, relay_ids):

    valid_blocks = []
    block_length = 240
    total_blocks = 0
    zero_blocks = 0
    one_blocks = 0

    for block_idx, block in enumerate(blocks):
        total_blocks += len(block)
        for i in range(len(block)):
            seq = block[i]
            seq_sum = seq.sum()

            if seq_sum == 0:
                zero_blocks += 1
            elif seq_sum == block_length:
                one_blocks += 1
            else:
                valid_blocks.append({
                    'relay_id': relay_ids[i],
                    'block_idx': block_idx,
                    'sequence': seq
                })

    stats = {
        'total_blocks': total_blocks,
        'zero_blocks': zero_blocks,
        'one_blocks': one_blocks,
        'valid_blocks': len(valid_blocks)
    }
    return valid_blocks, stats

def group_identical_blocks(valid_blocks):

    group_info = {}
    seq_to_group = {}
    group_id = 0

    for block in tqdm(valid_blocks, desc="分组相同240长度子块"):
        seq = block['sequence']
        seq_key = seq.tobytes()

        if seq_key in seq_to_group:
            gid = seq_to_group[seq_key]
            group_info[gid]['members'].append({
                'relay_id': block['relay_id'],
                'block_idx': block['block_idx']
            })
        else:
            group_info[group_id] = {
                'representative': seq,
                'members': [{
                    'relay_id': block['relay_id'],
                    'block_idx': block['block_idx']
                }],
                'size': 1
            }
            seq_to_group[seq_key] = group_id
            group_id += 1


    for gid in group_info:
        group_info[gid]['size'] = len(group_info[gid]['members'])


    unique_sequences = np.array([group_info[gid]['representative'] for gid in sorted(group_info.keys())])

    return group_info, unique_sequences, seq_to_group

def compute_group_distances(unique_sequences, output_csv_path, batch_size=200, csv_batch_write=1_000_000):

    n_unique = len(unique_sequences)
    if n_unique < 2:
        print("独特240子块数<2，无需计算距离")
        with open(output_csv_path, 'w', encoding='utf-8') as f:
            f.write("group_id1,group_id2,distance\n")
        return 0


    total_pairs = n_unique * (n_unique - 1) // 2
    print(f"开始计算 {n_unique:,} 个240长度子块的距离（共 {total_pairs:,} 组对）")
    print(f"CPU核心数：{numba.config.NUMBA_NUM_THREADS}，每批处理 {batch_size} 个序列")


    with open(output_csv_path, 'w', encoding='utf-8') as f:
        f.write("group_id1,group_id2,distance\n")


    batch_start = 0
    written_count = 0
    temp_records = []


    total_batches = (n_unique + batch_size - 1) // batch_size
    pbar = tqdm(total=total_batches, desc="距离计算进度")

    while batch_start < n_unique:
        batch_end = min(batch_start + batch_size, n_unique)
        current_batch = unique_sequences[batch_start:batch_end]


        dist_matrix = batch_corr_distance(current_batch, unique_sequences, batch_start)


        for i in range(len(current_batch)):
            global_id1 = batch_start + i

            valid_j = np.where((np.arange(n_unique) > global_id1) & (dist_matrix[i] > 0))[0]
            if len(valid_j) == 0:
                continue

            for j in valid_j:
                temp_records.append(f"{global_id1},{j},{dist_matrix[i, j]:.6f}")


        if len(temp_records) >= csv_batch_write:
            with open(output_csv_path, 'a', encoding='utf-8') as f:
                f.write('\n'.join(temp_records) + '\n')
            written_count += len(temp_records)
            temp_records = []
            pbar.set_postfix({"已写入": f"{written_count:,}/{total_pairs:,}"})


        batch_start = batch_end
        pbar.update(1)


    if temp_records:
        with open(output_csv_path, 'a', encoding='utf-8') as f:
            f.write('\n'.join(temp_records) + '\n')
        written_count += len(temp_records)

    pbar.close()
    print(f"\n距离计算完成！实际生成 {written_count:,} 条记录（预期 {total_pairs:,} 条）")


    if abs(written_count - total_pairs) > 10:
        print(f"警告：记录数不匹配（可能漏算），请检查序列是否存在异常")
    else:
        print("记录数校验通过")

    return written_count

def main(input_file, group_info_path, distance_path):


    relay_ids, sequences = parse_time_sequences(input_file)
    total_relays = len(relay_ids)
    if total_relays == 0:
        print("未解析到有效720长度序列，程序退出")
        return
    print(f"成功解析 {total_relays:,} 个中继的720长度时间序列\n")


    block1_240, block2_240, block3_240 = split_720_into_3blocks(sequences)
    blocks = (block1_240, block2_240, block3_240)
    print(f"已将720长度序列拆分为3个240长度子块，每个子块维度：{block1_240.shape}\n")


    valid_blocks, block_stats = separate_constant_blocks(blocks, relay_ids)
    print("===== 240长度子块统计信息 =====")
    print(f"总子块数：{block_stats['total_blocks']:,}（{total_relays:,} 个中继 × 3 个子块）")
    print(f"全0子块数：{block_stats['zero_blocks']:,}（占比：{block_stats['zero_blocks']/block_stats['total_blocks']:.2%}）")
    print(f"全1子块数：{block_stats['one_blocks']:,}（占比：{block_stats['one_blocks']/block_stats['total_blocks']:.2%}）")
    print(f"有效子块数：{block_stats['valid_blocks']:,}（占比：{block_stats['valid_blocks']/block_stats['total_blocks']:.2%}）\n")

    if not valid_blocks:
        print("无有效240子块可处理（全为0或1），程序退出")
        return


    group_info, unique_sequences, seq_to_group = group_identical_blocks(valid_blocks)
    n_unique = len(group_info)
    print(f"分组完成：{block_stats['valid_blocks']:,} 个有效子块 → 合并为 {n_unique:,} 个独特序列组\n")


    compute_group_distances(
        unique_sequences,
        distance_path,
        batch_size=200,
        csv_batch_write=1_000_000
    )


    serializable_group_info = {}
    for gid in sorted(group_info.keys()):
        group = group_info[gid]
        serializable_group_info[str(gid)] = {
            'representative': group['representative'].tolist(),
            'members': group['members'],
            'size': group['size']
        }
    with open(group_info_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_group_info, f, ensure_ascii=False, indent=2)
    print(f"\n240子块分组信息已保存至：{group_info_path}")
    print(f"距离计算结果已保存至：{distance_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='计算时间序列分组距离')
    parser.add_argument('--input_file', type=str, required=True,
                        help='输入的720长度时间序列文件路径')
    parser.add_argument('--group_info_file', type=str, required=True,
                        help='输出的分组信息JSON文件路径')
    parser.add_argument('--distance_file', type=str, required=True,
                        help='输出的距离CSV文件路径')

    args = parser.parse_args()


    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    main(args.input_file, args.group_info_file, args.distance_file)
