import re
import sys
import argparse
import multiprocessing as mp
from datetime import datetime, timedelta
from collections import defaultdict
from tqdm import tqdm


DEBUG_TARGET_FP = "A5EB319C7EEAA37ACA08A4E1D9E794DC365AF26F"
DEBUG_TARGET_TIME = "2023-07-26-06-00-00"
DEBUG_TARGET_RELAY = "92.116.210.242_9001"
DEBUG_COMPETITOR_RELAY = "92.116.209.51_9001"


DAYS = 30
HOURS_IN_RANGE = DAYS * 24


def parse_datetime(dt_str):

    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d-%H-%M-%S",
        "%Y-%m-%d-%H-%M-%S.%f"
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(dt_str, fmt)
            if dt_str in [DEBUG_TARGET_TIME, "2023-07-26 05:09:38", "2023-04-30 06:29:11"]:
                print(f"调试：时间解析 → {dt_str} → {dt}")
            return dt
        except ValueError:
            continue
    print(f"警告：时间解析失败 → {dt_str}")
    return None


def get_next_consensus_mark(dt):

    return (dt + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)


def get_prev_consensus_mark(dt):

    return dt.replace(minute=0, second=0, microsecond=0)


def format_datetime(dt):
    return dt.strftime("%Y-%m-%d-%H-%M-%S")


def generate_consensus_marks(last_mark):

    return [(last_mark - timedelta(hours=i)) for i in range(HOURS_IN_RANGE)][::-1]


def load_fingerprints(file_path):

    fingerprints = defaultdict(list)
    all_fingerprints = set()

    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = re.split(r'[\t\s]+', line, maxsplit=1)
            if len(parts) != 2:
                continue
            relay, fp_part = parts

            fp_match = re.findall(r'([A-F0-9]+)\s*\(\s*([\d\- :.]+?)\s*,\s*([\d\- :.]+?)\s*\)', fp_part)
            if not fp_match:
                continue

            for fp, start_str, end_str in fp_match:
                all_fingerprints.add(fp)
                original_start_dt = parse_datetime(start_str.strip())
                end_dt = parse_datetime(end_str.strip())
                if not original_start_dt or not end_dt:
                    continue


                start_mark = get_next_consensus_mark(original_start_dt)
                end_mark = get_prev_consensus_mark(end_dt)


                if fp == DEBUG_TARGET_FP:
                    if relay == DEBUG_TARGET_RELAY:
                        print(f"调试：目标中继指纹 → 中继={relay}, 发布时间={original_start_dt}, "
                              f"生效={format_datetime(start_mark)}, 失效={format_datetime(end_mark)}")
                    elif relay == DEBUG_COMPETITOR_RELAY:
                        print(f"调试：竞争中继指纹 → 中继={relay}, 发布时间={original_start_dt}, "
                              f"生效={format_datetime(start_mark)}, 失效={format_datetime(end_mark)}")


                fingerprints[relay].append((fp, start_mark, end_mark, original_start_dt))

    print(f"共提取到 {len(all_fingerprints)} 种指纹，{len(fingerprints)} 个中继")
    if DEBUG_TARGET_FP not in all_fingerprints:
        print(f"警告：目标指纹 {DEBUG_TARGET_FP} 未找到！")
    return fingerprints


def load_last_seen(file_path):

    last_seen = {}
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = re.split(r'[\t\s]+', line, maxsplit=1)
            if len(parts) != 2:
                continue
            relay, time_str = parts

            last_time = parse_datetime(time_str.strip())
            if last_time:
                last_consensus_mark = last_time.replace(minute=0, second=0, microsecond=0)
                last_seen[relay] = last_consensus_mark
    return last_seen


def resolve_fingerprint_conflicts(all_fingerprints, relay_30d_end):

    fp_ranges = defaultdict(list)
    for relay, fp, start_mark, end_mark, original_start_dt in all_fingerprints:

        priority = original_start_dt.timestamp()
        fp_ranges[fp].append((start_mark, end_mark, relay, priority, original_start_dt))

    merged_fp_ranges = defaultdict(list)
    for fp, ranges in fp_ranges.items():

        sorted_ranges = sorted(ranges, key=lambda x: x[0])
        if not sorted_ranges:
            continue

        merged = [list(sorted_ranges[0])]


        for current in sorted_ranges[1:]:
            curr_start, curr_end, curr_relay, curr_prio, curr_original_start = current
            last = merged[-1]
            last_start, last_end, last_relay, last_prio, last_original_start = last


            if curr_start <= last_end + timedelta(hours=1):

                if curr_prio > last_prio:
                    print(f"调试：指纹 {fp} 重叠覆盖 → "
                          f"旧中继{last_relay}({format_datetime(last_original_start)}) 被 "
                          f"新中继{curr_relay}({format_datetime(curr_original_start)}) 覆盖")
                    merged[-1] = [last_start, curr_end, curr_relay, curr_prio, curr_original_start]
                else:
                    merged[-1][1] = max(last_end, curr_end)
            else:

                merged[-1][1] = curr_start - timedelta(hours=1)
                merged.append([curr_start, curr_end, curr_relay, curr_prio, curr_original_start])


        last_range = merged[-1]
        last_relay = last_range[2]
        last_30d_mark = relay_30d_end.get(last_relay)
        if last_30d_mark and last_30d_mark > last_range[1]:
            last_range[1] = last_30d_mark
            print(f"调试：延长指纹 {fp} 范围 → 中继{last_relay} 至 {format_datetime(last_30d_mark)}")


        merged_fp_ranges[fp] = [(r[0], r[1], r[2]) for r in merged]


        if fp == DEBUG_TARGET_FP:
            print(f"调试：目标指纹合并后范围 → {[(format_datetime(s), format_datetime(e), r) for s,e,r in merged_fp_ranges[fp]]}")

    return merged_fp_ranges


def get_relay_for_fp(fp, target_mark, fp_ranges=None):

    if fp_ranges is None:
        global global_fp_ranges
        fp_ranges = global_fp_ranges

    if not fp_ranges or fp not in fp_ranges:
        return None
    for start, end, relay in fp_ranges[fp]:
        if start <= target_mark <= end:
            return relay
    return None


def collect_relay_30d_end(args):

    relay, last_consensus_mark = args
    consensus_marks = generate_consensus_marks(last_consensus_mark)
    if not consensus_marks:
        return (relay, None)
    return (relay, consensus_marks[-1])


def process_relay(args):

    relay, last_consensus_mark = args
    global global_fingerprints, global_fp_ranges

    consensus_marks = generate_consensus_marks(last_consensus_mark)
    if not consensus_marks:
        return ""


    relay_fps = [(fp, start, end, orig_start) for fp, start, end, orig_start in global_fingerprints[relay]]
    grouped = []
    current_start = consensus_marks[0]
    current_fp = "无指纹"


    for fp, _, _, _ in relay_fps:
        if get_relay_for_fp(fp, current_start) == relay:
            current_fp = fp
            break


    for idx, mark in enumerate(consensus_marks[1:], 1):
        mark_fp = "无指纹"
        for fp, _, _, _ in relay_fps:
            if get_relay_for_fp(fp, mark) == relay:
                mark_fp = fp
                break

        if mark_fp != current_fp:
            prev_mark = consensus_marks[idx-1]
            grouped.append((current_start, prev_mark, current_fp))
            current_start = mark
            current_fp = mark_fp

    grouped.append((current_start, consensus_marks[-1], current_fp))


    first_mark = consensus_marks[0]
    last_mark = consensus_marks[-1]
    output = [
        f"中继: {relay}",
        f"30天共识范围: 从{format_datetime(first_mark)}到{format_datetime(last_mark)}"
    ]
    for start, end, fp in grouped:
        output.append(f"  {format_datetime(start)} 至 {format_datetime(end)}: {fp}")
    output.append("-" * 100)


    if relay == DEBUG_TARGET_RELAY:
        print(f"调试：目标中继最终映射 → \n{output}")

    return "\n".join(output)


def init_worker(fp_ranges, fingerprints):

    global global_fp_ranges, global_fingerprints
    global_fp_ranges = fp_ranges
    global_fingerprints = fingerprints


def main():

    parser = argparse.ArgumentParser(description="生成中继的时段-指纹映射")
    parser.add_argument("--fingerprints_file", type=str, required=True,
                        help="指纹数据文件路径 (relay_fingerprints_result_*.txt)")
    parser.add_argument("--last_seen_file", type=str, required=True,
                        help="中继最后出现时间文件路径 (relay_base_data_*.txt)")
    parser.add_argument("--output_file", type=str, required=True,
                        help="输出文件路径 (relay_time_fingerprint_mapping_*.txt)")

    args = parser.parse_args()


    print("加载指纹数据...")
    fingerprints = load_fingerprints(args.fingerprints_file)
    if not fingerprints:
        print("错误：未加载到有效指纹数据")
        return

    print("加载最后出现时间...")
    last_seen = load_last_seen(args.last_seen_file)
    valid_relays = {relay: mark for relay, mark in last_seen.items() if relay in fingerprints}
    print(f"有效中继数量：{len(valid_relays)}")
    if DEBUG_TARGET_RELAY not in valid_relays:
        print(f"警告：目标中继 {DEBUG_TARGET_RELAY} 不在有效列表中！")
    if not valid_relays:
        return


    print(f"收集中继{DAYS}天范围终点...")
    relay_tasks = list(valid_relays.items())
    relay_30d_end = {}
    with mp.Pool(processes=min(mp.cpu_count() * 2, len(valid_relays))) as pool:
        for relay, end_mark in tqdm(
            pool.imap_unordered(collect_relay_30d_end, relay_tasks),
            total=len(relay_tasks),
            desc="收集进度"
        ):
            if end_mark:
                relay_30d_end[relay] = end_mark


    print("处理指纹冲突...")
    all_fingerprints = []
    for relay in valid_relays:

        for fp, start, end, original_start in fingerprints[relay]:
            all_fingerprints.append((relay, fp, start, end, original_start))
    fp_ranges = resolve_fingerprint_conflicts(all_fingerprints, relay_30d_end)


    print(f"生成{DAYS}天时段-指纹映射...")
    results = []
    with mp.Pool(
        processes=min(mp.cpu_count() * 2, len(valid_relays)),
        initializer=init_worker,
        initargs=(fp_ranges, fingerprints)
    ) as pool:
        for result in tqdm(
            pool.imap_unordered(process_relay, relay_tasks),
            total=len(relay_tasks),
            desc="生成进度"
        ):
            if result.strip():
                results.append(result)


    print(f"写入结果至 {args.output_file}...")
    with open(args.output_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(results))


    target_dt = parse_datetime(DEBUG_TARGET_TIME)
    if target_dt:
        relay_owner = get_relay_for_fp(DEBUG_TARGET_FP, target_dt, fp_ranges=fp_ranges)
        print(f"\n验证结果：{DEBUG_TARGET_TIME} 的指纹 {DEBUG_TARGET_FP} 属于 → {relay_owner}")
    print(f"{DAYS}天范围处理完成！")


if __name__ == "__main__":
    mp.freeze_support()
    main()
