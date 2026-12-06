import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import re
import sys
from datetime import datetime
from collections import defaultdict


def parse_time_str(time_str):

    try:
        return datetime.strptime(time_str, "%Y-%m-%d-%H-%M-%S")
    except Exception as e:
        print(f"时间解析错误 {time_str}：{e}")
        return None


def load_relay_segments(file_path):

    relays = []
    current_relay = None

    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue


            relay_match = re.match(r'^中继: (.*)$', line)
            if relay_match:
                if current_relay:
                    relays.append(current_relay)
                current_relay = {
                    "ip_port": relay_match.group(1),
                    "segments": []
                }
                continue


            if line.startswith(("90天共识范围:", "时段-指纹映射")):
                continue


            segment_pattern = re.compile(
                r'^\s*'
                r'(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})'
                r'\s+至\s+'
                r'(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})'
                r':\s*'
                r'([^（(]+)'
                r'.*$'
            )
            segment_match = segment_pattern.match(line)

            if segment_match and current_relay:
                start_str, end_str, fp_raw = segment_match.groups()

                fp = fp_raw.strip()
                start_dt = parse_time_str(start_str)
                end_dt = parse_time_str(end_str)

                if start_dt and end_dt:


                    current_relay["segments"].append({
                        "start": start_dt,
                        "end": end_dt,
                        "fp": fp
                    })

    if current_relay:
        relays.append(current_relay)


    total_segments = sum(len(r['segments']) for r in relays)
    valid_segments = sum(len([s for s in r['segments'] if s['fp'] != '无指纹']) for r in relays)
    no_fp_segments = total_segments - valid_segments
    print(f"加载完成：{len(relays)}个中继，{total_segments}个时段")
    print(f"  - 有效指纹时段：{valid_segments}个（非'无指纹'）")
    print(f"  - 无指纹时段：{no_fp_segments}个（已排除）")
    return relays


def has_overlap(seg1, seg2):

    return seg1["start"] < seg2["end"] and seg2["start"] < seg1["end"]


def calculate_overlap(seg1, seg2):

    overlap_start = max(seg1["start"], seg2["start"])
    overlap_end = min(seg1["end"], seg2["end"])
    return (overlap_start, overlap_end)


def find_common_fingerprint_groups(relays):

    fp_groups = defaultdict(list)


    for relay in relays:
        for seg in relay["segments"]:

            if seg["fp"] == "无指纹":
                continue
            fp_groups[seg["fp"]].append({
                "relay_ip": relay["ip_port"],
                "segment": seg
            })


    valid_fp_count = len(fp_groups)
    print(f"有效指纹种类：{valid_fp_count}种（不含'无指纹'）")
    for fp, entries in fp_groups.items():
        print(f"  - 指纹{fp}：{len(entries)}个时段（涉及{len(set(e['relay_ip'] for e in entries))}个中继）")


    total_tasks = 0
    for entries in fp_groups.values():
        n = len(entries)
        total_tasks += n * (n - 1) // 2

    print(f"\n开始检测（仅有效指纹），总比较任务：{total_tasks:,}次")
    completed_tasks = 0
    last_progress = 0


    result = defaultdict(list)
    for fp, entries in fp_groups.items():
        n = len(entries)
        if n < 2:
            continue

        for i in range(n):
            for j in range(i + 1, n):
                entry1 = entries[i]
                entry2 = entries[j]

                if entry1["relay_ip"] == entry2["relay_ip"]:
                    completed_tasks += 1
                    continue

                seg1 = entry1["segment"]
                seg2 = entry2["segment"]
                if has_overlap(seg1, seg2):
                    overlap_start, overlap_end = calculate_overlap(seg1, seg2)
                    relay_pair = tuple(sorted([entry1["relay_ip"], entry2["relay_ip"]]))
                    result[fp].append({
                        "relays": relay_pair,
                        "overlap_start": overlap_start,
                        "overlap_end": overlap_end
                    })


                completed_tasks += 1
                progress = int(completed_tasks / total_tasks * 100)
                if progress % 5 == 0 and progress > last_progress:
                    last_progress = progress
                    sys.stdout.write(f"\r检测进度：{progress}% ({completed_tasks:,}/{total_tasks:,})")
                    sys.stdout.flush()

    sys.stdout.write(f"\r检测进度：100% ({total_tasks:,}/{total_tasks:,})\n")
    return result


def format_time(dt):

    return dt.strftime("%Y-%m-%d-%H-%M-%S")


def save_detection_results(result, output_file):

    with open(output_file, 'w', encoding='utf-8') as f:
        total_groups = sum(len(v) for v in result.values())

        if total_groups == 0:

            f.write("未检测到任何在重合时间段内具有相同有效指纹的中继组\n")
            f.write("所有中继的有效指纹时段均无重叠，或不存在多个中继共享相同有效指纹的情况\n")
        else:
            f.write(f"检测到 {total_groups} 组在重合时间段内具有相同有效指纹的中继组\n\n")

            for fp, groups in result.items():
                unique_pairs = defaultdict(list)
                for group in groups:
                    pair = group["relays"]
                    time_key = (format_time(group["overlap_start"]), format_time(group["overlap_end"]))
                    if time_key not in unique_pairs[pair]:
                        unique_pairs[pair].append(time_key)

                f.write(f"指纹 {fp} 相关的中继组：\n")
                for (relay1, relay2), time_ranges in unique_pairs.items():
                    f.write(f"  中继对：{relay1} 和 {relay2}\n")
                    for start_str, end_str in time_ranges:
                        f.write(f"  重合时间段：{start_str} 至 {end_str}\n")
                    f.write("\n")

    print(f"检测结果已保存至：{output_file}")


def main():
    INPUT_FILE = ""
    OUTPUT_FILE = ""


    relays = load_relay_segments(INPUT_FILE)
    if not relays:
        print("未加载到任何中继数据，程序退出")
        return


    print("\n开始检测有效指纹重叠组...")
    result = find_common_fingerprint_groups(relays)


    save_detection_results(result, OUTPUT_FILE)


if __name__ == "__main__":
    main()
