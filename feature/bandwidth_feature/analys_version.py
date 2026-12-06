import os
import json
import argparse
from collections import defaultdict

def load_periods(file_path):

    with open(file_path, 'r', encoding='utf-8') as f:
        periods = json.load(f)
    return sorted(periods, key=lambda x: x["start_period"])

def get_version_sequence(periods):

    version_sequence = []
    for period in periods:
        versions = []
        for ver, cnt in period["version_combinations"].items():
            versions.extend([ver] * cnt)
        version_sequence.append({
            "start_period": period["start_period"],
            "end_period": period["end_period"],
            "versions": versions
        })
    return version_sequence

def track_fingerprint_history(version_sequence, target_versions):


    fingerprint_history = {ver: [] for ver in target_versions}

    prev_versions = {ver: None for ver in target_versions}


    for i in reversed(range(len(version_sequence))):
        current = version_sequence[i]
        current_versions = current["versions"].copy()
        current_start = current["start_period"]
        current_end = current["end_period"]


        for ver in target_versions:

            next_version = prev_versions[ver]

            if next_version is not None and next_version in current_versions:

                fingerprint_history[ver].append({
                    "start_period": current_start,
                    "end_period": current_end,
                    "version_combination": next_version
                })
                current_versions.remove(next_version)
            elif i == len(version_sequence) - 1:

                fingerprint_history[ver].append({
                    "start_period": current_start,
                    "end_period": current_end,
                    "version_combination": ver
                })
                prev_versions[ver] = ver
                current_versions.remove(ver)
            else:

                if current_versions:
                    assigned_version = current_versions.pop(0)
                    fingerprint_history[ver].append({
                        "start_period": current_start,
                        "end_period": current_end,
                        "version_combination": assigned_version
                    })
                    prev_versions[ver] = assigned_version


    for ver in fingerprint_history:
        fingerprint_history[ver].reverse()

    return fingerprint_history

def map_to_institutions(fingerprint_history, final_mapping):

    institution_logs = {}
    for inst, target_ver in final_mapping.items():

        history = fingerprint_history.get(target_ver, [])
        if not history:
            institution_logs[inst] = []
            continue


        logs = []
        prev_version = None
        for period in history:
            current_version = period["version_combination"]
            if current_version != prev_version:
                logs.append({
                    "start_period": period["start_period"],
                    "end_period": period["end_period"],
                    "version_combination": current_version,
                    "change_type": "initial" if prev_version is None else "updated"
                })
                prev_version = current_version
            else:

                logs[-1]["end_period"] = period["end_period"]

        institution_logs[inst] = logs
    return institution_logs

def save_results(logs, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(logs, f, ensure_ascii=False, indent=2)
    print(f"结果已保存到: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="分析版本变化历史")
    parser.add_argument("--input_file", type=str, required=True,
                        help="输入JSON文件路径")
    parser.add_argument("--output_file", type=str, required=True,
                        help="输出JSON文件路径")

    args = parser.parse_args()


    final_mapping = {
        "US1": "1.9.0:0.4.9.5",
        "US2": "1.9.0:0.4.8.22",
        "US3": "2.1.0+30.gd8241968:0.4.8.13"
    }
    target_versions = list(final_mapping.values())


    periods = load_periods(args.input_file)
    print(f"加载了 {len(periods)} 个时段的数据")
    if not periods:
        print("无数据可处理")
        return


    final_period_versions = set(periods[-1]["version_combinations"].keys())
    if not set(target_versions).issubset(final_period_versions):
        missing = set(target_versions) - final_period_versions
        raise ValueError(f"最后时段缺少必要版本: {missing}")


    version_sequence = get_version_sequence(periods)
    fingerprint_history = track_fingerprint_history(version_sequence, target_versions)


    institution_logs = map_to_institutions(fingerprint_history, final_mapping)


    save_results(institution_logs, args.output_file)
    for inst, logs in institution_logs.items():
        if logs:
            print(f"\n{inst}:")
            print(f"  首次出现: {logs[0]['start_period']}")
            print(f"  最后时段: {logs[-1]['end_period']}")
            print(f"  最后版本: {logs[-1]['version_combination']}")
            print(f"  版本变化次数: {len(logs)-1}")

if __name__ == "__main__":
    main()
